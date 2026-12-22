# bert_ortak.py
# BERTurk (M3) ve BERTurk + üslup (M4) için paylaşılan parçalar.
# 03_berturk.py ile aynı mantık; burada veri kümeleri parametre olarak verilir,
# böylece 4. aşamada (LOGO) farklı eğitim kümeleriyle tekrar kullanılabilir.

import os
import random

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # MPS'te eksik işlem olursa CPU'ya düş

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from transformers.utils import logging as hf_logging

from ortak import USLUP_SUTUNLARI, uslup_ozellikleri

MODEL_ADI = "dbmdz/bert-base-turkish-cased"
EN_COK_UZUNLUK = 128
EN_COK_DONEM = 4
SABIR = 2                                   # iç doğrulama F1 2 dönem iyileşmezse dur
OGRENME_ORANLARI = [2e-5, 3e-5, 5e-5]
BATCH_BOYUTLARI = [16, 32]
ARAMA_TOHUMU = 42
TOHUMLAR = [42, 123, 2026]

hf_logging.set_verbosity_error()            # model yükleme raporlarını gizle
CIHAZ = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ADI)


# ---------------------------------------------------------------
# Veri hazırlığı
# ---------------------------------------------------------------
def ic_bolme(egitim_df):
    # Eğitim kümesinden ürün bazlı %15 iç doğrulama ayır
    ayirici = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=ARAMA_TOHUMU)
    i_egt, i_dog = next(ayirici.split(egitim_df, groups=egitim_df["urun_kimligi"]))
    ic_egt = egitim_df.iloc[i_egt].reset_index(drop=True)
    ic_dog = egitim_df.iloc[i_dog].reset_index(drop=True)
    assert not set(ic_egt["urun_kimligi"]) & set(ic_dog["urun_kimligi"])
    return ic_egt, ic_dog


def uslup_matrisi(df):
    return pd.DataFrame([uslup_ozellikleri(m) for m in df["yorum_metni"]])[USLUP_SUTUNLARI].values


def olcekleyici_ogren(ic_egt):
    # Ölçekleme yalnızca (iç) eğitim verisinde öğrenilir
    return StandardScaler().fit(uslup_matrisi(ic_egt))


def kume_hazirla(df, olcekleyici):
    # Her örnek: metin, ölçeklenmiş üslup vektörü, etiket
    uslup = olcekleyici.transform(uslup_matrisi(df)).astype(np.float32)
    return list(zip(df["yorum_metni"].tolist(), uslup, df["etiket"].tolist()))


def toplu_is(ornekler):
    # Her batch kendi en uzun örneğine kadar doldurulur (dinamik dolgu)
    metinler, uslup, etiket = zip(*ornekler)
    kod = tokenizer(list(metinler), padding=True, truncation=True,
                    max_length=EN_COK_UZUNLUK, return_tensors="pt")
    kod["uslup"] = torch.tensor(np.stack(uslup))
    kod["etiket"] = torch.tensor(etiket)
    return kod


# ---------------------------------------------------------------
# Model: BERTurk [CLS] (+ isteğe bağlı üslup) -> dropout -> doğrusal katman
# ---------------------------------------------------------------
class BertSiniflandirici(nn.Module):
    def __init__(self, uslup_kullan):
        super().__init__()
        self.bert = AutoModel.from_pretrained(MODEL_ADI)
        self.uslup_kullan = uslup_kullan
        giris = self.bert.config.hidden_size + (len(USLUP_SUTUNLARI) if uslup_kullan else 0)
        self.dropout = nn.Dropout(0.1)
        self.cikis = nn.Linear(giris, 2)

    def forward(self, input_ids, attention_mask, uslup):
        cls = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        if self.uslup_kullan:                      # M4: [CLS] + 12 üslup özelliği
            cls = torch.cat([cls, uslup], dim=1)
        return self.cikis(self.dropout(cls))


def tohumla(tohum):
    random.seed(tohum)
    np.random.seed(tohum)
    torch.manual_seed(tohum)


@torch.no_grad()
def olasilik_hesapla(model, kume):
    model.eval()
    yukleyici = DataLoader(kume, batch_size=64, shuffle=False, collate_fn=toplu_is)
    sonuc = []
    for b in yukleyici:
        logit = model(b["input_ids"].to(CIHAZ), b["attention_mask"].to(CIHAZ), b["uslup"].to(CIHAZ))
        sonuc.append(torch.softmax(logit, dim=1)[:, 1].cpu())
    return torch.cat(sonuc).numpy()


def egit(uslup_kullan, ogrenme_orani, batch, tohum, kume_egt, kume_ic_dog):
    # kume_egt'de eğitir; her dönem sonunda kume_ic_dog'da makro F1 ölçer.
    # En iyi dönemin ağırlıklarını geri yükleyip modeli döndürür.
    tohumla(tohum)
    model = BertSiniflandirici(uslup_kullan).to(CIHAZ)
    uretec = torch.Generator().manual_seed(tohum)
    yukleyici = DataLoader(kume_egt, batch_size=batch, shuffle=True,
                           collate_fn=toplu_is, generator=uretec)
    eniyilestirici = torch.optim.AdamW(model.parameters(), lr=ogrenme_orani, weight_decay=0.01)
    toplam_adim = len(yukleyici) * EN_COK_DONEM
    zamanlayici = get_linear_schedule_with_warmup(eniyilestirici, int(0.1 * toplam_adim), toplam_adim)
    kayip_fn = nn.CrossEntropyLoss()   # sınıflar 50/50 dengeli

    y_ic = np.array([e for _, _, e in kume_ic_dog])
    en_iyi_f1, en_iyi_donem, en_iyi_agirlik, sabir = -1, 0, None, 0
    gecmis = []
    for donem in range(1, EN_COK_DONEM + 1):
        model.train()
        kayiplar = []
        for b in yukleyici:
            eniyilestirici.zero_grad()
            logit = model(b["input_ids"].to(CIHAZ), b["attention_mask"].to(CIHAZ), b["uslup"].to(CIHAZ))
            kayip = kayip_fn(logit, b["etiket"].to(CIHAZ))
            kayip.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            eniyilestirici.step()
            zamanlayici.step()
            kayiplar.append(kayip.item())
        f1 = f1_score(y_ic, (olasilik_hesapla(model, kume_ic_dog) >= 0.5).astype(int), average="macro")
        gecmis.append({"donem": donem, "egitim_kaybi": float(np.mean(kayiplar)), "ic_dog_makro_f1": f1})
        if f1 > en_iyi_f1:
            en_iyi_f1, en_iyi_donem, sabir = f1, donem, 0
            en_iyi_agirlik = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            sabir += 1
            if sabir >= SABIR:
                break
    model.load_state_dict(en_iyi_agirlik)
    return model, en_iyi_f1, en_iyi_donem, gecmis


def bellek_bosalt():
    if CIHAZ.type == "mps":
        torch.mps.empty_cache()


def ayar_ara(uslup_kullan, kume_egt, kume_ic_dog, etiket=""):
    # Öğrenme oranı x batch ızgarası, tohum 42, yalnızca iç doğrulamada.
    # En yüksek F1; eşitlikte listede önce gelen (küçük lr, küçük batch).
    satirlar = []
    for oo in OGRENME_ORANLARI:
        for bb in BATCH_BOYUTLARI:
            model, f1, donem, _ = egit(uslup_kullan, oo, bb, ARAMA_TOHUMU, kume_egt, kume_ic_dog)
            del model
            bellek_bosalt()
            satirlar.append({"ogrenme_orani": oo, "batch": bb, "ic_dog_makro_f1": f1, "en_iyi_donem": donem})
            print(f"  [arama {etiket}] lr={oo:.0e} batch={bb}: iç doğrulama makro F1={f1:.4f} (dönem {donem})",
                  flush=True)
    tablo = pd.DataFrame(satirlar)
    en_iyi = tablo.loc[tablo["ic_dog_makro_f1"].idxmax()]
    return {"ogrenme_orani": float(en_iyi["ogrenme_orani"]), "batch": int(en_iyi["batch"])}, tablo
