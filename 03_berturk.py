# 03_berturk.py
# 3. aşama: ince ayarlı BERTurk (M3) ve BERTurk + 12 üslup özelliği (M4).
# - Ayar seçimi ve erken durdurma: eğitimden ürün bazlı ayrılan "iç doğrulama" kümesinde.
# - Asıl doğrulama bölmesi yalnızca ölçüm için kullanılır.
# - Test bölmesi bu dosyada HİÇ kullanılmaz.
# - Cihaz: Apple Silicon MPS (yoksa CPU). CUDA kullanılmaz.

import copy
import json
import os
import random
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # MPS'te eksik işlem olursa CPU'ya düş

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

from ortak import USLUP_SUTUNLARI, olcutler, uslup_ozellikleri

MODEL_ADI = "dbmdz/bert-base-turkish-cased"
EN_COK_UZUNLUK = 128
EN_COK_DONEM = 4
SABIR = 2                                   # iç doğrulama F1 2 dönem iyileşmezse dur
OGRENME_ORANLARI = [2e-5, 3e-5, 5e-5]
BATCH_BOYUTLARI = [16, 32]
ARAMA_TOHUMU = 42
TOHUMLAR = [42, 123, 2026]

hf_logging.set_verbosity_error()          # model yükleme raporlarını gizle
CIHAZ = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
os.makedirs("sonuclar", exist_ok=True)
os.makedirs("modeller", exist_ok=True)
print(f"Cihaz: {CIHAZ}")

# ---------------------------------------------------------------
# 1) Veriyi oku; test bölmesini en başta dışarıda bırak
# ---------------------------------------------------------------
veri = pd.read_csv("veri/temiz_veri.csv")
veri = veri[veri["bolme"] != "test"].reset_index(drop=True)
egitim = veri[veri["bolme"] == "egitim"].reset_index(drop=True)
dogrulama = veri[veri["bolme"] == "dogrulama"].reset_index(drop=True)

# Eğitimden ürün bazlı %15 iç doğrulama ayır (aynı ürün iki tarafa düşmez)
ayirici = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=ARAMA_TOHUMU)
ic_egt_idx, ic_dog_idx = next(ayirici.split(egitim, groups=egitim["urun_kimligi"]))
ic_egitim = egitim.iloc[ic_egt_idx].reset_index(drop=True)
ic_dogrulama = egitim.iloc[ic_dog_idx].reset_index(drop=True)
assert not set(ic_egitim["urun_kimligi"]) & set(ic_dogrulama["urun_kimligi"])

for ad, df in [("iç eğitim", ic_egitim), ("iç doğrulama", ic_dogrulama), ("doğrulama", dogrulama)]:
    print(f"{ad:13s}: {len(df)} yorum, {df['urun_kimligi'].nunique()} ürün, YZ oranı={df['etiket'].mean():.3f}")
pd.DataFrame({"urun_kimligi": sorted(ic_dogrulama["urun_kimligi"].unique())}).to_csv(
    "sonuclar/03_ic_dogrulama_urunleri.csv", index=False)

# ---------------------------------------------------------------
# 2) Üslup özellikleri (özgün metinden) ve ölçekleme (yalnız iç eğitimde öğrenilir)
# ---------------------------------------------------------------
def uslup_matrisi(df):
    return pd.DataFrame([uslup_ozellikleri(m) for m in df["yorum_metni"]])[USLUP_SUTUNLARI].values


olcekleyici = StandardScaler().fit(uslup_matrisi(ic_egitim))
joblib.dump(olcekleyici, "modeller/uslup_olcekleyici.joblib")


def kume_hazirla(df):
    # Her örnek: metin, ölçeklenmiş üslup vektörü, etiket
    uslup = olcekleyici.transform(uslup_matrisi(df)).astype(np.float32)
    return list(zip(df["yorum_metni"].tolist(), uslup, df["etiket"].tolist()))


kume_ic_egt = kume_hazirla(ic_egitim)
kume_ic_dog = kume_hazirla(ic_dogrulama)
kume_dog = kume_hazirla(dogrulama)

# ---------------------------------------------------------------
# 3) Tokenizer ve toplu iş (batch) hazırlama
# ---------------------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_ADI)


def toplu_is(ornekler):
    # Her batch kendi en uzun örneğine kadar doldurulur (dinamik dolgu)
    metinler, uslup, etiket = zip(*ornekler)
    kod = tokenizer(list(metinler), padding=True, truncation=True,
                    max_length=EN_COK_UZUNLUK, return_tensors="pt")
    kod["uslup"] = torch.tensor(np.stack(uslup))
    kod["etiket"] = torch.tensor(etiket)
    return kod


# ---------------------------------------------------------------
# 4) Model: BERTurk [CLS] (+ isteğe bağlı üslup) -> dropout -> doğrusal katman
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


def egit(uslup_kullan, ogrenme_orani, batch, tohum):
    # İç eğitimde eğitir; her dönem sonunda iç doğrulamada makro F1 ölçer.
    # En iyi dönemin ağırlıklarını geri yükleyip modeli döndürür.
    tohumla(tohum)
    model = BertSiniflandirici(uslup_kullan).to(CIHAZ)
    uretec = torch.Generator().manual_seed(tohum)
    yukleyici = DataLoader(kume_ic_egt, batch_size=batch, shuffle=True,
                           collate_fn=toplu_is, generator=uretec)
    eniyilestirici = torch.optim.AdamW(model.parameters(), lr=ogrenme_orani, weight_decay=0.01)
    toplam_adim = len(yukleyici) * EN_COK_DONEM
    zamanlayici = get_linear_schedule_with_warmup(eniyilestirici, int(0.1 * toplam_adim), toplam_adim)
    kayip_fn = nn.CrossEntropyLoss()   # sınıflar zaten 50/50 dengeli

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


# ---------------------------------------------------------------
# 5) Ayar araması: öğrenme oranı x batch, tohum 42, iç doğrulamada
# ---------------------------------------------------------------
baslangic = time.time()
arama_satirlari = []
secilen = {}
for kod, uslup_kullan in [("M3", False), ("M4", True)]:
    for oo in OGRENME_ORANLARI:
        for bb in BATCH_BOYUTLARI:
            t0 = time.time()
            model, f1, donem, _ = egit(uslup_kullan, oo, bb, ARAMA_TOHUMU)
            del model
            arama_satirlari.append({"model": kod, "ogrenme_orani": oo, "batch": bb,
                                    "ic_dog_makro_f1": f1, "en_iyi_donem": donem,
                                    "sure_sn": round(time.time() - t0, 1)})
            print(f"[arama] {kod} lr={oo:.0e} batch={bb}: iç doğrulama makro F1={f1:.4f} "
                  f"(dönem {donem}, {time.time() - t0:.0f} sn)", flush=True)
    # En yüksek iç doğrulama F1; eşitlikte listede önce gelen (küçük lr, küçük batch)
    tablo = pd.DataFrame([s for s in arama_satirlari if s["model"] == kod])
    en_iyi = tablo.loc[tablo["ic_dog_makro_f1"].idxmax()]
    secilen[kod] = {"ogrenme_orani": float(en_iyi["ogrenme_orani"]), "batch": int(en_iyi["batch"])}
    print(f"[arama] {kod} için seçilen: {secilen[kod]}", flush=True)

pd.DataFrame(arama_satirlari).round(4).to_csv("sonuclar/03_ayar_aramasi.csv", index=False)
with open("sonuclar/03_secilen_ayarlar.json", "w") as f:
    json.dump(secilen, f, indent=2)

# ---------------------------------------------------------------
# 6) Seçilen ayarla 3 tohum; asıl doğrulamada ölç, ağırlıkları kaydet
# ---------------------------------------------------------------
y_dog = dogrulama["etiket"].values
metrik_satirlari, gecmis_satirlari = [], []
olasiliklar = dogrulama[["ornek_no", "urun_kimligi", "etiket", "uretici_aile", "yorum_metni"]].copy()

for kod, uslup_kullan in [("M3", False), ("M4", True)]:
    for tohum in TOHUMLAR:
        t0 = time.time()
        model, f1_ic, donem, gecmis = egit(uslup_kullan, secilen[kod]["ogrenme_orani"],
                                           secilen[kod]["batch"], tohum)
        olasilik = olasilik_hesapla(model, kume_dog)          # asıl doğrulama: yalnız ölçüm
        olasiliklar[f"{kod}_tohum{tohum}"] = olasilik
        metrik_satirlari.append({"model": kod, "tohum": tohum, "en_iyi_donem": donem,
                                 "ic_dog_makro_f1": f1_ic, **olcutler(y_dog, olasilik)})
        for g in gecmis:
            gecmis_satirlari.append({"model": kod, "tohum": tohum, **g})
        torch.save(model.state_dict(), f"modeller/{kod}_tohum{tohum}.pt")
        print(f"[final] {kod} tohum={tohum}: dönem {donem} | doğrulama makro F1="
              f"{metrik_satirlari[-1]['makro_f1']:.4f} FPR={metrik_satirlari[-1]['fpr']:.4f} "
              f"({time.time() - t0:.0f} sn)", flush=True)
        del model
        if CIHAZ.type == "mps":
            torch.mps.empty_cache()

metrikler = pd.DataFrame(metrik_satirlari)
gecmis_df = pd.DataFrame(gecmis_satirlari)
metrikler.round(4).to_csv("sonuclar/03_metrikler_tohum.csv", index=False)
gecmis_df.round(4).to_csv("sonuclar/03_ogrenme_gecmisi.csv", index=False)
olasiliklar.to_csv("sonuclar/03_dogrulama_olasiliklari.csv", index=False)

# Ortalama ± standart sapma (3 tohum)
OZET_SUTUNLARI = ["makro_f1", "yz_kesinlik", "yz_duyarlilik", "yz_f1", "dogruluk", "roc_auc", "fpr"]
ozet = metrikler.groupby("model")[OZET_SUTUNLARI].agg(["mean", "std"])
ozet.columns = [f"{s}_{'ort' if a == 'mean' else 'std'}" for s, a in ozet.columns]
ozet.round(4).to_csv("sonuclar/03_ozet.csv")

# M4 - M3 farkı (aynı tohumlar eşleştirilerek)
fark = (metrikler[metrikler["model"] == "M4"].set_index("tohum")["makro_f1"]
        - metrikler[metrikler["model"] == "M3"].set_index("tohum")["makro_f1"])

print("\n--- Seçilen ayarlar ---")
print(json.dumps(secilen, indent=2))
print("\n--- Doğrulama ölçütleri (tohum bazında, eşik 0,50) ---")
print(metrikler.round(4).to_string(index=False))
print("\n--- Ortalama ± std (3 tohum) ---")
for kod in ["M3", "M4"]:
    print(kod, " | ".join(f"{s}={ozet.loc[kod, s + '_ort']:.4f}±{ozet.loc[kod, s + '_std']:.4f}"
                          for s in OZET_SUTUNLARI))
print("\n--- M4 - M3 makro F1 farkı (tohum bazında) ---")
print(fark.round(4).to_string())
print(f"ortalama={fark.mean():.4f}, std={fark.std():.4f}")

# ---------------------------------------------------------------
# 7) Grafikler
# ---------------------------------------------------------------
YAZI = "#52514e"
TOHUM_RENGI = {42: "#2a78d6", 123: "#eb6834", 2026: "#1baf7a"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": YAZI,
                     "xtick.color": YAZI, "ytick.color": YAZI,
                     "axes.spines.top": False, "axes.spines.right": False})

# (a) Öğrenme eğrileri: iç doğrulama makro F1, dönem bazında
fig, eksen = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, kod in zip(eksen, ["M3", "M4"]):
    for tohum in TOHUMLAR:
        g = gecmis_df[(gecmis_df["model"] == kod) & (gecmis_df["tohum"] == tohum)]
        ax.plot(g["donem"], g["ic_dog_makro_f1"], marker="o", markersize=6, linewidth=2,
                color=TOHUM_RENGI[tohum], label=f"tohum {tohum}")
    ax.set_title(f"{kod}: iç doğrulama makro F1", loc="left")
    ax.set_xlabel("Dönem")
    ax.set_xticks(range(1, EN_COK_DONEM + 1))
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
eksen[0].set_ylabel("Makro F1")
eksen[1].legend(frameon=False)
fig.tight_layout()
fig.savefig("sonuclar/03_ogrenme_egrileri.png", dpi=150)

# (b) M1, M2 (2. aşama, özgün metin) ve M3, M4 (3 tohum ort. ± std) makro F1
klasik = pd.read_csv("sonuclar/02_metrikler.csv")
klasik = klasik[klasik["surum"] == "ozgun"].set_index("model")["makro_f1"]
adlar = ["M1", "M2", "M3", "M4"]
degerler = [klasik["M1"], klasik["M2"], ozet.loc["M3", "makro_f1_ort"], ozet.loc["M4", "makro_f1_ort"]]
hatalar = [0, 0, ozet.loc["M3", "makro_f1_std"], ozet.loc["M4", "makro_f1_std"]]
renkler = ["#2a78d6", "#2a78d6", "#eb6834", "#eb6834"]   # mavi: klasik, turuncu: BERTurk
fig, ax = plt.subplots(figsize=(7, 4.5))
c = ax.bar(adlar, degerler, yerr=hatalar, capsize=5, width=0.55, color=renkler,
           error_kw={"ecolor": "#0b0b0b", "elinewidth": 1})
ax.bar_label(c, labels=[f"{d:.3f}" + (f"\n±{h:.3f}" if h else "") for d, h in zip(degerler, hatalar)],
             padding=3, color=YAZI, fontsize=9)
ax.set_ylim(0, 1.12)
ax.set_ylabel("Makro F1 (doğrulama)")
ax.set_title("Klasik (mavi) ve BERTurk (turuncu, 3 tohum ort. ± std)", loc="left")
ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig("sonuclar/03_karsilastirma.png", dpi=150)

print(f"\nToplam süre: {(time.time() - baslangic) / 60:.1f} dakika")
print("Grafikler kaydedildi: sonuclar/03_ogrenme_egrileri.png, sonuclar/03_karsilastirma.png")
