# 06_final_test.py
# 6. aşama: FİNAL TEST. Test bölmesi burada ve yalnızca bir kez kullanılır.
# Kurallar:
#   - Hiçbir ayar, eşik veya model seçimi test verisine bakılarak yapılmaz.
#   - Klasik modeller 2. aşamada seçilen ayarlarla eğitimde yeniden eğitilir (deterministik).
#   - M3/M4 için 3. aşamada kaydedilen ağırlıklar kullanılır (yeniden eğitim yok).
#   - LOGO modelleri 4. aşamada seçilen ayarlarla yeniden eğitilir (ağırlıklar saklanmamıştı).
#   - Eşik 0,50 sabittir.

import importlib
import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

import bert_ortak as bo
from ortak import model_kur, olcutler, tablo_hazirla

logo_modulu = importlib.import_module("04_logo_hata")   # LOGO grafik fonksiyonu için
TOHUMLAR = bo.TOHUMLAR
URETICILER = ["cohere", "gemini", "gpt"]
YAZI = "#52514e"
baslangic = time.time()

# ---------------------------------------------------------------
# 1) Veri
# ---------------------------------------------------------------
veri = pd.read_csv("veri/temiz_veri.csv")
cift_uretici = veri[veri["etiket"] == 1].set_index("ornek_no")["uretici_aile"]
veri["cift_uretici"] = veri["ornek_no"].map(cift_uretici)
egitim = veri[veri["bolme"] == "egitim"].reset_index(drop=True)
dogrulama = veri[veri["bolme"] == "dogrulama"].reset_index(drop=True)
test = veri[veri["bolme"] == "test"].reset_index(drop=True)
y_egt, y_test = egitim["etiket"].values, test["etiket"].values
print(f"Test: {len(test)} yorum ({(y_test == 0).sum()} insan + {(y_test == 1).sum()} YZ), "
      f"{test['urun_kimligi'].nunique()} ürün")
print("Test YZ üreticileri:", test.loc[test["etiket"] == 1, "uretici_aile"].value_counts().to_dict())

satirlar = []
olasiliklar = test[["ornek_no", "urun_kimligi", "etiket", "uretici_aile"]].copy()

# ---------------------------------------------------------------
# 2) Klasik modeller: 2. aşamada seçilen ayarlarla eğit, testte ölç
# ---------------------------------------------------------------
ayar2 = pd.read_csv("sonuclar/02_secilen_ayarlar.csv")
for surum in ["ozgun", "normalize"]:
    X_egt, X_test = tablo_hazirla(egitim, surum), tablo_hazirla(test, surum)
    for kod in ["M1", "M2", "M5"]:
        a = ayar2[(ayar2["surum"] == surum) & (ayar2["model"] == kod)].iloc[0]
        boru, _ = model_kur(kod)
        boru.set_params(lr__C=float(a["C"]))
        if kod == "M2":
            boru.set_params(ozellik__transformer_weights={"kelime": 1, "karakter": 1,
                                                          "uslup": float(a["uslup_agirligi"])})
        boru.fit(X_egt, y_egt)
        p = boru.predict_proba(X_test)[:, 1]
        olasiliklar[f"{kod}_{surum}"] = p
        satirlar.append({"surum": surum, "model": kod, "tohum": np.nan, **olcutler(y_test, p)})
        print(f"{surum:9s} {kod}: test makro F1={satirlar[-1]['makro_f1']:.4f} FPR={satirlar[-1]['fpr']:.4f}",
              flush=True)

# ---------------------------------------------------------------
# 3) M3/M4: kayıtlı ağırlıklar (3. aşama) ile testte ölç
# ---------------------------------------------------------------
olcekleyici = joblib.load("modeller/uslup_olcekleyici.joblib")   # 3. aşamada iç eğitimde öğrenildi
kume_test = bo.kume_hazirla(test, olcekleyici)
kume_dog = bo.kume_hazirla(dogrulama, olcekleyici)
olas3_dog = pd.read_csv("sonuclar/03_dogrulama_olasiliklari.csv")
tekrar = []
for kod, uslup_kullan in [("M3", False), ("M4", True)]:
    for tohum in TOHUMLAR:
        model = bo.BertSiniflandirici(uslup_kullan)
        model.load_state_dict(torch.load(f"modeller/{kod}_tohum{tohum}.pt", map_location="cpu"))
        model.to(bo.CIHAZ)
        p = bo.olasilik_hesapla(model, kume_test)
        # Tekrar kontrolü: kayıtlı model doğrulamada 3. aşamadaki olasılıkları veriyor mu?
        p_dog = bo.olasilik_hesapla(model, kume_dog)
        tekrar.append({"model": kod, "tohum": tohum,
                       "dogrulama_olasilik_max_fark": float(np.abs(p_dog - olas3_dog[f"{kod}_tohum{tohum}"]).max())})
        del model
        bo.bellek_bosalt()
        olasiliklar[f"{kod}_tohum{tohum}"] = p
        satirlar.append({"surum": "ozgun", "model": kod, "tohum": tohum, **olcutler(y_test, p)})
        print(f"ozgun     {kod} tohum={tohum}: test makro F1={satirlar[-1]['makro_f1']:.4f} "
              f"FPR={satirlar[-1]['fpr']:.4f}", flush=True)

metrikler = pd.DataFrame(satirlar)
metrikler.round(4).to_csv("sonuclar/06_test_metrikler.csv", index=False)
olasiliklar.to_csv("sonuclar/06_test_olasiliklari.csv", index=False)
pd.DataFrame(tekrar).to_csv("sonuclar/06_tekrar_kontrolu.csv", index=False)
print("\nKayıtlı modellerin doğrulama olasılıklarında en büyük fark:",
      pd.DataFrame(tekrar)["dogrulama_olasilik_max_fark"].max())

# ---------------------------------------------------------------
# 4) Doğrulama ve test yan yana (özgün metin; M3/M4 3 tohum ort. ± std)
# ---------------------------------------------------------------
OLCUTLER = ["makro_f1", "yz_kesinlik", "yz_duyarlilik", "roc_auc", "fpr"]
m2_dog = pd.read_csv("sonuclar/02_metrikler.csv")
m3_dog = pd.read_csv("sonuclar/03_metrikler_tohum.csv")
ozet = []
for kod in ["M1", "M2", "M5", "M3", "M4"]:
    for surum in (["ozgun", "normalize"] if kod in ["M1", "M2", "M5"] else ["ozgun"]):
        t = metrikler[(metrikler["model"] == kod) & (metrikler["surum"] == surum)]
        d = (m2_dog[(m2_dog["model"] == kod) & (m2_dog["surum"] == surum)] if kod in ["M1", "M2", "M5"]
             else m3_dog[m3_dog["model"] == kod])
        satir = {"model": kod, "surum": surum}
        for o in OLCUTLER:
            satir[f"dogrulama_{o}"] = d[o].mean()
            satir[f"test_{o}"] = t[o].mean()
            satir[f"test_{o}_std"] = t[o].std() if len(t) > 1 else np.nan
        ozet.append(satir)
ozet = pd.DataFrame(ozet)
ozet.round(4).to_csv("sonuclar/06_test_ozet.csv", index=False)
print("\n--- Doğrulama ve test (eşik 0,50) ---")
print(ozet[["model", "surum", "dogrulama_makro_f1", "test_makro_f1", "test_makro_f1_std",
            "dogrulama_fpr", "test_fpr", "test_roc_auc"]].round(4).to_string(index=False))

# ---------------------------------------------------------------
# 5) Testte M2 - M1 bootstrap (ürün bazlı, 1.000) ve M4 - M3 (tohum eşleştirmeli)
# ---------------------------------------------------------------
rng = np.random.default_rng(42)
urunler = test["urun_kimligi"].unique()
indeks = {u: np.where(test["urun_kimligi"].values == u)[0] for u in urunler}
ornekler = [np.concatenate([indeks[u] for u in rng.choice(urunler, len(urunler), replace=True)])
            for _ in range(1000)]
bs = []
for surum in ["ozgun", "normalize"]:
    t1 = (olasiliklar[f"M1_{surum}"].values >= 0.5).astype(int)
    t2 = (olasiliklar[f"M2_{surum}"].values >= 0.5).astype(int)
    farklar = np.array([f1_score(y_test[i], t2[i], average="macro") - f1_score(y_test[i], t1[i], average="macro")
                        for i in ornekler])
    nokta = f1_score(y_test, t2, average="macro") - f1_score(y_test, t1, average="macro")
    alt, ust = np.percentile(farklar, [2.5, 97.5])
    bs.append({"surum": surum, "fark_M2_eksi_M1": nokta, "bootstrap_ortalama": farklar.mean(),
               "guven_alt_2.5": alt, "guven_ust_97.5": ust, "fark>0_orani": (farklar > 0).mean()})
bs = pd.DataFrame(bs)
bs.round(4).to_csv("sonuclar/06_test_bootstrap.csv", index=False)
fark43 = (metrikler[metrikler["model"] == "M4"].set_index("tohum")["makro_f1"]
          - metrikler[metrikler["model"] == "M3"].set_index("tohum")["makro_f1"])
fark43.rename("M4_eksi_M3_makro_f1").round(4).to_csv("sonuclar/06_test_M4_eksi_M3.csv")
print(f"\n--- Test: M2 - M1 makro F1 (1.000 bootstrap, {len(urunler)} ürün) ---")
print(bs.round(4).to_string(index=False))
print("--- Test: M4 - M3 makro F1 (tohum bazında) ---")
print(fark43.round(4).to_string(), f"\nortalama={fark43.mean():.4f} std={fark43.std():.4f}")

# ---------------------------------------------------------------
# 6) LOGO testte: 4. aşamada seçilen ayarlarla yeniden eğit, testte ölç
# ---------------------------------------------------------------
ayar4 = pd.read_csv("sonuclar/04_logo_ayarlar.csv")
olas4_dog = pd.read_csv("sonuclar/04_logo_olasiliklari.csv")
logo_satir = []


def logo_kaydet(dislanan, model, kosul, tohum, y, p):
    logo_satir.append({"dislanan": dislanan, "model": model, "kosul": kosul, "tohum": tohum,
                       "n_insan": int((y == 0).sum()), "n_yz": int((y == 1).sum()), **olcutler(y, p)})


for dislanan in URETICILER:
    t0 = time.time()
    egt = egitim[egitim["cift_uretici"] != dislanan].reset_index(drop=True)
    maske = ((test["etiket"] == 0) | (test["uretici_aile"] == dislanan)).values
    olc = test[maske].reset_index(drop=True)
    y_olc = olc["etiket"].values
    maske_dog = ((dogrulama["etiket"] == 0) | (dogrulama["uretici_aile"] == dislanan)).values
    dog_olc = dogrulama[maske_dog].reset_index(drop=True)
    print(f"\n=== Test LOGO, dışlanan: {dislanan} | ölçüm {int((y_olc == 0).sum())} insan + "
          f"{int((y_olc == 1).sum())} YZ ===", flush=True)

    # Karşılaştırma tabanı: 3 üreticiyle eğitilmiş modellerin aynı test alt kümesi
    for kod in ["M1", "M2"]:
        logo_kaydet(dislanan, kod, "tum_ureticiler", np.nan, y_olc, olasiliklar.loc[maske, f"{kod}_ozgun"].values)
    for kod in ["M3", "M4"]:
        for tohum in TOHUMLAR:
            logo_kaydet(dislanan, kod, "tum_ureticiler", tohum, y_olc,
                        olasiliklar.loc[maske, f"{kod}_tohum{tohum}"].values)

    # M1/M2: 4. aşamada LOGO eğitiminde seçilen ayarlar
    X_egt, X_olc = tablo_hazirla(egt, "ozgun"), tablo_hazirla(olc, "ozgun")
    for kod in ["M1", "M2"]:
        secilen = json.loads(ayar4[(ayar4["dislanan"] == dislanan) & (ayar4["model"] == kod)].iloc[0]["ayar"])
        boru, _ = model_kur(kod)
        boru.set_params(**secilen)
        boru.fit(X_egt, egt["etiket"].values)
        logo_kaydet(dislanan, kod, "logo", np.nan, y_olc, boru.predict_proba(X_olc)[:, 1])
        print(f"  {kod}: makro F1={logo_satir[-1]['makro_f1']:.4f} YZ duyarlılık="
              f"{logo_satir[-1]['yz_duyarlilik']:.4f} FPR={logo_satir[-1]['fpr']:.4f}", flush=True)

    # M3/M4: aynı iç bölme, ölçekleme iç eğitimde; ayarlar 4. aşamadan
    ic_egt, ic_dog = bo.ic_bolme(egt)
    olc_ = bo.olcekleyici_ogren(ic_egt)
    kume_egt, kume_ic = bo.kume_hazirla(ic_egt, olc_), bo.kume_hazirla(ic_dog, olc_)
    kume_olc, kume_dog_olc = bo.kume_hazirla(olc, olc_), bo.kume_hazirla(dog_olc, olc_)
    for kod, uslup_kullan in [("M3", False), ("M4", True)]:
        secilen = json.loads(ayar4[(ayar4["dislanan"] == dislanan) & (ayar4["model"] == kod)].iloc[0]["ayar"])
        for tohum in TOHUMLAR:
            model, _, donem, _ = bo.egit(uslup_kullan, secilen["ogrenme_orani"], secilen["batch"],
                                         tohum, kume_egt, kume_ic)
            p = bo.olasilik_hesapla(model, kume_olc)
            # Tekrar kontrolü: yeniden eğitilen modelin doğrulama skoru 4. aşamaya ne kadar yakın?
            p_dog = bo.olasilik_hesapla(model, kume_dog_olc)
            eski = olas4_dog.loc[maske_dog, f"{dislanan}_{kod}_tohum{tohum}"].values
            del model
            bo.bellek_bosalt()
            logo_kaydet(dislanan, kod, "logo", tohum, y_olc, p)
            logo_satir[-1]["dogrulama_makro_f1_yeni"] = olcutler(dog_olc["etiket"].values, p_dog)["makro_f1"]
            logo_satir[-1]["dogrulama_makro_f1_4asama"] = olcutler(dog_olc["etiket"].values, eski)["makro_f1"]
            print(f"  {kod} tohum={tohum} (dönem {donem}): makro F1={logo_satir[-1]['makro_f1']:.4f} "
                  f"YZ duyarlılık={logo_satir[-1]['yz_duyarlilik']:.4f} FPR={logo_satir[-1]['fpr']:.4f} | "
                  f"doğrulama yeni/4.aşama={logo_satir[-1]['dogrulama_makro_f1_yeni']:.4f}/"
                  f"{logo_satir[-1]['dogrulama_makro_f1_4asama']:.4f}", flush=True)
    print(f"  senaryo süresi: {(time.time() - t0) / 60:.1f} dk", flush=True)

logo = pd.DataFrame(logo_satir)
logo.round(4).to_csv("sonuclar/06_test_logo_metrikler.csv", index=False)
OZET = ["makro_f1", "yz_duyarlilik", "fpr", "roc_auc", "yz_kesinlik"]
logo_ozet = logo.groupby(["dislanan", "model", "kosul"])[OZET].agg(["mean", "std"])
logo_ozet.columns = [f"{s}_{'ort' if a == 'mean' else 'std'}" for s, a in logo_ozet.columns]
logo_ozet = logo_ozet.reset_index()
logo_ozet.round(4).to_csv("sonuclar/06_test_logo_ozet.csv", index=False)
print("\n--- Test LOGO özeti ---")
print(logo_ozet[["dislanan", "model", "kosul", "makro_f1_ort", "yz_duyarlilik_ort", "yz_duyarlilik_std",
                 "fpr_ort", "roc_auc_ort"]].round(4).to_string(index=False))
logo_modulu.logo_grafik("sonuclar/06_test_logo_ozet.csv", "sonuclar/06_test_logo.png")

# ---------------------------------------------------------------
# 7) Grafik: doğrulama ve test makro F1 / FPR (özgün metin)
# ---------------------------------------------------------------
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": YAZI,
                     "xtick.color": YAZI, "ytick.color": YAZI,
                     "axes.spines.top": False, "axes.spines.right": False})
o = ozet[ozet["surum"] == "ozgun"].set_index("model").loc[["M1", "M2", "M5", "M3", "M4"]]
fig, eksen = plt.subplots(1, 2, figsize=(12, 4.5))
x = np.arange(len(o))
for ax, olcut, baslik, ust in [(eksen[0], "makro_f1", "Makro F1", 1.1), (eksen[1], "fpr", "Yanlış pozitif oranı", 0.45)]:
    c1 = ax.bar(x - 0.2, o[f"dogrulama_{olcut}"], width=0.38, color="#2a78d6", label="doğrulama")
    c2 = ax.bar(x + 0.2, o[f"test_{olcut}"], width=0.38, color="#eb6834", label="test")
    std = o[f"test_{olcut}_std"].values
    for i in np.where(~np.isnan(std))[0]:      # hata çubuğu yalnız M3/M4 (3 tohum)
        ax.errorbar(x[i] + 0.2, o[f"test_{olcut}"].iloc[i], yerr=std[i], fmt="none", ecolor="#0b0b0b",
                    elinewidth=1, capsize=3)
    ax.bar_label(c1, fmt="%.3f", padding=2, color=YAZI, fontsize=8)
    ax.bar_label(c2, fmt="%.3f", padding=2, color=YAZI, fontsize=8)
    ax.set_xticks(x, o.index)
    ax.set_ylim(0, ust)
    ax.set_title(f"{baslik} (M3/M4: 3 tohum ort.)", loc="left")
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)
eksen[0].legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig("sonuclar/06_dogrulama_test.png", dpi=150)
print("Grafikler kaydedildi: sonuclar/06_dogrulama_test.png, sonuclar/06_test_logo.png")
print(f"\nToplam süre: {(time.time() - baslangic) / 60:.1f} dakika")
