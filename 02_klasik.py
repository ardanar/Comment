# 02_klasik.py
# 2. aşama: 12 üslup özelliği + klasik modeller (M1, M2, M5).
# Ayar seçimi yalnızca eğitimde (5 katlı StratifiedGroupKFold), ölçüm doğrulamada.
# Test bölmesi bu dosyada HİÇ kullanılmaz.

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from ortak import USLUP_SUTUNLARI, model_kur, olcutler, tablo_hazirla

TOHUM = 42
os.makedirs("sonuclar", exist_ok=True)

# ---------------------------------------------------------------
# 1) Veriyi oku; test bölmesini en başta dışarıda bırak
# ---------------------------------------------------------------
veri = pd.read_csv("veri/temiz_veri.csv")
veri = veri[veri["bolme"] != "test"].reset_index(drop=True)   # test'e dokunma
egitim = veri[veri["bolme"] == "egitim"].reset_index(drop=True)
dogrulama = veri[veri["bolme"] == "dogrulama"].reset_index(drop=True)
print(f"Eğitim: {len(egitim)} yorum, {egitim['urun_kimligi'].nunique()} ürün")
print(f"Doğrulama: {len(dogrulama)} yorum, {dogrulama['urun_kimligi'].nunique()} ürün")


# ---------------------------------------------------------------
# 2-4) Türkçe küçük harf, normalize metin, 12 üslup özelliği, ölçütler ve
#      model kurucuları (M1, M2, M5) ortak.py dosyasındadır;
#      sonraki aşamalar da aynı fonksiyonları kullanır.
# ---------------------------------------------------------------

# ---------------------------------------------------------------
# 6) Eğit: 3 model x 2 metin sürümü
# ---------------------------------------------------------------
y_egt = egitim["etiket"].values
y_dog = dogrulama["etiket"].values
gruplar = egitim["urun_kimligi"].values
katlar = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=TOHUM)

metrik_satirlari, ayar_satirlari = [], []
tahminler = {}        # bootstrap için: (surum, model) -> doğrulama olasılıkları
uslup_ozetleri = []

for surum in ["ozgun", "normalize"]:
    X_egt = tablo_hazirla(egitim, surum)
    X_dog = tablo_hazirla(dogrulama, surum)

    # Üslup özelliklerinin eğitimdeki sınıf ortalamaları (yorum için)
    ozet = X_egt[USLUP_SUTUNLARI].groupby(y_egt).mean().T
    ozet.columns = [f"{surum}_insan", f"{surum}_yz"]
    uslup_ozetleri.append(ozet)

    for kod in ["M1", "M2", "M5"]:
        boru, izgara = model_kur(kod)
        arama = GridSearchCV(boru, izgara, scoring="f1_macro", cv=katlar, n_jobs=-1)
        arama.fit(X_egt, y_egt, groups=gruplar)     # yalnızca eğitim verisi

        olasilik = arama.predict_proba(X_dog)[:, 1]  # doğrulamada ölç
        tahminler[(surum, kod)] = olasilik

        satir = {"surum": surum, "model": kod, **olcutler(y_dog, olasilik)}
        metrik_satirlari.append(satir)

        secilen = arama.best_params_
        ayar_satirlari.append({
            "surum": surum, "model": kod,
            "C": secilen["lr__C"],
            "uslup_agirligi": secilen.get("ozellik__transformer_weights", {}).get("uslup", "-"),
            "egitim_cv_makro_f1": round(arama.best_score_, 4),
        })
        print(f"{surum:9s} {kod}: seçilen {secilen} | eğitim-CV makro F1={arama.best_score_:.4f} "
              f"| doğrulama makro F1={satir['makro_f1']:.4f}")

metrikler = pd.DataFrame(metrik_satirlari)
ayarlar = pd.DataFrame(ayar_satirlari)
uslup_ozet = pd.concat(uslup_ozetleri, axis=1)
metrikler.round(4).to_csv("sonuclar/02_metrikler.csv", index=False)
ayarlar.to_csv("sonuclar/02_secilen_ayarlar.csv", index=False)
uslup_ozet.round(4).to_csv("sonuclar/02_uslup_ozet_egitim.csv")

# Doğrulama olasılıkları (4. aşamada karşılaştırma ve hata analizi için)
olasiliklar = dogrulama[["ornek_no", "urun_kimligi", "etiket", "uretici_aile"]].copy()
for (surum, kod), olasilik in tahminler.items():
    olasiliklar[f"{kod}_{surum}"] = olasilik
olasiliklar.to_csv("sonuclar/02_dogrulama_olasiliklari.csv", index=False)

print("\n--- Seçilen ayarlar ---")
print(ayarlar.to_string(index=False))
print("\n--- Doğrulama ölçütleri (eşik 0,50) ---")
print(metrikler.round(4).to_string(index=False))
print("\n--- Üslup özellikleri: eğitim sınıf ortalamaları ---")
print(uslup_ozet.round(4).to_string())

# ---------------------------------------------------------------
# 7) Ürün bazlı bootstrap: M2 - M1 makro F1 farkı
# ---------------------------------------------------------------
# Doğrulamadaki ürünler iadeli seçilir; seçilen ürünün tüm yorumları örneğe girer.
rng = np.random.default_rng(TOHUM)
urunler = dogrulama["urun_kimligi"].unique()
urun_indeksi = {u: np.where(dogrulama["urun_kimligi"].values == u)[0] for u in urunler}
TEKRAR = 1000

# Her tekrarda aynı ürün örneği iki sürüm için de kullanılır
ornekler = [np.concatenate([urun_indeksi[u] for u in rng.choice(urunler, size=len(urunler), replace=True)])
            for _ in range(TEKRAR)]

bootstrap_satirlari = []
for surum in ["ozgun", "normalize"]:
    t1 = (tahminler[(surum, "M1")] >= 0.5).astype(int)
    t2 = (tahminler[(surum, "M2")] >= 0.5).astype(int)
    farklar = np.array([f1_score(y_dog[i], t2[i], average="macro") -
                        f1_score(y_dog[i], t1[i], average="macro") for i in ornekler])
    nokta = f1_score(y_dog, t2, average="macro") - f1_score(y_dog, t1, average="macro")
    alt, ust = np.percentile(farklar, [2.5, 97.5])
    bootstrap_satirlari.append({"surum": surum, "fark_M2_eksi_M1": nokta,
                                "bootstrap_ortalama": farklar.mean(),
                                "guven_alt_2.5": alt, "guven_ust_97.5": ust,
                                "fark>0_orani": (farklar > 0).mean()})

bootstrap = pd.DataFrame(bootstrap_satirlari)
bootstrap.round(4).to_csv("sonuclar/02_bootstrap.csv", index=False)
print(f"\n--- M2 - M1 makro F1 farkı ({TEKRAR} tekrar, {len(urunler)} ürün, %95 GA) ---")
print(bootstrap.round(4).to_string(index=False))

# ---------------------------------------------------------------
# 8) Grafikler
# ---------------------------------------------------------------
YAZI = "#52514e"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": YAZI,
                     "xtick.color": YAZI, "ytick.color": YAZI})

# (a) Karışıklık matrisleri: satır = metin sürümü, sütun = model
fig, eksen = plt.subplots(2, 3, figsize=(12, 7.5))
for i, surum in enumerate(["ozgun", "normalize"]):
    for j, kod in enumerate(["M1", "M2", "M5"]):
        ax = eksen[i, j]
        s = metrikler[(metrikler["surum"] == surum) & (metrikler["model"] == kod)].iloc[0]
        km = np.array([[s["TN"], s["FP"]], [s["FN"], s["TP"]]])
        ax.imshow(km, cmap="Blues", vmin=0, vmax=len(y_dog) / 2)
        for a in range(2):
            for b in range(2):
                ax.text(b, a, int(km[a, b]), ha="center", va="center", fontsize=13,
                        color="white" if km[a, b] > len(y_dog) / 4 else "#0b0b0b")
        ax.set_xticks([0, 1], ["insan", "YZ"])
        ax.set_yticks([0, 1], ["insan", "YZ"])
        ax.set_xlabel("Tahmin")
        ax.set_ylabel("Gerçek")
        ax.set_title(f"{kod} – {surum}\nmakro F1={s['makro_f1']:.3f}  FPR={s['fpr']:.3f}", fontsize=10)
fig.suptitle("Doğrulama bölmesi karışıklık matrisleri", x=0.01, ha="left")
fig.tight_layout()
fig.savefig("sonuclar/02_karisiklik_matrisleri.png", dpi=150)

# (b) Makro F1 karşılaştırması
fig, ax = plt.subplots(figsize=(8, 4.5))
modeller = ["M1", "M2", "M5"]
x = np.arange(len(modeller))
g = 0.38
for k, (surum, renk) in enumerate([("ozgun", "#2a78d6"), ("normalize", "#eb6834")]):
    deger = [metrikler[(metrikler["surum"] == surum) & (metrikler["model"] == m)]["makro_f1"].iloc[0]
             for m in modeller]
    c = ax.bar(x + (k - 0.5) * g, deger, width=g - 0.02, color=renk, label=surum)
    ax.bar_label(c, fmt="%.3f", padding=2, color=YAZI, fontsize=9)
ax.set_xticks(x, modeller)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Makro F1 (doğrulama)")
ax.set_title("Model ve metin sürümüne göre makro F1", loc="left")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
ax.set_axisbelow(True)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("sonuclar/02_makro_f1.png", dpi=150)
print("\nGrafikler kaydedildi: sonuclar/02_karisiklik_matrisleri.png, sonuclar/02_makro_f1.png")
