# 05_kisayol_katsayi.py
# 5. aşama (doğrulama bölmesinde):
#   (A) Uzunluk kısa yol kontrolü: yalnız kelime sayısı modeli (L0), uzunluk özellikleri
#       çıkarılmış M2/M5 ve kelime sayısına göre dengelenmiş alt kümede karşılaştırma.
#   (B) Katsayı yorumu: M1, M2, M5'in en etkili özellikleri.
#   (C) Hata incelemesi: M3'ün 3 tohumundan en az birinin yanıldığı 20-30 örnek + basit göstergeler.
# Test bölmesi bu dosyada HİÇ kullanılmaz.

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import regex
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ortak import USLUP_SUTUNLARI, lojistik, model_kur, olcutler, tablo_hazirla

TOHUM = 42
UZUNLUK_SUTUNLARI = ["kelime_sayisi", "ort_kelime_uzunlugu", "cumle_basina_kelime"]
YAZI = "#52514e"

# ---------------------------------------------------------------
# 1) Veri (test dışarıda)
# ---------------------------------------------------------------
veri = pd.read_csv("veri/temiz_veri.csv")
veri = veri[veri["bolme"] != "test"].reset_index(drop=True)
egitim = veri[veri["bolme"] == "egitim"].reset_index(drop=True)
dogrulama = veri[veri["bolme"] == "dogrulama"].reset_index(drop=True)
X_egt, X_dog = tablo_hazirla(egitim, "ozgun"), tablo_hazirla(dogrulama, "ozgun")
y_egt, y_dog = egitim["etiket"].values, dogrulama["etiket"].values
gruplar = egitim["urun_kimligi"].values
katlar = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=TOHUM)


def sec_ve_olc(boru, izgara):
    # Ayar yalnız eğitimde (5 katlı, ürün gruplu) seçilir; doğrulamada ölçülür
    arama = GridSearchCV(boru, izgara, scoring="f1_macro", cv=katlar, n_jobs=-1)
    arama.fit(X_egt, y_egt, groups=gruplar)
    return arama, arama.predict_proba(X_dog)[:, 1]


def uslup_modeli(sutunlar):
    # Verilen üslup sütunlarıyla ölçekleme + lojistik regresyon
    return Pipeline([("ozellik", ColumnTransformer([("uslup", StandardScaler(), sutunlar)])),
                     ("lr", lojistik())])


# ---------------------------------------------------------------
# (A1) Uzunluk kontrol modelleri
# ---------------------------------------------------------------
satirlar = []
olasiliklar = {}

# L0: yalnız kelime sayısı
arama, p = sec_ve_olc(uslup_modeli(["kelime_sayisi"]), {"lr__C": [0.1, 1, 10]})
olasiliklar["L0"] = p
satirlar.append({"model": "L0 (yalnız kelime sayısı)", **olcutler(y_dog, p)})

# M5 uzunluksuz: 12 üslup özelliğinden 3 uzunluk özelliği çıkarılmış
uzunluksuz = [s for s in USLUP_SUTUNLARI if s not in UZUNLUK_SUTUNLARI]
arama, p = sec_ve_olc(uslup_modeli(uzunluksuz), {"lr__C": [0.1, 1, 10]})
satirlar.append({"model": "M5 uzunluksuz (9 özellik)", **olcutler(y_dog, p)})

# M2 uzunluksuz: M2'nin üslup bloğundan uzunluk özellikleri çıkarılmış
boru, izgara = model_kur("M2")
boru.set_params(ozellik__transformers=[t if t[0] != "uslup" else ("uslup", StandardScaler(), uzunluksuz)
                                       for t in boru.named_steps["ozellik"].transformers])
arama, p = sec_ve_olc(boru, izgara)
olasiliklar["M2_uzunluksuz"] = p
satirlar.append({"model": "M2 uzunluksuz", **olcutler(y_dog, p)})

# Karşılaştırma için 2. aşamadaki M1, M2, M5 (özgün)
m2 = pd.read_csv("sonuclar/02_metrikler.csv")
for kod in ["M1", "M2", "M5"]:
    s = m2[(m2["surum"] == "ozgun") & (m2["model"] == kod)].iloc[0].to_dict()
    satirlar.append({"model": f"{kod} (2. aşama)", **{k: s[k] for k in s if k not in ["surum", "model"]}})

uzunluk = pd.DataFrame(satirlar)
uzunluk.round(4).to_csv("sonuclar/05_uzunluk_kontrolu.csv", index=False)
print("--- (A1) Uzunluk kontrolü (doğrulama) ---")
print(uzunluk[["model", "makro_f1", "yz_duyarlilik", "fpr", "roc_auc"]].round(4).to_string(index=False))

# ---------------------------------------------------------------
# (A2) Kelime sayısına göre dengelenmiş alt küme
# ---------------------------------------------------------------
# Her kelime sayısı k için insan ve YZ'den eşit sayıda (min) örnek seçilir:
# bu alt kümede uzunluk tek başına sınıfı ele veremez.
rng = np.random.default_rng(TOHUM)
kelime = X_dog["kelime_sayisi"].values
secilen = []
for k in np.unique(kelime):
    insan_i = np.where((kelime == k) & (y_dog == 0))[0]
    yz_i = np.where((kelime == k) & (y_dog == 1))[0]
    n = min(len(insan_i), len(yz_i))
    if n > 0:
        secilen += list(rng.choice(insan_i, n, replace=False)) + list(rng.choice(yz_i, n, replace=False))
secilen = np.array(sorted(secilen))
y_den = y_dog[secilen]
print(f"\nDengeli alt küme: {len(secilen)} yorum ({(y_den == 0).sum()} insan + {(y_den == 1).sum()} YZ) / {len(y_dog)}")

olas2 = pd.read_csv("sonuclar/02_dogrulama_olasiliklari.csv")
olas3 = pd.read_csv("sonuclar/03_dogrulama_olasiliklari.csv")
assert (olas2["ornek_no"].values == dogrulama["ornek_no"].values).all()
assert (olas3["ornek_no"].values == dogrulama["ornek_no"].values).all()

dengeli = []
for ad, p in [("L0", olasiliklar["L0"]), ("M1", olas2["M1_ozgun"].values), ("M2", olas2["M2_ozgun"].values)]:
    tum, den = olcutler(y_dog, p), olcutler(y_den, p[secilen])
    dengeli.append({"model": ad, "makro_f1_tum": tum["makro_f1"], "makro_f1_dengeli": den["makro_f1"],
                    "fpr_dengeli": den["fpr"], "auc_dengeli": den["roc_auc"]})
for kod in ["M3", "M4"]:
    tum = [olcutler(y_dog, olas3[f"{kod}_tohum{t}"].values)["makro_f1"] for t in [42, 123, 2026]]
    den = [olcutler(y_den, olas3[f"{kod}_tohum{t}"].values[secilen]) for t in [42, 123, 2026]]
    dengeli.append({"model": f"{kod} (3 tohum ort.)", "makro_f1_tum": np.mean(tum),
                    "makro_f1_dengeli": np.mean([d["makro_f1"] for d in den]),
                    "fpr_dengeli": np.mean([d["fpr"] for d in den]),
                    "auc_dengeli": np.mean([d["roc_auc"] for d in den])})
dengeli = pd.DataFrame(dengeli)
dengeli["fark"] = dengeli["makro_f1_dengeli"] - dengeli["makro_f1_tum"]
dengeli.round(4).to_csv("sonuclar/05_uzunluk_dengeli.csv", index=False)
print(dengeli.round(4).to_string(index=False))

# ---------------------------------------------------------------
# (B) Katsayılar: 2. aşamada seçilen ayarlarla eğitimde yeniden eğit
# ---------------------------------------------------------------
ayar = pd.read_csv("sonuclar/02_secilen_ayarlar.csv")
ayar = ayar[ayar["surum"] == "ozgun"].set_index("model")


def egitilmis(kod):
    boru, _ = model_kur(kod)
    boru.set_params(lr__C=float(ayar.loc[kod, "C"]))
    if kod == "M2":
        boru.set_params(ozellik__transformer_weights={"kelime": 1, "karakter": 1,
                                                      "uslup": float(ayar.loc[kod, "uslup_agirligi"])})
    return boru.fit(X_egt, y_egt)


katsayi_tablolari = {}
for kod in ["M1", "M2", "M5"]:
    boru = egitilmis(kod)
    adlar = boru.named_steps["ozellik"].get_feature_names_out()
    agirlik = boru.named_steps["ozellik"].transformer_weights or {}
    tablo = pd.DataFrame({"blok": [a.split("__", 1)[0] for a in adlar],
                          "ozellik": [a.split("__", 1)[1] for a in adlar],
                          "katsayi": boru.named_steps["lr"].coef_[0]})
    # M2'de üslup bloğu 0,1 ile çarpıldığı için 1 std'lik etki = katsayı x ağırlık
    tablo["etki"] = tablo["katsayi"] * tablo["blok"].map(lambda b: agirlik.get(b, 1))
    katsayi_tablolari[kod] = tablo

for kod in ["M1", "M2"]:
    t = katsayi_tablolari[kod]
    uc = pd.concat([t.nlargest(20, "etki").assign(yon="YZ"), t.nsmallest(20, "etki").assign(yon="insan")])
    uc.round(4).to_csv(f"sonuclar/05_katsayilar_{kod}.csv", index=False)

uslup_kats = (katsayi_tablolari["M5"][["ozellik", "katsayi"]].rename(columns={"katsayi": "M5_katsayi"})
              .merge(katsayi_tablolari["M2"].query("blok == 'uslup'")[["ozellik", "etki"]]
                     .rename(columns={"etki": "M2_etki"}), on="ozellik")
              .sort_values("M5_katsayi"))
uslup_kats.round(4).to_csv("sonuclar/05_uslup_katsayilari.csv", index=False)

t = katsayi_tablolari["M1"]
print("\n--- (B) M1: YZ yönündeki en güçlü 12 özellik ---")
print(t.nlargest(12, "katsayi")[["blok", "ozellik", "katsayi"]].round(3).to_string(index=False))
print("--- M1: insan yönündeki en güçlü 12 özellik ---")
print(t.nsmallest(12, "katsayi")[["blok", "ozellik", "katsayi"]].round(3).to_string(index=False))
print("--- Üslup katsayıları (M5; M2'de etki = katsayı x 0,1) ---")
print(uslup_kats.round(3).to_string(index=False))
m2_blok = katsayi_tablolari["M2"].groupby("blok")["etki"].apply(lambda s: s.abs().sum())
print("M2 blok başına toplam |etki|:", m2_blok.round(2).to_dict())

# Grafik: M1 en güçlü 15+15 özellik ve M5 üslup katsayıları
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": YAZI,
                     "xtick.color": YAZI, "ytick.color": YAZI,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, eksen = plt.subplots(1, 2, figsize=(13, 7), gridspec_kw={"width_ratios": [1.2, 1]})
uc = pd.concat([t.nsmallest(15, "katsayi"), t.nlargest(15, "katsayi").iloc[::-1]])
etiket = [f"{'kel' if b == 'kelime' else 'kar'}: '{o.replace(' ', '_')}'" for b, o in zip(uc["blok"], uc["ozellik"])]
ax = eksen[0]
ax.barh(range(len(uc)), uc["katsayi"], color=["#2a78d6" if k < 0 else "#eb6834" for k in uc["katsayi"]], height=0.7)
ax.set_yticks(range(len(uc)), etiket)
ax.axvline(0, color="#c3c2b7", linewidth=1)
ax.set_title("M1: en güçlü özellikler (turuncu = YZ, mavi = insan)", loc="left")
ax.set_xlabel("Katsayı (kel = sözcük, kar = karakter n-gram; _ = boşluk)")
ax = eksen[1]
u = uslup_kats
ax.barh(range(len(u)), u["M5_katsayi"], color=["#2a78d6" if k < 0 else "#eb6834" for k in u["M5_katsayi"]], height=0.7)
ax.set_yticks(range(len(u)), u["ozellik"])
ax.axvline(0, color="#c3c2b7", linewidth=1)
ax.set_title("M5: üslup katsayıları (1 std artışın etkisi)", loc="left")
ax.set_xlabel("Katsayı (ölçeklenmiş özellik)")
for a in eksen:
    a.grid(axis="x", color="#e6e5e0", linewidth=0.8)
    a.set_axisbelow(True)
fig.tight_layout()
fig.savefig("sonuclar/05_katsayilar.png", dpi=150)

# ---------------------------------------------------------------
# (C) Hata incelemesi: M3'ün en az bir tohumunun yanıldığı örnekler
# ---------------------------------------------------------------
sut = [f"M3_tohum{t}" for t in [42, 123, 2026]]
hata = dogrulama[["ornek_no", "kategori", "puan", "uretici_aile", "etiket", "yorum_metni"]].copy()
hata["ort_yz_olasiligi"] = olas3[sut].mean(axis=1).values
hata["yanilan_tohum"] = (olas3[sut].values >= 0.5).astype(int).__ne__(y_dog[:, None]).sum(axis=1)

# Basit, otomatik hesaplanan göstergeler (nitel incelemeye yardımcı)
metin = hata["yorum_metni"]
hata["kelime_sayisi"] = X_dog["kelime_sayisi"].values
hata["kucuk_harfle_basliyor"] = metin.str[0].str.islower()
hata["noktalama_yok"] = ~metin.apply(lambda m: bool(regex.search(r"\p{P}", m)))
hata["turkce_karakter_yok"] = ~metin.str.contains("[çğıöşüÇĞİÖŞÜ]")
hata["kargo_paket_kalibi"] = metin.str.lower().str.contains("kargo|paket")

yanlis_alarm = hata[(hata["etiket"] == 0) & (hata["yanilan_tohum"] > 0)].sort_values("ort_yz_olasiligi", ascending=False)
kacan = hata[(hata["etiket"] == 1) & (hata["yanilan_tohum"] > 0)].sort_values("ort_yz_olasiligi")
pd.concat([yanlis_alarm.assign(hata_turu="yanlis_alarm"), kacan.assign(hata_turu="kacan_yz")]).round(4).to_csv(
    "sonuclar/05_hata_ornekleri.csv", index=False)

# Göstergelerin hatalı ve doğru sınıflanmış gruplarda görülme oranı
GOSTERGE = ["kucuk_harfle_basliyor", "noktalama_yok", "turkce_karakter_yok", "kargo_paket_kalibi"]
gruplar_tablo = {
    "yanlis_alarm (insan)": yanlis_alarm,
    "dogru_insan": hata[(hata["etiket"] == 0) & (hata["yanilan_tohum"] == 0)],
    "kacan_yz": kacan,
    "dogru_yz": hata[(hata["etiket"] == 1) & (hata["yanilan_tohum"] == 0)],
}
gosterge = pd.DataFrame({ad: {"n": len(g), **{s: g[s].mean() for s in GOSTERGE},
                              "ort_kelime": g["kelime_sayisi"].mean()} for ad, g in gruplar_tablo.items()}).T
gosterge.round(3).to_csv("sonuclar/05_hata_gostergeleri.csv")

print(f"\n--- (C) Hata incelemesi: {len(yanlis_alarm)} yanlış alarm + {len(kacan)} kaçan YZ "
      f"(M3'ün en az bir tohumu yanıldı) ---")
print("Kaçan YZ üreticileri:", kacan["uretici_aile"].value_counts().to_dict())
print(gosterge.round(3).to_string())
print("\nGrafik kaydedildi: sonuclar/05_katsayilar.png")
