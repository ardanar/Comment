# 01_veri.py
# 1. aşama: veri temizliği, insan-YZ eşleştirmesi, tekrar ve sızıntı kontrolü,
# dağılım tabloları ve grafikleri.
# Orijinal CSV'ler yalnızca okunur; temiz veri veri/temiz_veri.csv dosyasına yazılır.

import os
import re

import matplotlib
matplotlib.use("Agg")  # grafikleri ekrana değil dosyaya çiz
import matplotlib.pyplot as plt
import pandas as pd

# ---------------------------------------------------------------
# 0) Klasörler ve renkler
# ---------------------------------------------------------------
os.makedirs("sonuclar", exist_ok=True)
os.makedirs("veri", exist_ok=True)

RENK_INSAN = "#2a78d6"   # mavi
RENK_YZ = "#eb6834"      # turuncu
RENK_URETICI = {"cohere": "#2a78d6", "gemini": "#eb6834", "gpt": "#1baf7a"}
YAZI_RENGI = "#52514e"   # eksen ve etiket yazıları için gri

# ---------------------------------------------------------------
# 1) CSV'leri oku
# ---------------------------------------------------------------
insan = pd.read_csv("insan_yorumlari_1500.csv")
yz = pd.read_csv("yz_yorumlari_1500.csv")
print(f"Okunan insan yorumu: {len(insan)}")
print(f"Okunan YZ yorumu   : {len(yz)}")

# ---------------------------------------------------------------
# 2) İnsan yorumlarında "Devamını Oku" kalıntısını temizle
# ---------------------------------------------------------------
# Site, uzun yorumları kesip sonuna "Devamını Oku" eklemiş.
# Kesilme kelimenin ortasında olduğu için kalıntıdan önceki son kelime de yarım.
# Bu yüzden: önce "Devamını Oku" silinir, sonra son kelime atılır.
KALINTI = re.compile(r"\s*Devamını Oku\s*$")


def devamini_oku_temizle(metin):
    if not KALINTI.search(metin):
        return metin                          # kalıntı yoksa metne dokunma
    metin = KALINTI.sub("", metin)            # "Devamını Oku" sil
    kelimeler = metin.split()
    return " ".join(kelimeler[:-1])           # yarım kalan son kelimeyi at


insan["ham_metin"] = insan["yorum_metni"]
insan["yorum_metni"] = insan["yorum_metni"].apply(devamini_oku_temizle)
degisen = insan["ham_metin"] != insan["yorum_metni"]
print(f"\n'Devamını Oku' temizlenen insan yorumu: {degisen.sum()}")
for _, satir in insan[degisen].head(3).iterrows():
    print("  ÖNCE :", satir["ham_metin"][-60:])
    print("  SONRA:", satir["yorum_metni"][-60:])

# Baştaki/sondaki boşluklar iki sınıfta da kırpılır
insan["yorum_metni"] = insan["yorum_metni"].str.strip()
yz["yorum_metni"] = yz["yorum_metni"].str.strip()

# ---------------------------------------------------------------
# 3) Yalnızca YZ eşi olan insan yorumlarını tut (ornek_no ile)
# ---------------------------------------------------------------
insan = insan[insan["ornek_no"].isin(yz["ornek_no"])].copy()
print(f"\nYZ eşi olan insan yorumu: {len(insan)}")

# Her çiftte ürün ve bölme aynı olmalı (YZ satırı insandan miras almıştı)
cift = insan.merge(yz, on="ornek_no", suffixes=("_insan", "_yz"))
assert (cift["urun_kimligi_insan"] == cift["urun_kimligi_yz"]).all(), "Çiftte ürün farklı!"
assert (cift["bolme_insan"] == cift["bolme_yz"]).all(), "Çiftte bölme farklı!"
print("Her çiftte ürün ve bölme aynı: EVET")

# ---------------------------------------------------------------
# 4) İki sınıfı tek tabloda birleştir
# ---------------------------------------------------------------
insan["etiket"] = 0
insan["uretici_aile"] = "insan"
ortak = ["ornek_no", "urun_kimligi", "kategori", "puan", "bolme",
         "etiket", "uretici_aile", "yorum_metni"]
veri = pd.concat([insan[ortak], yz[ortak]], ignore_index=True)
veri = veri.sort_values(["ornek_no", "etiket"]).reset_index(drop=True)

# ---------------------------------------------------------------
# 5) Birebir tekrarları çiftiyle birlikte çıkar
# ---------------------------------------------------------------
# Kural: bir metin ilk geçtiği yerde kalır; sonraki her kopyanın
# ornek_no'su bulunur ve o çiftin hem insan hem YZ satırı çıkarılır.
tekrar_mi = veri["yorum_metni"].duplicated(keep="first")
tekrarlar = veri[tekrar_mi]
print(f"\nBirebir tekrar eden yorum (ilk geçen hariç): {len(tekrarlar)}")

# Aynı metin hem insan hem YZ etiketli mi? (çelişkili etiket)
etiket_sayisi = veri.groupby("yorum_metni")["etiket"].nunique()
print(f"Çelişkili etiketli (hem insan hem YZ) metin: {(etiket_sayisi > 1).sum()}")

cikarilacak_no = tekrarlar["ornek_no"].unique()
cikarilan = veri[veri["ornek_no"].isin(cikarilacak_no)]
cikarilan.to_csv("sonuclar/01_cikarilan_tekrar_ciftleri.csv", index=False)
for _, satir in cikarilan.iterrows():
    print(f"  çıkarıldı: ornek_no={satir['ornek_no']}, etiket={satir['etiket']}, "
          f"metin='{satir['yorum_metni']}'")

veri = veri[~veri["ornek_no"].isin(cikarilacak_no)].reset_index(drop=True)
print(f"Tekrar sonrası kalan satır: {len(veri)} ({len(veri) // 2} çift)")

# ---------------------------------------------------------------
# 6) Kelime sayısını temiz metinden yeniden hesapla
# ---------------------------------------------------------------
# Kelime = boşlukla ayrılmış parça
veri["kelime_sayisi"] = veri["yorum_metni"].str.split().str.len()
kisa = (veri["kelime_sayisi"] < 5).sum()
print(f"\nTemizlik sonrası 5 kelimeden kısa yorum: {kisa} (yalnızca bilgi, çıkarılmadı)")

# ---------------------------------------------------------------
# 7) Ürün sızıntısı kontrolü
# ---------------------------------------------------------------
# Bir ürün birden fazla bölmede görünüyorsa sızıntı vardır.
urun_bolme_sayisi = veri.groupby("urun_kimligi")["bolme"].nunique()
sizinti = (urun_bolme_sayisi > 1).sum()
print(f"\nBirden fazla bölmede görünen ürün: {sizinti}")
assert sizinti == 0, "ÜRÜN SIZINTISI VAR!"

# Her bölmede kaç benzersiz ürün var, ve bölmeler arası kesişim
urunler = {b: set(veri.loc[veri["bolme"] == b, "urun_kimligi"]) for b in ["egitim", "dogrulama", "test"]}
for b, u in urunler.items():
    print(f"  {b:10s}: {len(u)} ürün")
print("  eğitim∩doğrulama:", len(urunler["egitim"] & urunler["dogrulama"]),
      "| eğitim∩test:", len(urunler["egitim"] & urunler["test"]),
      "| doğrulama∩test:", len(urunler["dogrulama"] & urunler["test"]))

# ---------------------------------------------------------------
# 8) Dağılım tabloları
# ---------------------------------------------------------------
SINIF_ADI = {0: "insan", 1: "YZ"}
BOLME_SIRASI = ["egitim", "dogrulama", "test"]

sinif = veri["etiket"].map(SINIF_ADI).value_counts().rename_axis("sinif").reset_index(name="adet")

uretici = (veri[veri["etiket"] == 1]
           .groupby(["uretici_aile", "bolme"]).size()
           .unstack(fill_value=0)[BOLME_SIRASI])
uretici["toplam"] = uretici.sum(axis=1)

bolme = (veri.assign(sinif=veri["etiket"].map(SINIF_ADI))
         .groupby(["bolme", "sinif"]).size()
         .unstack(fill_value=0).loc[BOLME_SIRASI])
bolme["toplam"] = bolme.sum(axis=1)
bolme["urun_sayisi"] = [len(urunler[b]) for b in BOLME_SIRASI]

kelime = (veri.assign(grup=veri["uretici_aile"])
          .groupby("grup")["kelime_sayisi"]
          .describe()[["count", "mean", "50%", "std", "min", "max"]]
          .rename(columns={"count": "adet", "mean": "ortalama", "50%": "medyan",
                           "std": "std", "min": "en_az", "max": "en_cok"})
          .round(2))

sinif.to_csv("sonuclar/01_sinif_dagilimi.csv", index=False)
uretici.to_csv("sonuclar/01_uretici_dagilimi.csv")
bolme.to_csv("sonuclar/01_bolme_dagilimi.csv")
kelime.to_csv("sonuclar/01_kelime_sayisi_ozeti.csv")

print("\n--- Sınıf dağılımı ---")
print(sinif.to_string(index=False))
print("\n--- Üretici x bölme (YZ) ---")
print(uretici.to_string())
print("\n--- Bölme x sınıf ---")
print(bolme.to_string())
print("\n--- Kelime sayısı (insan + her üretici) ---")
print(kelime.to_string())

# ---------------------------------------------------------------
# 9) Grafikler (tek görselde 4 panel)
# ---------------------------------------------------------------
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c3c2b7",
                     "axes.labelcolor": YAZI_RENGI, "xtick.color": YAZI_RENGI,
                     "ytick.color": YAZI_RENGI, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, eksen = plt.subplots(2, 2, figsize=(12, 9))


def cubuk_etiketi(ax, cubuklar):
    # Her çubuğun üstüne adetini yaz
    ax.bar_label(cubuklar, padding=2, color=YAZI_RENGI, fontsize=9)


# (a) Sınıf dağılımı
ax = eksen[0, 0]
c = ax.bar(sinif["sinif"], sinif["adet"], width=0.5,
           color=[RENK_INSAN if s == "insan" else RENK_YZ for s in sinif["sinif"]])
cubuk_etiketi(ax, c)
ax.set_title("(a) Sınıf dağılımı", loc="left")
ax.set_ylabel("Yorum sayısı")

# (b) Üretici dağılımı
ax = eksen[0, 1]
c = ax.bar(uretici.index, uretici["toplam"], width=0.5,
           color=[RENK_URETICI[u] for u in uretici.index])
cubuk_etiketi(ax, c)
ax.set_title("(b) YZ yorumlarının üreticiye göre dağılımı", loc="left")
ax.set_ylabel("Yorum sayısı")

# (c) Bölme x sınıf (yan yana çubuk)
ax = eksen[1, 0]
x = range(len(BOLME_SIRASI))
g = 0.38
c1 = ax.bar([i - g / 2 for i in x], bolme["insan"], width=g - 0.02, color=RENK_INSAN, label="insan")
c2 = ax.bar([i + g / 2 for i in x], bolme["YZ"], width=g - 0.02, color=RENK_YZ, label="YZ")
cubuk_etiketi(ax, c1)
cubuk_etiketi(ax, c2)
ax.set_xticks(list(x), BOLME_SIRASI)
ax.set_title("(c) Bölmelere göre sınıf dağılımı", loc="left")
ax.set_ylabel("Yorum sayısı")
ax.legend(frameon=False)

# (d) Kelime sayısı histogramı (insan ve YZ üst üste, yarı saydam)
ax = eksen[1, 1]
kutular = range(0, int(veri["kelime_sayisi"].max()) + 2)
ax.hist(veri.loc[veri["etiket"] == 0, "kelime_sayisi"], bins=kutular,
        color=RENK_INSAN, alpha=0.6, label="insan")
ax.hist(veri.loc[veri["etiket"] == 1, "kelime_sayisi"], bins=kutular,
        color=RENK_YZ, alpha=0.6, label="YZ")
ax.set_title("(d) Kelime sayısı dağılımı", loc="left")
ax.set_xlabel("Kelime sayısı")
ax.set_ylabel("Yorum sayısı")
ax.legend(frameon=False)

for a in eksen.flat:
    a.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    a.set_axisbelow(True)

fig.tight_layout()
fig.savefig("sonuclar/01_dagilimlar.png", dpi=150)
print("\nGrafik kaydedildi: sonuclar/01_dagilimlar.png")

# ---------------------------------------------------------------
# 10) Temiz veriyi kaydet
# ---------------------------------------------------------------
veri.to_csv("veri/temiz_veri.csv", index=False)
print(f"Temiz veri kaydedildi: veri/temiz_veri.csv ({len(veri)} satır)")
