# ortak.py
# Aşamalar arasında paylaşılan yardımcılar:
# Türkçe küçük harf, normalize metin, 12 üslup özelliği, ölçütler
# ve klasik model kurucuları (M1, M2, M5).

import pandas as pd
import regex  # Unicode harf/emoji/grafem desteği için
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TOHUM = 42

# ---------------------------------------------------------------
# Türkçe küçük harf ve normalize metin
# ---------------------------------------------------------------
def turkce_kucuk(metin):
    # Python'un lower() fonksiyonu I->i yapar; Türkçede I->ı, İ->i olmalı
    return metin.replace("I", "ı").replace("İ", "i").lower()


TR_HARF = str.maketrans("çğıöşü", "cgiosu")


def normalize_et(metin):
    metin = turkce_kucuk(metin).translate(TR_HARF)       # küçük harf + ç->c vb.
    metin = regex.sub(r"[^\p{L}\p{N}\s]", " ", metin)    # noktalama ve emoji sil
    return " ".join(metin.split())                       # fazla boşlukları sil


# ---------------------------------------------------------------
# 12 üslup özelliği
# ---------------------------------------------------------------
USLUP_SUTUNLARI = [
    "kelime_sayisi", "ort_kelime_uzunlugu", "cumle_basina_kelime",   # uzunluk
    "tekil_kelime_orani",                                            # çeşitlilik
    "buyuk_harf_orani", "noktalama_orani", "unlem_orani", "soru_orani",  # yazım biçimi
    "virgul_orani", "rakam_orani", "emoji_orani", "uzatilmis_kelime_orani",  # diğer
]


def bol(pay, payda):
    # Sıfıra bölmeyi önle
    return pay / payda if payda > 0 else 0.0


def uslup_ozellikleri(metin):
    kelimeler = regex.findall(r"\p{L}+", metin)              # kelime = harf dizisi
    harfler = regex.findall(r"\p{L}", metin)
    cumleler = [c for c in regex.split(r"[.!?]+", metin) if c.strip()]
    graf = regex.findall(r"\X", metin)                       # grafem kümeleri
    n_kar = len(metin)
    n_kel = len(kelimeler)
    return {
        "kelime_sayisi": n_kel,
        "ort_kelime_uzunlugu": bol(sum(len(k) for k in kelimeler), n_kel),
        "cumle_basina_kelime": bol(n_kel, max(1, len(cumleler))),
        "tekil_kelime_orani": bol(len({turkce_kucuk(k) for k in kelimeler}), n_kel),
        "buyuk_harf_orani": bol(sum(h.isupper() for h in harfler), len(harfler)),
        "noktalama_orani": bol(len(regex.findall(r"\p{P}", metin)), n_kar),
        "unlem_orani": bol(metin.count("!"), n_kar),
        "soru_orani": bol(metin.count("?"), n_kar),
        "virgul_orani": bol(metin.count(","), n_kar),
        "rakam_orani": bol(len(regex.findall(r"\p{N}", metin)), n_kar),
        "emoji_orani": bol(sum(bool(regex.search(r"\p{Extended_Pictographic}", g)) for g in graf), len(graf)),
        "uzatilmis_kelime_orani": bol(sum(bool(regex.search(r"(\p{L})\1\1", turkce_kucuk(k))) for k in kelimeler), n_kel),
    }


# ---------------------------------------------------------------
# Ölçütler (eşik 0,50)
# ---------------------------------------------------------------
def olcutler(y, olasilik, esik=0.5):
    tahmin = (olasilik >= esik).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, tahmin, labels=[0, 1]).ravel()
    return {
        "makro_f1": f1_score(y, tahmin, average="macro"),
        "yz_kesinlik": precision_score(y, tahmin, zero_division=0),
        "yz_duyarlilik": recall_score(y, tahmin),
        "yz_f1": f1_score(y, tahmin),
        "dogruluk": accuracy_score(y, tahmin),
        "roc_auc": roc_auc_score(y, olasilik),
        "fpr": fp / (fp + tn),          # YZ denilen insan yorumu / tüm insan yorumları
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }


# ---------------------------------------------------------------
# Klasik modeller (her biri tek Pipeline: dönüştürücüler her katta yeniden öğrenilir)
# ---------------------------------------------------------------
def tablo_hazirla(df, surum):
    # surum: "ozgun" veya "normalize"; üslup özellikleri bu metinden çıkarılır
    metin = df["yorum_metni"] if surum == "ozgun" else df["yorum_metni"].apply(normalize_et)
    X = pd.DataFrame([uslup_ozellikleri(m) for m in metin])
    X.insert(0, "metin", metin.values)
    return X


# ---------------------------------------------------------------
# 4) Modeller (her biri tek Pipeline: dönüştürücüler her katta yeniden öğrenilir)
# ---------------------------------------------------------------
def kelime_tfidf():
    return TfidfVectorizer(preprocessor=turkce_kucuk, ngram_range=(1, 2),
                           max_features=20000, min_df=2, sublinear_tf=True)


def karakter_tfidf():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=False,
                           max_features=30000, min_df=2, sublinear_tf=True)


def lojistik():
    return LogisticRegression(class_weight="balanced", max_iter=5000, random_state=TOHUM)


def model_kur(kod):
    if kod == "M1":     # sözcük + karakter TF-IDF
        bloklar = [("kelime", kelime_tfidf(), "metin"),
                   ("karakter", karakter_tfidf(), "metin")]
        izgara = {"lr__C": [0.1, 1, 10]}
    elif kod == "M2":   # M1 + ölçeklenmiş üslup bloğu (ağırlığı seçilir)
        bloklar = [("kelime", kelime_tfidf(), "metin"),
                   ("karakter", karakter_tfidf(), "metin"),
                   ("uslup", StandardScaler(), USLUP_SUTUNLARI)]
        izgara = {"lr__C": [0.1, 1, 10],
                  "ozellik__transformer_weights": [
                      {"kelime": 1, "karakter": 1, "uslup": 0.1},
                      {"kelime": 1, "karakter": 1, "uslup": 1}]}
    else:               # M5: yalnız üslup özellikleri
        bloklar = [("uslup", StandardScaler(), USLUP_SUTUNLARI)]
        izgara = {"lr__C": [0.1, 1, 10]}
    boru = Pipeline([("ozellik", ColumnTransformer(bloklar)), ("lr", lojistik())])
    return boru, izgara
