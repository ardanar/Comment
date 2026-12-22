# Türkçe E-Ticaret Yorumlarında Yapay Zekâ Tespiti

Türkçe ürün yorumlarını insan (0) veya yapay zekâ üretimi (1) olarak sınıflandıran bir metin madenciliği projesi.
Klasik TF-IDF modelleri, 12 üslup özelliği, ince ayarlı BERTurk ve hibrit BERTurk + üslup modeli karşılaştırılır;
görülmemiş üreticiye genelleme Leave-One-Generator-Out (LOGO) ile ölçülür.

## Veri

- `insan_yorumlari_1500.csv`: Trendyol yorumları, 12–31 Aralık 2022 penceresi.
- `yz_yorumlari_1500.csv`: cohere, gemini ve gpt ile üretilmiş yorumlar. Her biri `ornek_no` ile bir insan
  yorumunun ürününü, puanını, yaklaşık uzunluğunu ve bölmesini miras alır.
- Bölmeler (`bolme` sütunu) ürün bazında kilitlidir: aynı ürün iki bölmede yer almaz.

İnsan yorumlarının kaynağı [Doukan/trendyol-turkish-product-reviews](https://huggingface.co/datasets/Doukan/trendyol-turkish-product-reviews)
veri setidir (lisans: **CC BY-NC 4.0**). Veri yalnızca ticari olmayan akademik amaçla paylaşılmıştır.

## Kurulum

Apple Silicon (M1) üzerinde geliştirildi; PyTorch `mps` cihazını kullanır, CUDA gerekmez.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Çalıştırma sırası

| Betik | Ne yapar |
|---|---|
| `01_veri.py` | Temizlik, insan–YZ eşleştirme, tekrar ve sızıntı kontrolü, dağılımlar |
| `02_klasik.py` | M1 (TF-IDF), M2 (TF-IDF + üslup), M5 (yalnız üslup); özgün ve normalize metin; bootstrap |
| `03_berturk.py` | M3 (BERTurk), M4 (BERTurk + üslup); iç doğrulamada ayar seçimi; 3 tohum |
| `04_logo_hata.py` | Leave-One-Generator-Out, en güvenli hatalar |
| `05_kisayol_katsayi.py` | Uzunluk kısa yol denetimi, katsayılar, hata incelemesi |
| `06_final_test.py` | Test bölmesinde tek seferlik değerlendirme |
| `07_rapor.py` | `sonuclar/rapor.html` ve `sonuclar/final_rapor.pdf` |

Paylaşılan kod: `ortak.py` (metin, üslup özellikleri, ölçütler, klasik modeller) ve `bert_ortak.py` (BERTurk).

```bash
.venv/bin/python 01_veri.py   # ... sırayla 07'ye kadar
```

`03_berturk.py` model ağırlıklarını `modeller/` klasörüne yazar. Bu klasör boyutu nedeniyle (~2,5 GB) depoya
eklenmemiştir; `06_final_test.py` çalışmadan önce `03_berturk.py` yeniden çalıştırılmalıdır.

## Ana sonuçlar (test bölmesi)

| Model | Makro F1 | Yanlış pozitif oranı |
|---|---|---|
| M1 TF-IDF + lojistik regresyon | 0,9247 | 0,084 |
| M2 M1 + üslup özellikleri | 0,9277 | 0,072 |
| M3 ince ayarlı BERTurk | **0,9508 ± 0,0017** | **0,046** |
| M4 BERTurk + üslup | 0,9458 ± 0,0080 | 0,058 |

M3 ve M4: 3 tohum ortalaması ± standart sapma. Ayrıntılar, LOGO sonuçları ve sınırlılıklar için
`sonuclar/final_rapor.pdf` ve `sonuclar/rapor.html` dosyalarına bakın.

## Belgeler

- `Proje_Yol_Haritasi.docx`: güncel yöntem planı
- `Grup_5_Metin_Madenciligi_VİZE_.docx`: vize raporu
- `sonuclar/sunum_ve_kod_notlari.pdf`: sunum akışı, kod açıklamaları, olası sorular

Grup 5: Erdem Bayır, İbrahim Emre Baydur, Arda Nar
