# Türkçe E-Ticaret Yorumlarında Yapay Zekâ Tespiti

Görev: Türkçe ürün yorumunu insan (0) veya yapay zekâ üretimi (1) olarak sınıflandırmak.

## Kaynak belgeler
- `Proje_Yol_Haritasi.docx` — güncel plan. **Vize raporu ile çelişirse yol haritası geçerlidir.**
- `Grup_5_Metin_Madenciligi_VİZE_.docx` — vize raporu (3. bölüm: Materyal ve Yöntem).
- `insan_yorumlari_1500.csv` — insan yorumları (etiket 0).
- `yz_yorumlari_1500.csv` — YZ yorumları (etiket 1); `ornek_no` ile insan satırına eşlenir.

## Kesin kurallar
- Bölmeler CSV'deki `bolme` sütununda kilitlidir; değiştirilmez. Aynı ürün iki bölmede olamaz.
- Kullanıcı açıkça **"final test"** diyene kadar test bölmesinde hiçbir sonuç hesaplanmaz.
  O zamana kadar tüm ölçümler doğrulama (`dogrulama`) bölmesinde yapılır.
- TF-IDF, ölçekleme ve ayar (hiperparametre) seçimi yalnızca eğitim verisinde öğrenilir.
- Orijinal CSV'ler değiştirilmez; türetilmiş veri yeni dosyaya yazılır.
- Sonuç uydurulmaz; çalıştırılmamış hiçbir sayı yazılmaz.
- Kod sade ve Türkçe yorumlu olur; sunumda satır satır anlatılabilmelidir.
- Her aşamada: kodu yaz, çalıştır, çıktıyı göster, 3-5 cümleyle yorumla ve dur.
  Kullanıcı **"devam"** demeden sonraki aşamaya geçilmez.
- Tablo ve grafikler `sonuclar/` klasörüne kaydedilir.

## Ortam
- Donanım: MacBook M1 (Apple Silicon, arm64). **CUDA kullanılmaz.**
  PyTorch için cihaz: `mps` varsa `mps`, yoksa `cpu`.
- Sanal ortam: proje klasöründe `.venv`. Paketler yalnızca oraya kurulur.
  - Kurulum: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`
  - Çalıştırma: `.venv/bin/python 01_veri.py`
- Yeni paket eklenince `requirements.txt` güncellenir (`.venv/bin/pip freeze > requirements.txt`).

## Aşamalar (durum: 22.12.2026 itibarıyla tamamlandı)
1. `01_veri.py` — temizlik, eşleştirme, tekrar ve sızıntı kontrolü, dağılımlar.
2. `02_klasik.py` — M1, M2, M5 (özgün + normalize metin), M2−M1 bootstrap.
3. `03_berturk.py` — M3, M4 (3 tohum); ağırlıklar `modeller/`.
4. `04_logo_hata.py` — Leave-One-Generator-Out, en güvenli hatalar.
5. `05_kisayol_katsayi.py` — uzunluk kısa yol denetimi, katsayılar, hata incelemesi.
6. `06_final_test.py` — **final test yapıldı** (kullanıcı onayıyla, tek sefer). Test sonuçlarına bakılarak
   hiçbir ayar/model/analiz kararı değiştirilmez.
7. `07_rapor.py` — `sonuclar/rapor.html` ve `sonuclar/final_rapor.pdf` (yalnızca biçimlendirme).

Paylaşılan kod: `ortak.py` (metin, üslup özellikleri, ölçütler, klasik modeller), `bert_ortak.py` (BERTurk).
