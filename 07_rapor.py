# 07_rapor.py
# Final rapor: tüm aşamaların tablo, grafik ve kısa yorumlarını iki dosyada toplar.
#   sonuclar/rapor.html       -> ayrıntılı, tüm tablolar (grafikler gömülü, tek dosya)
#   sonuclar/final_rapor.pdf  -> özet: ne yapıldı, kod açıklaması, ana sonuçlar
# Tablolar CSV'lerden okunur; yorumlar çalıştırma çıktıları incelenerek yazılmıştır.
# Hiçbir model eğitmez, hiçbir şey hesaplamaz; yalnızca kayıtlı sonuçları biçimlendirir.

import base64
import json
import os

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

S = "sonuclar"
oku = lambda ad, **k: pd.read_csv(os.path.join(S, ad), **k)

# ===============================================================
# Kısa yorumlar (her bölüm için; sayılar çalıştırma çıktılarından)
# ===============================================================
YORUMLAR = {
    "1": "YZ eşi olan insan yorumları tutulup tekrarlar çiftiyle çıkarıldığı için sınıflar her bölmede birebir "
         "dengeli (1.107 çift) ve hiçbir ürün iki bölmede değil. GPT üreticisinden yalnızca 109 yorum var; bu, "
         "LOGO'da GPT senaryosunu zayıflatıyor. İnsan yorumları 5–6 kelimede, YZ yorumları 8–9 kelimede "
         "yoğunlaşıyor: uzunluk bir kısa yol riski (5. bölümde denetlendi).",
    "2": "M1 ve M2 doğrulamada aynı makro F1'i (0,9286) verdi; bootstrap güven aralıkları sıfırı içeriyor, yani "
         "üslup özellikleri TF-IDF'ye katkı yapmadı. Normalize metinde M1 yalnızca ~2,7 puan düşüyor: ayrım çoğunlukla "
         "kelime/karakter örüntüsünden geliyor. Tek başına üslup (M5) normalize metinde 0,60'a iniyor; üslup sinyalinin "
         "çoğu büyük harf, noktalama, virgül ve emojide. Eğitimde yalnızca 5 ünlem ve 4 soru işareti var.",
    "3": "M3 (BERTurk) klasik modelleri ~2 puan geçti (0,9504 ± 0,0120) ve en düşük yanlış alarm oranını verdi. "
         "M4, M3'ü geçmedi (0,9415 ± 0,0113); fark tohuma göre işaret değiştiriyor, yani AS5 doğrulamada "
         "desteklenmiyor. Tohum oynaklığı ~2,4 puan; 3 tohum zorunluluğu yerinde.",
    "4": "Görülmemiş üretici tespiti üreticiye çok bağlı. Cohere dışlanınca YZ duyarlılığı tüm modellerde belirgin "
         "düşüyor (M3: 0,91 → 0,70; M1: 0,87 → 0,64): cohere yorumları diğer iki üreticiden öğrenilenle yakalanmıyor. "
         "Gemini dışlanınca duyarlılık neredeyse korunuyor ama BERTurk'te yanlış alarm artıyor (M3 FPR 0,05 → 0,14). "
         "Bu koşulda M4, M3'ten biraz iyi (cohere 0,865 / 0,843; gemini 0,915 / 0,890 makro F1), fakat farklar "
         "tohum std'si mertebesinde; ana deneyde M4'ün avantajı yoktu. GPT senaryosu yalnızca 17 YZ yorumuna "
         "dayanıyor, gösterge niteliğinde.",
    "5": "Uzunluk tek başına neredeyse hiçbir şey açıklamıyor: yalnız kelime sayısı modeli (L0) makro F1 0,51, "
         "ROC-AUC 0,58. Kelime sayısına göre dengelenmiş alt kümede (234 yorum) M1–M4'ün makro F1'i en çok ~1 puan "
         "değişiyor; uzunluk özellikleri çıkarılmış M2 de düşmüyor (0,9345). Yani modeller uzunluk kısa yolunu "
         "kullanmıyor. Katsayılar: YZ tarafında 'için ideal', 'kargo da', 'hızlıydı', 'ürün elime' gibi kalıplar; insan "
         "tarafında 'güzel', 'aldım', 'ben', 'hediye', 'teşekkür'. Üslupta emoji, büyük harf ve rakam insanı; noktalama "
         "ve cümle başına kelime YZ'yi gösteriyor. Önemli bulgu: M1'in YZ yönündeki ikinci en güçlü kelimesi "
         "'begendim' (ğ'siz). Eğitimde 'gündelik' istemle üretilen gemini yorumlarının %88'i, cohere'nin %35'i hiç "
         "Türkçe karakter kullanmıyor; insanlarda bu oran %5. Bu bir veri üretim artefaktı ve Türkçe karakter "
         "kullanmayan insan yorumlarının yanlış alarm almasının bir nedeni (yanlış alarmların %27'si, doğru sınıflanan "
         "insanların %0,7'si). Kaçan YZ yorumlarının 13'ünden 9'u cohere ve %92'si küçük harfle başlıyor.",
    "6": "Test sonuçları doğrulamayla tutarlı; sıralama değişmedi. M3 testte 0,9508 ± 0,0017 makro F1 ve %4,6 "
         "yanlış alarmla en iyi model; M4 0,9458 ± 0,0080. M2−M1 farkı testte 0,003 ve %95 GA [−0,012; 0,018] sıfırı "
         "içeriyor (AS1 desteklenmiyor); yalnız normalize metinde fark +0,015 [0,006; 0,025] çıktı, ama doğrulamada "
         "bu sürümde fark −0,003'tü, yani tutarlı bir etki değil. M4−M3 testte üç tohumda 0; −0,003; −0,012 (AS5 "
         "desteklenmiyor). Test LOGO'da tablo doğrulamanın aynısı: cohere dışlanınca M3'ün YZ duyarlılığı 0,92'den "
         "0,72'ye düşüyor; gemini dışlanınca duyarlılık korunuyor ama M3'ün FPR'si 0,05'ten 0,12'ye çıkıyor. LOGO "
         "koşulunda M4 ortalamada M3'ten 1–2 puan iyi; bu yön doğrulama ve testteki 6 karşılaştırmanın 6'sında aynı, "
         "fakat farklar tohum std'si mertebesinde. LOGO modelleri yeniden eğitildi: 18 modelin 16'sı doğrulamada "
         "4. aşamadaki skoru birebir verdi, 2'si MPS belirlenimsizliği nedeniyle farklı çıktı (+0,009 ve +0,029).",
    "ozet": "<b>En iyi model M3 (ince ayarlı BERTurk)</b>: testte makro F1 0,9508 ± 0,0017, ROC-AUC 0,987, yanlış "
            "alarm oranı %4,6; klasik TF-IDF + lojistik regresyon (M1) 0,9247. <b>Üslup özellikleri</b> ne klasik "
            "modele (M2−M1) ne BERTurk'e (M4−M3) güvenilir bir katkı sağladı (AS1, AS5). <b>Görülmemiş üretici</b> "
            "(AS2) zayıf nokta: cohere dışlanınca YZ yorumlarının ~%28'i kaçıyor; gemini dışlanınca yakalanıyor ama "
            "insan yorumlarına yanlış alarm 2,5 kat artıyor. Bu koşulda hibrit M4 küçük ama tutarlı bir üstünlük "
            "gösterdi. <b>Kısa yollar</b> (AS4): uzunluk kullanılmıyor; yazım işaretleri kaldırılınca M1 ~3,6 puan "
            "kaybediyor. Gündelik istemle üretilen YZ yorumlarının çoğunun Türkçe karakter kullanmaması bir veri "
            "artefaktı ve Türkçe karakter kullanmayan insanların yanlış alarm almasına yol açıyor. GPT yalnızca 109 "
            "yorumla temsil edildiği için GPT sonuçları gösterge niteliğinde; ayrı bağımsız test seti (AS6) yol "
            "haritası gereği uygulanmadı.",
}

# ===============================================================
# BÖLÜM A: rapor.html
# ===============================================================
def gorsel(ad):
    with open(os.path.join(S, ad), "rb") as f:
        return f'<img src="data:image/png;base64,{base64.b64encode(f.read()).decode()}" alt="{ad}">'


def tablo_html(ad, **k):
    return oku(ad, **k).round(4).to_html(index=False, border=0, classes="tablo", na_rep="–")


def yorum_html(anahtar):
    metin = YORUMLAR.get(anahtar, "")
    return f'<p class="yorum">{metin}</p>' if metin else ""


def html_yaz():
    ayar3 = json.load(open(os.path.join(S, "03_secilen_ayarlar.json")))
    hata = json.load(open(os.path.join(S, "04_hata_modeli.json")))
    bolumler = [
        ("Sonuç özeti", [yorum_html("ozet")]),
        ("1. Veri", [
            yorum_html("1"),
            "<h3>Sınıf, üretici ve bölme dağılımları</h3>",
            tablo_html("01_sinif_dagilimi.csv"), tablo_html("01_uretici_dagilimi.csv"),
            tablo_html("01_bolme_dagilimi.csv"),
            "<h3>Kelime sayısı</h3>", tablo_html("01_kelime_sayisi_ozeti.csv"),
            "<h3>Çiftiyle çıkarılan birebir tekrarlar</h3>", tablo_html("01_cikarilan_tekrar_ciftleri.csv"),
            gorsel("01_dagilimlar.png")]),
        ("2. Klasik modeller (M1, M2, M5) — doğrulama", [
            yorum_html("2"),
            "<h3>Doğrulama ölçütleri (eşik 0,50)</h3>", tablo_html("02_metrikler.csv"),
            "<h3>Eğitimde seçilen ayarlar</h3>", tablo_html("02_secilen_ayarlar.csv"),
            "<h3>M2 − M1 makro F1 farkı (ürün bazlı bootstrap, 1.000 tekrar)</h3>", tablo_html("02_bootstrap.csv"),
            "<h3>Üslup özellikleri: eğitim sınıf ortalamaları</h3>",
            oku("02_uslup_ozet_egitim.csv").round(4).to_html(index=False, border=0, classes="tablo"),
            gorsel("02_makro_f1.png"), gorsel("02_karisiklik_matrisleri.png")]),
        ("3. BERTurk (M3) ve hibrit (M4) — doğrulama", [
            yorum_html("3"),
            f"<p>İç doğrulamada seçilen ayarlar: <code>{json.dumps(ayar3)}</code></p>",
            "<h3>Ortalama ± std (3 tohum)</h3>", tablo_html("03_ozet.csv"),
            "<h3>Tohum bazında ölçütler</h3>", tablo_html("03_metrikler_tohum.csv"),
            "<h3>Ayar araması (iç doğrulama, tohum 42)</h3>", tablo_html("03_ayar_aramasi.csv"),
            gorsel("03_karsilastirma.png"), gorsel("03_ogrenme_egrileri.png")]),
        ("4. Üretici dışı genelleme (LOGO) — doğrulama", [
            yorum_html("4"), gorsel("04_logo.png"),
            "<h3>Özet (logo = 2 üreticiyle eğitim; tum_ureticiler = 3 üreticiyle eğitim, aynı ölçüm kümesi)</h3>",
            tablo_html("04_logo_ozet.csv"),
            "<h3>Seçilen ayarlar (yalnızca LOGO eğitim kümesinde)</h3>", tablo_html("04_logo_ayarlar.csv")]),
        ("5. Kısa yol denetimi, katsayılar ve hata incelemesi — doğrulama", [
            yorum_html("5"),
            "<h3>Uzunluk kontrol modelleri</h3>", tablo_html("05_uzunluk_kontrolu.csv"),
            "<h3>Kelime sayısına göre dengelenmiş alt küme</h3>", tablo_html("05_uzunluk_dengeli.csv"),
            gorsel("05_katsayilar.png"),
            "<h3>Üslup katsayıları</h3>", tablo_html("05_uslup_katsayilari.csv"),
            "<h3>M1: en güçlü 20+20 özellik</h3>", tablo_html("05_katsayilar_M1.csv"),
            "<h3>Hata göstergeleri (M3'ün en az bir tohumu yanıldı)</h3>",
            oku("05_hata_gostergeleri.csv").round(3).to_html(border=0, classes="tablo"),
            "<h3>Hata örnekleri (15 yanlış alarm + 13 kaçan YZ)</h3>", tablo_html("05_hata_ornekleri.csv"),
            f"<h3>4. aşama: en güvenli hatalar — {hata['aciklama']}</h3>",
            tablo_html("04_yanlis_alarmlar.csv"), tablo_html("04_kacan_yz.csv")]),
        ("6. Final test (test bölmesi, tek seferlik)", [
            yorum_html("6"), gorsel("06_dogrulama_test.png"),
            "<h3>Doğrulama ve test yan yana</h3>", tablo_html("06_test_ozet.csv"),
            "<h3>Tüm test ölçütleri</h3>", tablo_html("06_test_metrikler.csv"),
            "<h3>Test: M2 − M1 bootstrap</h3>", tablo_html("06_test_bootstrap.csv"),
            "<h3>Test: M4 − M3 (tohum bazında)</h3>", tablo_html("06_test_M4_eksi_M3.csv"),
            "<h3>Test LOGO</h3>", gorsel("06_test_logo.png"), tablo_html("06_test_logo_ozet.csv"),
            "<h3>Tekrar kontrolü (kayıtlı modeller doğrulamada aynı olasılığı veriyor mu?)</h3>",
            tablo_html("06_tekrar_kontrolu.csv")]),
    ]
    govde = "\n".join(f"<section><h2>{b}</h2>\n" + "\n".join(p) + "</section>" for b, p in bolumler)
    html = f"""<!doctype html>
<html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>YZ Yorum Tespiti Raporu</title>
<style>
:root {{ --zemin:#fcfcfb; --yazi:#0b0b0b; --ikincil:#52514e; --cizgi:#e6e5e0; --vurgu:#2a78d6; }}
@media (prefers-color-scheme: dark) {{
  :root {{ --zemin:#1a1a19; --yazi:#ffffff; --ikincil:#c3c2b7; --cizgi:#3a3a38; --vurgu:#3987e5; }}
  img {{ background:#ffffff; }}
}}
body {{ background:var(--zemin); color:var(--yazi); font-family:-apple-system,"Segoe UI",sans-serif;
        max-width:1100px; margin:0 auto; padding:24px 16px; line-height:1.5; }}
h1 {{ font-size:1.6rem; margin-bottom:4px; }}
h2 {{ border-bottom:2px solid var(--vurgu); padding-bottom:4px; margin-top:40px; }}
h3 {{ color:var(--ikincil); font-size:1rem; margin-top:24px; }}
.not {{ color:var(--ikincil); }}
.yorum {{ border-left:3px solid var(--vurgu); padding:6px 12px; }}
.tablo {{ border-collapse:collapse; font-size:0.82rem; margin:8px 0; display:block; overflow-x:auto; }}
.tablo th, .tablo td {{ border-bottom:1px solid var(--cizgi); padding:4px 8px; text-align:right; }}
.tablo th {{ color:var(--ikincil); }}
.tablo td:last-child {{ text-align:left; }}
img {{ max-width:100%; height:auto; margin:12px 0; border-radius:4px; }}
code {{ font-size:0.85rem; }}
</style></head><body>
<h1>Türkçe E-Ticaret Yorumlarında Yapay Zekâ Tespiti</h1>
<p class="not">Final rapor. Bölüm 1–5 doğrulama bölmesindedir; test bölmesi yalnızca Bölüm 6'da, tüm ayar ve
analiz kararları kilitlendikten sonra bir kez kullanılmıştır. Tablolar ve grafikler sonuclar/ klasöründeki
CSV ve PNG dosyalarından otomatik üretilmiştir; kısa yorumlar çalıştırma çıktıları incelenerek yazılmıştır.</p>
{govde}
</body></html>"""
    with open(os.path.join(S, "rapor.html"), "w", encoding="utf-8") as f:
        f.write(html)
    print("Kaydedildi: sonuclar/rapor.html")


# ===============================================================
# BÖLÜM B: final_rapor.pdf (özet + kod açıklaması)
# ===============================================================
F = "/System/Library/Fonts/Supplemental/"          # macOS'ta Türkçe karakterli yazı tipleri
pdfmetrics.registerFont(TTFont("Arial", F + "Arial.ttf"))
pdfmetrics.registerFont(TTFont("Arial-B", F + "Arial Bold.ttf"))
pdfmetrics.registerFont(TTFont("Arial-I", F + "Arial Italic.ttf"))
pdfmetrics.registerFont(TTFont("Kod", F + "Courier New.ttf"))
registerFontFamily("Arial", normal="Arial", bold="Arial-B", italic="Arial-I", boldItalic="Arial-B")
MAVI, GRI, CIZGI = colors.HexColor("#2a78d6"), colors.HexColor("#52514e"), colors.HexColor("#e6e5e0")
ST = {
    "baslik": ParagraphStyle("b", fontName="Arial-B", fontSize=17, leading=21, spaceAfter=4),
    "alt": ParagraphStyle("a", fontName="Arial", fontSize=9.5, leading=13, textColor=GRI, spaceAfter=8),
    "h1": ParagraphStyle("h1", fontName="Arial-B", fontSize=13, leading=16, spaceBefore=10, spaceAfter=5, textColor=MAVI),
    "h2": ParagraphStyle("h2", fontName="Arial-B", fontSize=10.5, leading=13, spaceBefore=6, spaceAfter=3),
    "p": ParagraphStyle("p", fontName="Arial", fontSize=9.5, leading=13.2, spaceAfter=4),
    "m": ParagraphStyle("m", fontName="Arial", fontSize=9.5, leading=13, leftIndent=12, bulletIndent=2, spaceAfter=2),
    "kod": ParagraphStyle("k", fontName="Kod", fontSize=7.8, leading=9.6, backColor=colors.HexColor("#f4f3ef"),
                          borderPadding=5, leftIndent=4, rightIndent=4, spaceBefore=3, spaceAfter=7),
    "t": ParagraphStyle("t", fontName="Arial", fontSize=8.3, leading=10),
}
P = lambda t, s="p": Paragraph(t, ST[s])
M = lambda t: Paragraph(t, ST["m"], bulletText="•")
KOD = lambda t: Preformatted(t.strip("\n"), ST["kod"])
v = lambda x, n=4: f"{round(x, n) + 0:.{n}f}".replace(".", ",")   # +0: "-0,0000" yazılmasın


def TABLO(satirlar, gen):
    t = Table([[Paragraph(str(h), ST["t"]) for h in r] for r in satirlar], colWidths=gen, hAlign="LEFT", repeatRows=1)
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.8, GRI), ("LINEBELOW", (0, 1), (-1, -1), 0.4, CIZGI),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))
    return t


def RESIM(ad, gen):
    w, h = ImageReader(os.path.join(S, ad)).getSize()
    return Image(os.path.join(S, ad), width=gen * cm, height=gen * cm * h / w)


def pdf_yaz():
    bolme = oku("01_bolme_dagilimi.csv").set_index("bolme")
    uretici = oku("01_uretici_dagilimi.csv").set_index("uretici_aile")
    m2 = oku("02_metrikler.csv")
    bs2 = oku("02_bootstrap.csv").set_index("surum")
    oz3 = oku("03_ozet.csv").set_index("model")
    ayar3 = json.load(open(os.path.join(S, "03_secilen_ayarlar.json")))
    l4 = oku("04_logo_ozet.csv")
    uz = oku("05_uzunluk_kontrolu.csv").set_index("model")
    den = oku("05_uzunluk_dengeli.csv").set_index("model")
    t6 = oku("06_test_ozet.csv")
    bs6 = oku("06_test_bootstrap.csv").set_index("surum")
    f43 = oku("06_test_M4_eksi_M3.csv")
    l6 = oku("06_test_logo_ozet.csv")
    m2d = lambda s, k, c: m2[(m2.surum == s) & (m2.model == k)].iloc[0][c]

    def logo_tablosu(oz):
        satir = [["Dışlanan", "Model", "YZ duyarlılık (LOGO)", "YZ duyarlılık (3 üretici)", "FPR (LOGO)", "Makro F1 (LOGO)"]]
        for u in ["cohere", "gemini", "gpt"]:
            for k in ["M1", "M2", "M3", "M4"]:
                lo = oz[(oz.dislanan == u) & (oz.model == k) & (oz.kosul == "logo")].iloc[0]
                tu = oz[(oz.dislanan == u) & (oz.model == k) & (oz.kosul == "tum_ureticiler")].iloc[0]
                sd = "" if pd.isna(lo["yz_duyarlilik_std"]) else f" ± {v(lo['yz_duyarlilik_std'], 3)}"
                satir.append([u, k, v(lo["yz_duyarlilik_ort"], 3) + sd, v(tu["yz_duyarlilik_ort"], 3),
                              v(lo["fpr_ort"], 3), v(lo["makro_f1_ort"], 3)])
        return TABLO(satir, [2 * cm, 1.4 * cm, 3.6 * cm, 3.6 * cm, 2.3 * cm, 2.6 * cm])

    h = [P("Türkçe E-Ticaret Yorumlarında YZ Tespiti — Final Rapor", "baslik"),
         P("Bölüm 1–5 doğrulama bölmesinde; test bölmesi yalnızca Bölüm 6'da, bütün kararlar kilitlendikten sonra "
           "bir kez kullanıldı. Sayılar sonuclar/ klasöründeki CSV'lerden otomatik alınmıştır.", "alt"),
         P("Sonuç özeti", "h1"), P(YORUMLAR["ozet"]),

         P("0. Kurulum, kurallar ve dosyalar", "h1"),
         M("MacBook M1 (arm64): proje klasöründe <b>.venv</b>; paketler yalnızca orada, <b>requirements.txt</b> "
           "üretildi. PyTorch cihazı <b>mps</b>, CUDA yok. Kurallar <b>CLAUDE.md</b>'de."),
         TABLO([["Dosya", "Ne yapar"],
                ["ortak.py", "Türkçe küçük harf, normalize, 12 üslup özelliği, ölçütler, M1/M2/M5 kurucuları"],
                ["bert_ortak.py", "BERTurk modeli (M3/M4), eğitim döngüsü, iç doğrulama, ayar araması"],
                ["01_veri.py", "Temizlik, insan–YZ eşleştirme, tekrar ve sızıntı kontrolü, dağılımlar"],
                ["02_klasik.py", "M1, M2, M5; özgün ve normalize metin; M2−M1 bootstrap"],
                ["03_berturk.py", "M3, M4; iç doğrulamada ayar seçimi; 3 tohum; ağırlık kaydı"],
                ["04_logo_hata.py", "Üretici dışı test (LOGO), en güvenli hatalar"],
                ["05_kisayol_katsayi.py", "Uzunluk kısa yol denetimi, katsayılar, 28 örneklik hata incelemesi"],
                ["06_final_test.py", "Tek seferlik test: tüm modeller, bootstrap, LOGO"],
                ["07_rapor.py", "Bu rapor ve rapor.html (yalnızca biçimlendirme)"]], [3.8 * cm, 12.7 * cm]),

         P("1. Veri — 01_veri.py", "h1"),
         M("“Devamını Oku” kalıntısı ve yarım son kelime silindi (109 insan yorumu). Yalnızca YZ eşi olan insan "
           "yorumları tutuldu; birebir tekrar eden metnin çifti birlikte çıkarıldı (2 çift)."),
         M(f"Sonuç: {int(bolme['toplam'].sum()) // 2} çift; eğitim/doğrulama/test = "
           f"{int(bolme.loc['egitim','toplam'])}/{int(bolme.loc['dogrulama','toplam'])}/{int(bolme.loc['test','toplam'])} "
           f"yorum, {int(bolme.loc['egitim','urun_sayisi'])}/{int(bolme.loc['dogrulama','urun_sayisi'])}/"
           f"{int(bolme.loc['test','urun_sayisi'])} ürün; ürün çakışması 0. Üretici: cohere "
           f"{int(uretici.loc['cohere','toplam'])}, gemini {int(uretici.loc['gemini','toplam'])}, "
           f"gpt {int(uretici.loc['gpt','toplam'])}."),
         KOD('''
metin = KALINTI.sub("", metin)                  # "Devamını Oku" sil
return " ".join(metin.split()[:-1])             # yarım son kelimeyi at
assert (veri.groupby("urun_kimligi")["bolme"].nunique() > 1).sum() == 0   # sızıntı varsa dur
'''),

         P("2. Klasik modeller — 02_klasik.py", "h1"),
         M("<b>M1</b>: sözcük (1–2 gram) + karakter (char_wb 3–5) TF-IDF + lojistik regresyon. <b>M2</b>: M1 + 12 "
           "üslup özelliği (StandardScaler, ağırlık seçilir). <b>M5</b>: yalnız üslup."),
         M("Her şey tek <b>Pipeline</b> içinde: TF-IDF ve ölçekleme her CV katında yalnız eğitim kısmında öğrenilir. "
           "C ve üslup ağırlığı eğitimde 5 katlı <b>StratifiedGroupKFold</b> (grup = ürün) ile seçildi."),
         M("<b>Normalize metin</b> (küçük harf, ç→c vb., noktalama/emoji yok) yazım işaretlerine bağımlılığı ölçer."),
         KOD('''
def turkce_kucuk(metin):          # Python'un lower()'ı Türkçede I->i yapar; doğrusu I->ı, İ->i
    return metin.replace("I", "ı").replace("İ", "i").lower()
boru = Pipeline([("ozellik", ColumnTransformer(bloklar)), ("lr", lojistik())])
GridSearchCV(boru, izgara, scoring="f1_macro", cv=StratifiedGroupKFold(5)).fit(X, y, groups=urun)
'''),
         P(f"Doğrulama makro F1: M1 {v(m2d('ozgun','M1','makro_f1'))}, M2 {v(m2d('ozgun','M2','makro_f1'))}, "
           f"M5 {v(m2d('ozgun','M5','makro_f1'))}; normalize M1 {v(m2d('normalize','M1','makro_f1'))}. "
           f"M2−M1 bootstrap %95 GA [{v(bs2.loc['ozgun','guven_alt_2.5'])}; {v(bs2.loc['ozgun','guven_ust_97.5'])}]."),

         P("3. BERTurk — 03_berturk.py, bert_ortak.py", "h1"),
         M("dbmdz/bert-base-turkish-cased, en çok 128 alt sözcük, AdamW, %10 ısınma, en çok 4 dönem. M3: [CLS] → "
           "dropout → doğrusal. M4: [CLS] + 12 ölçeklenmiş üslup özelliği birleştirilir; iki model aynı sınıftan, tek "
           "fark üslup."),
         M("Sızıntısız ayar: eğitim ürünlerinin %15'i “iç doğrulama”; öğrenme oranı × batch, erken durdurma ve dönem "
           f"seçimi orada. Seçilen: M3 lr={ayar3['M3']['ogrenme_orani']:.0e}/batch {ayar3['M3']['batch']}, "
           f"M4 lr={ayar3['M4']['ogrenme_orani']:.0e}/batch {ayar3['M4']['batch']}. 3 tohum (42, 123, 2026)."),
         KOD('''
cls = self.bert(input_ids, attention_mask).last_hidden_state[:, 0]   # [CLS] vektörü (768)
if self.uslup_kullan:                                               # yalnız M4
    cls = torch.cat([cls, uslup], dim=1)                            # 768 + 12
return self.cikis(self.dropout(cls))                                # 2 sınıf
'''),
         P(f"Doğrulama makro F1: M3 {v(oz3.loc['M3','makro_f1_ort'])} ± {v(oz3.loc['M3','makro_f1_std'])}, "
           f"M4 {v(oz3.loc['M4','makro_f1_ort'])} ± {v(oz3.loc['M4','makro_f1_std'])}; FPR M3 "
           f"{v(oz3.loc['M3','fpr_ort'])}, M4 {v(oz3.loc['M4','fpr_ort'])}."),

         P("4. Üretici dışı genelleme (LOGO) — 04_logo_hata.py", "h1"),
         M("Bir üretici dışlanır; eğitim diğer ikisinin çiftleri. Ölçüm: tüm insan yorumları + dışlanan üreticinin YZ "
           "yorumları. Dışlanan üretici ayar, iç doğrulama, dönem ve ölçekleyici seçiminde hiç yok; her senaryoda tam "
           "ayar araması + 3 tohum. Karşılaştırma: 3 üreticiyle eğitilmiş modelin aynı ölçüm kümesi."),
         KOD('''
egt = egitim[egitim["cift_uretici"] != dislanan]          # dışlananın çiftleri eğitime girmez
ic_egt, ic_dog = bo.ic_bolme(egt)                         # iç doğrulama da LOGO kümesinden
'''),
         P("Doğrulama sonuçları:", "h2"), logo_tablosu(l4), Spacer(1, 3), P(YORUMLAR["4"]),

         P("5. Kısa yol, katsayılar, hata incelemesi — 05_kisayol_katsayi.py", "h1"),
         M(f"L0 (yalnız kelime sayısı): makro F1 {v(uz.loc['L0 (yalnız kelime sayısı)','makro_f1'])}. Uzunluk "
           f"özellikleri çıkarılmış M2: {v(uz.loc['M2 uzunluksuz','makro_f1'])}. Kelime sayısına göre dengeli alt "
           f"kümede M1 {v(den.loc['M1','makro_f1_dengeli'])}, M3 {v(den.loc['M3 (3 tohum ort.)','makro_f1_dengeli'])}."),
         P(YORUMLAR["5"]), RESIM("05_katsayilar.png", 15),

         P("6. Final test — 06_final_test.py", "h1"),
         M("Klasik modeller seçilen ayarlarla yeniden eğitildi (deterministik); M3/M4 kayıtlı ağırlıklarla ölçüldü "
           "(doğrulama olasılıkları 3. aşamayla birebir: en büyük fark ~3e-8). LOGO modelleri 4. aşamanın ayarlarıyla "
           "yeniden eğitildi. Eşik 0,50; teste bakılarak hiçbir şey seçilmedi."),
         TABLO([["Model", "Doğrulama makro F1", "Test makro F1", "Doğrulama FPR", "Test FPR", "Test ROC-AUC"]] +
               [[f"{r.model}" + (" (normalize)" if r.surum == "normalize" else ""), v(r.dogrulama_makro_f1),
                 v(r.test_makro_f1) + ("" if pd.isna(r.test_makro_f1_std) else f" ± {v(r.test_makro_f1_std)}"),
                 v(r.dogrulama_fpr), v(r.test_fpr), v(r.test_roc_auc)] for r in t6.itertuples()],
               [3.2 * cm, 3 * cm, 3.4 * cm, 2.6 * cm, 2.2 * cm, 2.4 * cm]),
         Spacer(1, 3),
         P(f"Test M2−M1: {v(bs6.loc['ozgun','fark_M2_eksi_M1'])} %95 GA [{v(bs6.loc['ozgun','guven_alt_2.5'])}; "
           f"{v(bs6.loc['ozgun','guven_ust_97.5'])}]. Test M4−M3 (tohum bazında): "
           + ", ".join(f"{int(r.tohum)}: {v(r.M4_eksi_M3_makro_f1)}" for r in f43.itertuples()) + "."),
         RESIM("06_dogrulama_test.png", 15),
         P("Test LOGO:", "h2"), logo_tablosu(l6), Spacer(1, 3), P(YORUMLAR["6"]),
         RESIM("06_test_logo.png", 16)]

    def sayfa(c, d):
        c.saveState()
        c.setFont("Arial", 8)
        c.setFillColor(GRI)
        c.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, str(d.page))
        c.drawString(1.8 * cm, 1.1 * cm, "Final rapor · Grup 5")
        c.restoreState()

    doc = SimpleDocTemplate(os.path.join(S, "final_rapor.pdf"), pagesize=A4, leftMargin=1.8 * cm,
                            rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.8 * cm, title="Final Rapor")
    doc.build(h, onFirstPage=sayfa, onLaterPages=sayfa)
    print("Kaydedildi: sonuclar/final_rapor.pdf")


if __name__ == "__main__":
    html_yaz()
    pdf_yaz()
