# 04_logo_hata.py
# 4. aşama:
#   (1) Leave-One-Generator-Out (LOGO): iki üreticiyle eğit, üçüncüsünde ölç (M1-M4).
#       Dışlanan üretici ayar seçiminde, iç doğrulamada ve dönem seçiminde de kullanılmaz.
#   (2) Hata analizi: en güvenli 15 yanlış alarm ve 15 kaçan YZ yorumu.
#   (Rapor: tüm aşamaların tablo/grafik/yorumları 07_rapor.py ile üretilir.)
# Ölçümler doğrulama bölmesindedir; test bölmesi HİÇ kullanılmaz.
#
# Kullanım:
#   .venv/bin/python 04_logo_hata.py                  -> LOGO + hata analizi
#   .venv/bin/python 04_logo_hata.py --yalniz-grafik  -> yalnızca LOGO grafiğini CSV'den yeniden çiz

import json
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

URETICILER = ["cohere", "gemini", "gpt"]
MODELLER = ["M1", "M2", "M3", "M4"]
OZET_SUTUNLARI = ["makro_f1", "yz_duyarlilik", "fpr", "roc_auc", "yz_kesinlik"]
YAZI = "#52514e"
MODEL_RENGI = {"M1": "#2a78d6", "M2": "#eb6834", "M3": "#1baf7a", "M4": "#eda100"}


# ===============================================================
# BÖLÜM A: LOGO deneyi
# ===============================================================
def logo_calistir():
    from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

    import bert_ortak as bo
    from ortak import model_kur, olcutler, tablo_hazirla

    # -----------------------------------------------------------
    # 1) Veri: test bölmesini en başta dışarıda bırak
    # -----------------------------------------------------------
    veri = pd.read_csv("veri/temiz_veri.csv")
    veri = veri[veri["bolme"] != "test"].reset_index(drop=True)

    # Her çiftin üreticisi: YZ satırındaki uretici_aile, aynı ornek_no'lu insan satırına da yazılır
    cift_uretici = veri[veri["etiket"] == 1].set_index("ornek_no")["uretici_aile"]
    veri["cift_uretici"] = veri["ornek_no"].map(cift_uretici)

    egitim = veri[veri["bolme"] == "egitim"].reset_index(drop=True)
    dogrulama = veri[veri["bolme"] == "dogrulama"].reset_index(drop=True)

    # Tüm üreticilerle eğitilmiş modellerin (2. ve 3. aşama) doğrulama olasılıkları: karşılaştırma tabanı
    olas2 = pd.read_csv("sonuclar/02_dogrulama_olasiliklari.csv")
    olas3 = pd.read_csv("sonuclar/03_dogrulama_olasiliklari.csv")
    assert (olas2["ornek_no"].values == dogrulama["ornek_no"].values).all()
    assert (olas3["ornek_no"].values == dogrulama["ornek_no"].values).all()

    katlar = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    satirlar, ayar_satirlari = [], []
    olasilik_tablosu = dogrulama[["ornek_no", "etiket", "uretici_aile"]].copy()

    def kaydet(senaryo, model, kosul, tohum, y, olasilik):
        satirlar.append({"dislanan": senaryo, "model": model, "kosul": kosul, "tohum": tohum,
                         "n_insan": int((y == 0).sum()), "n_yz": int((y == 1).sum()),
                         **olcutler(y, olasilik)})

    for dislanan in URETICILER:
        t0 = time.time()
        # Eğitim: yalnızca diğer iki üreticinin çiftleri (dışlananın insan eşleri de çıkar -> 50/50)
        egt = egitim[egitim["cift_uretici"] != dislanan].reset_index(drop=True)
        # Ölçüm: doğrulamadaki tüm insan yorumları + dışlanan üreticinin YZ yorumları
        maske = ((dogrulama["etiket"] == 0) | (dogrulama["uretici_aile"] == dislanan)).values
        olc = dogrulama[maske].reset_index(drop=True)
        y_olc = olc["etiket"].values
        assert dislanan not in set(egt.loc[egt["etiket"] == 1, "uretici_aile"])
        print(f"\n=== Dışlanan: {dislanan} | eğitim {len(egt)} yorum ({egt['urun_kimligi'].nunique()} ürün) "
              f"| ölçüm {int((y_olc == 0).sum())} insan + {int((y_olc == 1).sum())} YZ ===", flush=True)

        # --- Karşılaştırma tabanı: tüm üreticilerle eğitilmiş modeller, aynı ölçüm alt kümesi
        for kod in ["M1", "M2"]:
            kaydet(dislanan, kod, "tum_ureticiler", np.nan, y_olc, olas2.loc[maske, f"{kod}_ozgun"].values)
        for kod in ["M3", "M4"]:
            for tohum in bo.TOHUMLAR:
                kaydet(dislanan, kod, "tum_ureticiler", tohum, y_olc, olas3.loc[maske, f"{kod}_tohum{tohum}"].values)

        # --- M1, M2: ayar seçimi yalnızca LOGO eğitim kümesinde (5 katlı, ürün gruplu)
        X_egt = tablo_hazirla(egt, "ozgun")
        X_olc = tablo_hazirla(olc, "ozgun")
        for kod in ["M1", "M2"]:
            boru, izgara = model_kur(kod)
            arama = GridSearchCV(boru, izgara, scoring="f1_macro", cv=katlar, n_jobs=-1)
            arama.fit(X_egt, egt["etiket"].values, groups=egt["urun_kimligi"].values)
            olasilik = arama.predict_proba(X_olc)[:, 1]
            kaydet(dislanan, kod, "logo", np.nan, y_olc, olasilik)
            olasilik_tablosu.loc[maske, f"{dislanan}_{kod}"] = olasilik
            ayar_satirlari.append({"dislanan": dislanan, "model": kod, "ayar": json.dumps(arama.best_params_)})
            print(f"  {kod}: seçilen {arama.best_params_} | makro F1={satirlar[-1]['makro_f1']:.4f} "
                  f"YZ duyarlılık={satirlar[-1]['yz_duyarlilik']:.4f} FPR={satirlar[-1]['fpr']:.4f}", flush=True)

        # --- M3, M4: iç doğrulama da LOGO eğitim kümesinden; ölçekleme iç eğitimde öğrenilir
        ic_egt, ic_dog = bo.ic_bolme(egt)
        olcekleyici = bo.olcekleyici_ogren(ic_egt)
        kume_egt = bo.kume_hazirla(ic_egt, olcekleyici)
        kume_ic = bo.kume_hazirla(ic_dog, olcekleyici)
        kume_olc = bo.kume_hazirla(olc, olcekleyici)
        for kod, uslup_kullan in [("M3", False), ("M4", True)]:
            secilen, _ = bo.ayar_ara(uslup_kullan, kume_egt, kume_ic, etiket=f"{dislanan} {kod}")
            ayar_satirlari.append({"dislanan": dislanan, "model": kod, "ayar": json.dumps(secilen)})
            for tohum in bo.TOHUMLAR:
                model, _, donem, _ = bo.egit(uslup_kullan, secilen["ogrenme_orani"], secilen["batch"],
                                             tohum, kume_egt, kume_ic)
                olasilik = bo.olasilik_hesapla(model, kume_olc)
                del model
                bo.bellek_bosalt()
                kaydet(dislanan, kod, "logo", tohum, y_olc, olasilik)
                olasilik_tablosu.loc[maske, f"{dislanan}_{kod}_tohum{tohum}"] = olasilik
                print(f"  {kod} tohum={tohum} (lr={secilen['ogrenme_orani']:.0e}, batch={secilen['batch']}, "
                      f"dönem {donem}): makro F1={satirlar[-1]['makro_f1']:.4f} "
                      f"YZ duyarlılık={satirlar[-1]['yz_duyarlilik']:.4f} FPR={satirlar[-1]['fpr']:.4f}",
                      flush=True)
        print(f"  senaryo süresi: {(time.time() - t0) / 60:.1f} dk", flush=True)

    metrikler = pd.DataFrame(satirlar)
    metrikler.round(4).to_csv("sonuclar/04_logo_metrikler.csv", index=False)
    pd.DataFrame(ayar_satirlari).to_csv("sonuclar/04_logo_ayarlar.csv", index=False)
    olasilik_tablosu.to_csv("sonuclar/04_logo_olasiliklari.csv", index=False)

    # Özet: tohumlar üzerinden ortalama ± std (M1, M2'de tek değer, std boş)
    ozet = metrikler.groupby(["dislanan", "model", "kosul"])[OZET_SUTUNLARI].agg(["mean", "std"])
    ozet.columns = [f"{s}_{'ort' if a == 'mean' else 'std'}" for s, a in ozet.columns]
    ozet = ozet.reset_index()
    ozet.round(4).to_csv("sonuclar/04_logo_ozet.csv", index=False)

    print("\n--- LOGO özeti (doğrulama; M3/M4: 3 tohum ort. ± std) ---")
    for _, s in ozet.iterrows():
        std = lambda k: "" if pd.isna(s[k + "_std"]) else f"±{s[k + '_std']:.4f}"
        print(f"{s['dislanan']:7s} {s['model']} {s['kosul']:15s} makro F1={s['makro_f1_ort']:.4f}{std('makro_f1')} "
              f"YZ duyarlılık={s['yz_duyarlilik_ort']:.4f}{std('yz_duyarlilik')} "
              f"FPR={s['fpr_ort']:.4f}{std('fpr')} AUC={s['roc_auc_ort']:.4f}{std('roc_auc')}")



# ===============================================================
# LOGO grafiği (04_logo_ozet.csv'den; eğitimsiz yeniden çizilebilir)
# ===============================================================
def logo_grafik(ozet_yolu="sonuclar/04_logo_ozet.csv", cikis="sonuclar/04_logo.png"):
    # 6. aşama aynı grafiği test sonuçlarıyla çizmek için bu fonksiyonu yeniden kullanır
    ozet = pd.read_csv(ozet_yolu)
    # Grafik: YZ duyarlılığı ve FPR; çubuk = LOGO, siyah çizgi = tüm üreticilerle eğitilmiş model
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": YAZI,
                         "xtick.color": YAZI, "ytick.color": YAZI,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, eksen = plt.subplots(1, 2, figsize=(13, 4.8))
    genislik = 0.2
    for ax, olcut, baslik in [(eksen[0], "yz_duyarlilik", "Dışlanan üreticinin YZ duyarlılığı"),
                              (eksen[1], "fpr", "Yanlış pozitif oranı (insan yorumları)")]:
        for j, kod in enumerate(MODELLER):
            x = np.arange(len(URETICILER)) + (j - 1.5) * genislik
            logo = ozet[(ozet["model"] == kod) & (ozet["kosul"] == "logo")].set_index("dislanan").loc[URETICILER]
            tum = ozet[(ozet["model"] == kod) & (ozet["kosul"] == "tum_ureticiler")].set_index("dislanan").loc[URETICILER]
            std = logo[f"{olcut}_std"]
            c = ax.bar(x, logo[f"{olcut}_ort"], width=genislik - 0.02, color=MODEL_RENGI[kod], label=kod,
                       yerr=None if std.isna().all() else std, capsize=3,   # M1/M2: tek değer, hata çubuğu yok
                       error_kw={"ecolor": "#0b0b0b", "elinewidth": 1})
            ax.bar_label(c, fmt="%.2f", padding=2, color=YAZI, fontsize=8)
            ax.hlines(tum[f"{olcut}_ort"], x - genislik / 2.4, x + genislik / 2.4, colors="#0b0b0b", linewidth=2)
        ax.set_xticks(np.arange(len(URETICILER)), [f"{u} dışlandı" for u in URETICILER])
        ax.set_ylim(0, 1.1)
        ax.set_title(baslik, loc="left")
        ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
        ax.set_axisbelow(True)
    tutamac, etiket = eksen[0].get_legend_handles_labels()
    fig.legend(tutamac, etiket, frameon=False, ncol=4, loc="upper center")   # lejant çubukların üstünde
    fig.text(0.01, 0.01, "Çubuk: LOGO (2 üreticiyle eğitim). Siyah çizgi: 3 üreticiyle eğitilmiş model, aynı ölçüm kümesi. "
             "M3/M4: 3 tohum ort. ± std.", color=YAZI, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(cikis, dpi=150)
    print(f"Grafik kaydedildi: {cikis}")


# ===============================================================
# BÖLÜM B: Hata analizi (asıl doğrulama, tüm üreticilerle eğitilmiş en iyi model)
# ===============================================================
def hata_analizi():
    from ortak import USLUP_SUTUNLARI, uslup_ozellikleri

    veri = pd.read_csv("veri/temiz_veri.csv")
    dogrulama = veri[veri["bolme"] == "dogrulama"].reset_index(drop=True)

    # En iyi modeli doğrulama makro F1'e göre seç (M3/M4 için 3 tohum ortalaması)
    m2 = pd.read_csv("sonuclar/02_metrikler.csv")
    m2 = m2[m2["surum"] == "ozgun"].set_index("model")["makro_f1"]
    m3 = pd.read_csv("sonuclar/03_ozet.csv", index_col=0)["makro_f1_ort"]
    skorlar = {"M1": m2["M1"], "M2": m2["M2"], "M3": m3["M3"], "M4": m3["M4"]}
    en_iyi = max(MODELLER, key=lambda k: skorlar[k])   # eşitlikte listede önce gelen (daha sade) model
    print(f"\nHata analizi modeli: {en_iyi} (doğrulama makro F1: "
          + ", ".join(f"{k}={v:.4f}" for k, v in skorlar.items()) + ")")

    if en_iyi in ["M1", "M2"]:
        olas = pd.read_csv("sonuclar/02_dogrulama_olasiliklari.csv")
        olasilik = olas[f"{en_iyi}_ozgun"].values
        aciklama = f"{en_iyi} (özgün metin)"
    else:
        olas = pd.read_csv("sonuclar/03_dogrulama_olasiliklari.csv")
        sutunlar = [c for c in olas.columns if c.startswith(f"{en_iyi}_tohum")]
        olasilik = olas[sutunlar].mean(axis=1).values       # 3 tohumun olasılık ortalaması
        aciklama = f"{en_iyi} (3 tohumun olasılık ortalaması)"
    assert (olas["ornek_no"].values == dogrulama["ornek_no"].values).all()

    tablo = dogrulama[["ornek_no", "kategori", "puan", "uretici_aile", "etiket", "yorum_metni"]].copy()
    tablo["yz_olasiligi"] = olasilik
    uslup = pd.DataFrame([uslup_ozellikleri(m) for m in tablo["yorum_metni"]])
    for s in ["kelime_sayisi", "virgul_orani", "noktalama_orani", "buyuk_harf_orani"]:
        tablo[s] = uslup[s].values

    # Yanlış alarm: insan yorumu ama olasılık >= 0,50; en güvenli = olasılığı en yüksek
    yanlis_alarm = (tablo[(tablo["etiket"] == 0) & (tablo["yz_olasiligi"] >= 0.5)]
                    .sort_values("yz_olasiligi", ascending=False).head(15))
    # Kaçan YZ: YZ yorumu ama olasılık < 0,50; en güvenli = olasılığı en düşük
    kacan = (tablo[(tablo["etiket"] == 1) & (tablo["yz_olasiligi"] < 0.5)]
             .sort_values("yz_olasiligi", ascending=True).head(15))
    sutun = ["ornek_no", "kategori", "puan", "uretici_aile", "yz_olasiligi", "kelime_sayisi",
             "virgul_orani", "noktalama_orani", "buyuk_harf_orani", "yorum_metni"]
    yanlis_alarm[sutun].round(4).to_csv("sonuclar/04_yanlis_alarmlar.csv", index=False)
    kacan[sutun].round(4).to_csv("sonuclar/04_kacan_yz.csv", index=False)
    with open("sonuclar/04_hata_modeli.json", "w") as f:
        json.dump({"model": en_iyi, "aciklama": aciklama, "skorlar": skorlar,
                   "toplam_yanlis_alarm": int(((tablo["etiket"] == 0) & (tablo["yz_olasiligi"] >= 0.5)).sum()),
                   "toplam_kacan_yz": int(((tablo["etiket"] == 1) & (tablo["yz_olasiligi"] < 0.5)).sum())},
                  f, indent=2, ensure_ascii=False)

    pd.set_option("display.max_colwidth", 90)
    pd.set_option("display.width", 250)
    print(f"\n--- En güvenli yanlış alarmlar ({len(yanlis_alarm)}) ---")
    print(yanlis_alarm[["ornek_no", "kategori", "puan", "yz_olasiligi", "yorum_metni"]].round(3).to_string(index=False))
    print(f"\n--- En güvenli kaçan YZ yorumları ({len(kacan)}) ---")
    print(kacan[["ornek_no", "uretici_aile", "puan", "yz_olasiligi", "yorum_metni"]].round(3).to_string(index=False))


if __name__ == "__main__":
    if "--yalniz-grafik" in sys.argv:
        logo_grafik()                    # grafik CSV'den yeniden çizilir
    else:
        baslangic = time.time()
        logo_calistir()
        logo_grafik()
        hata_analizi()
        print(f"\nToplam süre: {(time.time() - baslangic) / 60:.1f} dakika")
