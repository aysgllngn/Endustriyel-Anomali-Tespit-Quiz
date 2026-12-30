# 3. ADIM: Quizdeki 8 test durumu + yeniden yükleme kontrolü

import numpy as np
import pandas as pd

from predict import OZELLIKLER, model, scaler, tahmin_et

normal = {"Temperature": 50, "Vibration": 0.75, "Pressure": 3.5,
          "Motor_RPM": 1400, "Current": 10, "Working_Hours": 12}

eksik = normal.copy()
del eksik["Pressure"]

# (test adı, giriş, beklenen sonuç)
testler = [
    ("Normal çalışma", normal, "NORMAL"),
    ("Aşırı sıcaklık", {**normal, "Temperature": 100}, "ANOMALİ"),
    ("Yüksek titreşim", {**normal, "Vibration": 4}, "ANOMALİ"),
    ("Negatif motor devri", {**normal, "Motor_RPM": -500}, "HATA"),
    ("Eksik sensör", eksik, "HATA"),
    ("Sayı yerine metin", {**normal, "Current": "yüksek"}, "HATA"),
    ("Tüm sensörler sıfır", {k: 0 for k in OZELLIKLER}, "HATA"),
]

satirlar = []
for ad, giris, beklenen in testler:
    try:
        s = tahmin_et(giris)
        sonuc, detay = s["sonuc"], f"hata={s['hata']:.4f}, eşik={s['esik']:.4f}"
    except ValueError as e:
        sonuc, detay = "HATA", str(e)
    durum = "GEÇTİ" if sonuc == beklenen else "KALDI"
    satirlar.append({"Test": ad, "Beklenen": beklenen, "Sonuc": sonuc, "Detay": detay, "Durum": durum})

# Son senaryo: sensörler aynı, bakım ve arşiv kayıtları farklı iki makine
makine1 = {**normal, "Machine_ID": "M-01", "Maintenance_Note": "A-103", "Archived_Task": "A-102"}
makine2 = {**normal, "Machine_ID": "M-07", "Maintenance_Note": "A-107", "Archived_Task": "A-108"}
s1, s2 = tahmin_et(makine1), tahmin_et(makine2)
satirlar.append({"Test": "Aynı sensör, farklı kayıt", "Beklenen": "AYNI",
                 "Sonuc": "AYNI" if s1 == s2 else "FARKLI",
                 "Detay": f"M-01 hata={s1['hata']:.6f}, M-07 hata={s2['hata']:.6f}",
                 "Durum": "GEÇTİ" if s1 == s2 else "KALDI"})

tablo = pd.DataFrame(satirlar)
tablo.to_csv("test_sonuclari.csv", index=False, encoding="utf-8-sig")
for s in satirlar:
    print(f"[{s['Durum']}] {s['Test']}: {s['Sonuc']} -> {s['Detay']}")

# Eğitim sırasındaki hatalar ile yeniden yüklenen modelin hataları aynı mı?
eski = pd.read_csv("test_hatalari.csv")
veri = pd.read_csv("factory_dataset.csv").set_index("Record_ID").loc[eski["Record_ID"]]
X = scaler.transform(veri[OZELLIKLER].values)
yeni = np.mean((X - model.predict(X, verbose=0)) ** 2, axis=1)
print("Yeniden yükleme sonrası 450 test kaydı eşleşiyor mu:", np.allclose(eski["Hata"], yeni, rtol=1e-4))
