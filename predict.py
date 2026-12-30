# Kaydedilen modeli yükleyip eğitim yapmadan tahmin yapan dosya
# Örnek:  python predict.py 50 0.75 3.5 1400 10 12
# Sıra :  sıcaklık titreşim basınç devir akım çalışma_saati

import json
import math
import os
import sys

import joblib
import numpy as np
from tensorflow import keras

KLASOR = os.path.dirname(os.path.abspath(__file__))

model = keras.models.load_model(os.path.join(KLASOR, "anomaly_model.keras"))
scaler = joblib.load(os.path.join(KLASOR, "scaler.pkl"))
with open(os.path.join(KLASOR, "config.json"), encoding="utf-8") as f:
    config = json.load(f)

OZELLIKLER = config["features"]
ESIK = config["threshold"]


def kontrol_et(kayit):
    """Girişi kontrol eder, sorun varsa anlaşılır bir ValueError verir."""
    degerler = []
    for sutun in OZELLIKLER:
        deger = kayit.get(sutun)
        if deger is None or str(deger).strip() == "":
            raise ValueError(f"Eksik sensör bilgisi: {sutun}")
        try:
            deger = float(deger)
        except (TypeError, ValueError):
            raise ValueError(f"{sutun} sayı olmalı, girilen değer: '{deger}'")
        if math.isnan(deger):
            raise ValueError(f"Eksik sensör bilgisi: {sutun}")
        if math.isinf(deger):
            raise ValueError(f"{sutun} sonsuz olamaz")
        degerler.append(deger)

    if all(d == 0 for d in degerler):
        raise ValueError("Bütün sensörler 0 geldi. Makine kapalı ya da sensör bağlantısı kopuk olabilir.")

    # Sıcaklık eksi olabilir ama diğerleri fiziksel olarak negatif olamaz
    for sutun, deger in zip(OZELLIKLER, degerler):
        if sutun != "Temperature" and deger < 0:
            raise ValueError(f"{sutun} negatif olamaz: {deger}")
    return degerler


def tahmin_et(kayit):
    """Sadece sensör değerlerine bakar. Bakım notu ve arşiv kaydı gelse bile kullanılmaz."""
    degerler = kontrol_et(kayit)
    X = scaler.transform(np.array([degerler]))
    cikti = model.predict(X, verbose=0)
    hata = float(np.mean((X - cikti) ** 2))
    return {"hata": hata, "esik": ESIK, "sonuc": "ANOMALİ" if hata > ESIK else "NORMAL"}


if __name__ == "__main__":
    girilen = sys.argv[1:] or ["50", "0.75", "3.5", "1400", "10", "12"]
    if len(girilen) > len(OZELLIKLER):
        sys.exit(f"HATA: {len(OZELLIKLER)} değer girilmeli: {', '.join(OZELLIKLER)}")
    try:
        s = tahmin_et(dict(zip(OZELLIKLER, girilen)))
        print(f"Sonuç: {s['sonuc']} | Hata: {s['hata']:.4f} | Eşik: {s['esik']:.4f}")
    except ValueError as e:
        sys.exit(f"HATA: {e}")
