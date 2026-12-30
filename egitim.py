# 2. ADIM: Ön işleme, 3 modelin eğitimi, anomali tespiti, karşılaştırma ve kaydetme

import json
import os
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42
EPOCH = 20
BATCH = 32
HUBER_DELTA = 1.0
keras.utils.set_random_seed(SEED)
os.makedirs("grafikler", exist_ok=True)

# ---------------- VERİ ÖN İŞLEME ----------------
veri = pd.read_csv("factory_dataset.csv")

# Model sadece bu 6 sensör sütunundan öğreniyor
OZELLIKLER = ["Temperature", "Vibration", "Pressure", "Motor_RPM", "Current", "Working_Hours"]

normal = veri[veri["Is_Anomaly"] == 0]
anomali = veri[veri["Is_Anomaly"] == 1]

# Normal veriler: %70 eğitim, %10 doğrulama, %20 test
egitim_df, kalan = train_test_split(normal, train_size=1050, random_state=SEED)
dogrulama_df, test_normal = train_test_split(kalan, train_size=150, random_state=SEED)

# Anomaliler sadece teste ekleniyor
test_df = pd.concat([test_normal, anomali])
y_test = test_df["Is_Anomaly"].values

# Ölçekleyici SADECE eğitim verisine fit ediliyor (yoksa veri sızıntısı olur)
scaler = StandardScaler()
X_egitim = scaler.fit_transform(egitim_df[OZELLIKLER].values)
X_dogrulama = scaler.transform(dogrulama_df[OZELLIKLER].values)
X_test = scaler.transform(test_df[OZELLIKLER].values)

# Autoencoder'da girdi ve hedef aynı
print("Eğitim girdi boyutu (x):", X_egitim.shape)
print("Eğitim hedef boyutu (y):", X_egitim.shape)
print("Doğrulama boyutu:", X_dogrulama.shape)
print("Test boyutu:", X_test.shape, "-> normal:", (y_test == 0).sum(), "anomali:", (y_test == 1).sum())


# ---------------- MODEL ----------------
def model_olustur():
    return keras.Sequential([
        keras.Input(shape=(6,)),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(3, activation="linear", name="bottleneck"),
        layers.Dense(16, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(6, activation="linear", name="cikis"),
    ])


ilk_model = model_olustur()
baslangic_agirliklari = ilk_model.get_weights()  # üç model de buradan başlayacak
ilk_model.summary()

# Parametre hesabı: (giriş x nöron) + nöron (bias)
katmanlar = [6, 64, 32, 16, 3, 16, 32, 64, 6]
toplam = 0
for giris, noron in zip(katmanlar[:-1], katmanlar[1:]):
    p = giris * noron + noron
    toplam += p
    print(f"{giris} x {noron} + {noron} = {p}")
print("Elle hesap:", toplam, "| Keras:", ilk_model.count_params())
assert toplam == ilk_model.count_params()

# İlk eğitimde TensorFlow'un açılış yükü oluyor. Süre karşılaştırması adil olsun
# diye önce kullanılmayan bir model ile kısa bir ısınma yapıyorum.
isinma = model_olustur()
isinma.compile(optimizer="adam", loss="mse")
isinma.fit(X_egitim, X_egitim, epochs=1, batch_size=BATCH, verbose=0)

# ---------------- 3 KAYIP FONKSİYONU DENEYİ ----------------
kayiplar = {
    "Model A (MSE)": keras.losses.MeanSquaredError(),
    "Model B (MAE)": keras.losses.MeanAbsoluteError(),
    "Model C (Huber)": keras.losses.Huber(delta=HUBER_DELTA),
}


def kayit_hatasi(model, X):
    # Ortak yöntem: üç modelde de her kayıt için ölçekli veride ortalama kare hata
    tahmin = model.predict(X, verbose=0)
    return np.mean((X - tahmin) ** 2, axis=1)


modeller, gecmisler, sonuclar, test_hatalari, cm_ler = {}, {}, [], {}, {}

for ad, kayip in kayiplar.items():
    keras.utils.set_random_seed(SEED)  # karıştırma sırası da aynı olsun
    model = model_olustur()
    model.set_weights(baslangic_agirliklari)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss=kayip)

    basla = time.perf_counter()
    gecmis = model.fit(X_egitim, X_egitim, validation_data=(X_dogrulama, X_dogrulama),
                       epochs=EPOCH, batch_size=BATCH, verbose=0)
    sure = time.perf_counter() - basla

    # Eşik sadece doğrulama verisinden
    dogrulama_hata = kayit_hatasi(model, X_dogrulama)
    esik = np.percentile(dogrulama_hata, 95)

    test_hata = kayit_hatasi(model, X_test)
    y_tahmin = (test_hata > esik).astype(int)

    # MSE ve MAE'yi sadece normal test kayıtlarında ölçtüm, çünkü modelin görevi
    # normal veriyi iyi kurmak (anomalide hatanın yüksek çıkması zaten istenen şey)
    X_tn = X_test[y_test == 0]
    fark = X_tn - model.predict(X_tn, verbose=0)

    modeller[ad], gecmisler[ad], test_hatalari[ad] = model, gecmis.history, test_hata
    cm_ler[ad] = confusion_matrix(y_test, y_tahmin)
    sonuclar.append({
        "Model": ad,
        "Accuracy": accuracy_score(y_test, y_tahmin),
        "Precision": precision_score(y_test, y_tahmin),
        "Recall": recall_score(y_test, y_tahmin),
        "F1_Score": f1_score(y_test, y_tahmin),
        "MSE": np.mean(fark ** 2),
        "MAE": np.mean(np.abs(fark)),
        "Egitim_Suresi_sn": sure,
        "Esik_Degeri": esik,
        "Egitim_Kaybi": gecmis.history["loss"][-1],
        "Dogrulama_Kaybi": gecmis.history["val_loss"][-1],
        "Dogrulama_Ortak_Hata": dogrulama_hata.mean(),
    })
    print("\n", ad, "\n", cm_ler[ad])

sonuc_df = pd.DataFrame(sonuclar).round(4)
sonuc_df.to_csv("results.csv", index=False, encoding="utf-8-sig")
print("\n", sonuc_df.T)

adim = int(np.ceil(len(X_egitim) / BATCH))
print(f"\nİterasyon: {adim} x {EPOCH} = {adim * EPOCH} (model başına), toplam {adim * EPOCH * 3}")

# ---------------- GRAFİKLER ----------------
fig, eksenler = plt.subplots(1, 3, figsize=(15, 4))
for ax, (ad, g) in zip(eksenler, gecmisler.items()):
    ax.plot(range(1, EPOCH + 1), g["loss"], label="Eğitim")
    ax.plot(range(1, EPOCH + 1), g["val_loss"], label="Doğrulama")
    ax.set(title=ad, xlabel="Epoch", ylabel="Kayıp")
    ax.legend()
plt.tight_layout()
plt.savefig("grafikler/kayip_grafikleri.png", dpi=130)
plt.close()

fig, eksenler = plt.subplots(1, 3, figsize=(15, 4))
for ax, (ad, cm) in zip(eksenler, cm_ler.items()):
    ConfusionMatrixDisplay(cm, display_labels=["Normal", "Anomali"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set(title=ad, xlabel="Tahmin", ylabel="Gerçek")
plt.tight_layout()
plt.savefig("grafikler/confusion_matrix.png", dpi=130)
plt.close()

fig, eksenler = plt.subplots(1, 3, figsize=(15, 4))
for ax, s in zip(eksenler, sonuclar):
    h = test_hatalari[s["Model"]]
    kutular = np.logspace(np.log10(h.min()), np.log10(h.max()), 40)
    ax.hist(h[y_test == 0], bins=kutular, alpha=0.6, label="Normal")
    ax.hist(h[y_test == 1], bins=kutular, alpha=0.6, label="Anomali")
    ax.axvline(s["Esik_Degeri"], color="black", linestyle="--", label="Eşik")
    ax.set_xscale("log")
    ax.set(title=s["Model"], xlabel="Yeniden oluşturma hatası (log)", ylabel="Kayıt sayısı")
    ax.legend()
plt.tight_layout()
plt.savefig("grafikler/hata_dagilimi.png", dpi=130)
plt.close()

# ---------------- EN İYİ MODELİ KAYDETME ----------------
# Seçim test sonucuna göre değil, doğrulamadaki ortak hataya göre
en_iyi = min(sonuclar, key=lambda s: s["Dogrulama_Ortak_Hata"])
ad = en_iyi["Model"]
print("\nEn başarılı model:", ad)

modeller[ad].save("anomaly_model.keras")
joblib.dump(scaler, "scaler.pkl")
with open("config.json", "w", encoding="utf-8") as f:
    json.dump({"model": ad, "threshold": float(en_iyi["Esik_Degeri"]), "features": OZELLIKLER,
               "error_method": "mse_scaled", "percentile": 95, "huber_delta": HUBER_DELTA},
              f, ensure_ascii=False, indent=2)

# Kaydetme öncesi ve sonrası tahminler aynı mı?
once = modeller[ad].predict(X_test, verbose=0)
yuklenen = keras.models.load_model("anomaly_model.keras")
sonra = yuklenen.predict(X_test, verbose=0)
print("Tahminler eşleşiyor mu:", np.allclose(once, sonra), "| en büyük fark:", np.abs(once - sonra).max())
assert np.allclose(once, sonra)

# Farklı bir programda (test_sistem.py) da kontrol edebilmek için hataları saklıyorum
pd.DataFrame({"Record_ID": test_df["Record_ID"].values, "Is_Anomaly": y_test,
              "Hata": test_hatalari[ad]}).to_csv("test_hatalari.csv", index=False)
