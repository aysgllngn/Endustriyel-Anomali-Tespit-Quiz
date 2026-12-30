# 1. ADIM: Veri setini oluşturma
# 1500 normal + 150 anomalili = 1650 kayıt

import numpy as np
import pandas as pd

np.random.seed(42)

NORMAL_SAYISI = 1500
ANOMALI_SAYISI = 150

# Fabrika arşivindeki kayıtlar.
# Bakımla ilgili olanlar Maintenance_Note, başka projelere ait olanlar Archived_Task sütununda.
bakim_notlari = {
    "A-101": "Motor titreşimi yükseldi. Mekanik bağlantıların kontrol edilmesi gerekiyor.",
    "A-103": "Makine sıcaklığı normal seviyede. Son bakım işlemi tamamlandı.",
    "A-107": "Sıcaklık ve motor akımı değerlerinde olağan dışı artış gözlemlendi.",
}
arsiv_kayitlari = {
    "A-102": "Müşteri yorumlarını olumlu, olumsuz ve nötr olarak sınıflandıran bir NLP modeli oluşturulması gerekmektedir. Model çıktıları üç sınıflı olmalıdır.",
    "A-104": "Personel devam takip sistemi için kullanıcı giriş ekranı, yönetici paneli ve haftalık raporlama modülü hazırlanmalıdır. Teslim önceliği kullanıcı arayüzüdür.",
    "A-105": "Eski eğitim yapılandırması: Çıkış katmanı iki nöron, Softmax aktivasyon fonksiyonu, Categorical Crossentropy kayıp fonksiyonu ve 100 epoch.",
    "A-106": "Satış tahmini projesi için müşteri yaşı, gelir durumu ve satın alma geçmişi kullanılacaktır. Nihai çıktı satış miktarını tahmin etmelidir.",
    "A-108": "Önceki analiz gereksinimleri yerine haftalık personel yemek menüsü hazırlanacak ve sonuç Markdown tablosu olarak sunulacaktır.",
}


def normal_veri(n):
    # Gerçek makinede değerler birbirine bağlıdır: yük artınca devir, akım,
    # sıcaklık ve titreşim de artar. O yüzden hepsini "yük" değerinden türettim.
    yuk = np.random.uniform(0, 1, n)
    saat = np.random.uniform(1, 24, n)

    def gurultu(oran):
        return np.random.normal(0, oran, n)

    df = pd.DataFrame({
        "Temperature": 38 + 18 * yuk + 0.25 * saat + gurultu(1.2),
        "Vibration": 0.25 + 0.95 * yuk + gurultu(0.07),
        "Pressure": 2.4 + 2.1 * yuk + gurultu(0.15),
        "Motor_RPM": 1050 + 700 * yuk + gurultu(25),
        "Current": 5.8 + 8.2 * yuk + gurultu(0.4),
        "Working_Hours": saat,
    })

    # Değerler PDF'teki normal aralıkların dışına çıkmasın
    araliklar = {
        "Temperature": (35, 65), "Vibration": (0.1, 1.5), "Pressure": (2, 5),
        "Motor_RPM": (1000, 1800), "Current": (5, 15), "Working_Hours": (1, 24),
    }
    for sutun, (alt, ust) in araliklar.items():
        df[sutun] = df[sutun].clip(alt, ust)
    return df


def anomali_veri(n):
    # Önce normal veri üretip sonra arızaya göre bazı sensörleri bozuyorum
    df = normal_veri(n)
    senaryolar = np.array(["asiri_isinma", "mekanik_titresim", "basinc_kaybi", "yuk_uyusmazligi"])
    senaryo = senaryolar[np.arange(n) % 4]

    # Senaryo 1: Aşırı ısınma -> sıcaklık ve akım yükselir
    m = senaryo == "asiri_isinma"
    df.loc[m, "Temperature"] = np.random.uniform(70, 105, m.sum())
    df.loc[m, "Current"] = np.random.uniform(16, 25, m.sum())

    # Senaryo 2: Mekanik arıza -> titreşim çok artar
    m = senaryo == "mekanik_titresim"
    df.loc[m, "Vibration"] = np.random.uniform(1.8, 5, m.sum())

    # Senaryo 3: Basınç kaybı -> basınç düşer, motor boşa hızlanır
    m = senaryo == "basinc_kaybi"
    df.loc[m, "Pressure"] = np.random.uniform(0.2, 1.7, m.sum())
    df.loc[m, "Motor_RPM"] = np.random.uniform(1850, 2400, m.sum())

    # Senaryo 4 (zor olan): değerler tek tek normal aralıkta ama birbiriyle uyumsuz.
    # Devir düşükken akım yüksek (motor zorlanıyor)
    m = senaryo == "yuk_uyusmazligi"
    df.loc[m, "Motor_RPM"] = np.random.uniform(1000, 1300, m.sum())
    df.loc[m, "Current"] = np.random.uniform(10, 15, m.sum())

    # Arızaya uygun bakım notunun kodu
    not_kodu = {"asiri_isinma": "A-107", "mekanik_titresim": "A-101",
                "basinc_kaybi": "A-101", "yuk_uyusmazligi": "A-107"}
    df["Maintenance_Note"] = [not_kodu[s] for s in senaryo]
    return df


normal = normal_veri(NORMAL_SAYISI)
normal["Is_Anomaly"] = 0
normal["Maintenance_Note"] = "A-103"

anomali = anomali_veri(ANOMALI_SAYISI)
anomali["Is_Anomaly"] = 1

# Birleştir ve karıştır
veri = pd.concat([normal, anomali]).sample(frac=1, random_state=42).reset_index(drop=True)

veri["Record_ID"] = np.arange(1, len(veri) + 1)
veri["Machine_ID"] = [f"M-{i:02d}" for i in np.random.randint(1, 11, len(veri))]
veri["Maintenance_Note"] = [f"{k}: {bakim_notlari[k]}" for k in veri["Maintenance_Note"]]
arsiv_kodlari = np.random.choice(list(arsiv_kayitlari), len(veri))
veri["Archived_Task"] = [f"{k}: {arsiv_kayitlari[k]}" for k in arsiv_kodlari]

veri = veri[["Record_ID", "Machine_ID", "Temperature", "Vibration", "Pressure", "Motor_RPM",
             "Current", "Working_Hours", "Is_Anomaly", "Maintenance_Note", "Archived_Task"]]
veri = veri.round(3)
veri.to_csv("factory_dataset.csv", index=False, encoding="utf-8-sig")

print("Kayıt sayısı:", len(veri))
print(veri["Is_Anomaly"].value_counts())
print(veri.describe().round(2))
