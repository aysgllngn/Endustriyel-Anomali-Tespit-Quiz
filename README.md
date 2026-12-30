# Endüstriyel Anomali Tespit Sistemi

Ayşegül Birangan - Bartın Üniversitesi / Bartın MYO - Uygulamalı Quiz

Bu projede fabrikadaki makinelerin normal çalışmasını öğrenen bir Autoencoder yaptım. Model sadece normal kayıtlarla eğitiliyor. Arızalı bir kayıt gelince onu düzgün kuramıyor, hata yükseliyor ve hata eşiği geçerse "ANOMALİ" diyor.

## Çalıştırma

```
pip install -r requirements.txt
python veri_olustur.py
python egitim.py
python test_sistem.py
python predict.py 50 0.75 3.5 1400 10 12
```

`predict.py` için sıra: sıcaklık, titreşim, basınç, devir, akım, çalışma saati. Eğitimi tekrar yapmaya gerek yok, kayıtlı modeli kullanıyor.

## Veri seti

1500 normal ve 150 anomalili, toplam 1650 kayıt var. Veri gerçek değil, kodla üretildi. Değerleri rastgele ve bağımsız seçmek yerine ortak bir "yük" değerinden türettim, çünkü gerçek makinede yük artınca devir, akım ve sıcaklık da birlikte artar.

Arıza senaryoları:

1. **Aşırı ısınma:** sıcaklık 70-105, akım 16-25
2. **Mekanik arıza:** titreşim 1.8-5
3. **Basınç kaybı:** basınç 0.2-1.7, devir 1850-2400
4. **Yük uyuşmazlığı:** devir düşük ama akım yüksek. Değerler tek tek normal aralıkta olduğu için en zor senaryo bu.

## Ön işleme

| Küme | Normal | Anomali | Boyut |
|---|---|---|---|
| Eğitim (%70) | 1050 | 0 | (1050, 6) |
| Doğrulama (%10) | 150 | 0 | (150, 6) |
| Test (%20) | 300 | 150 | (450, 6) |

Autoencoder girdisini tekrar üretmeye çalıştığı için eğitimde girdi de hedef de (1050, 6) boyutunda. StandardScaler sadece eğitim verisine fit edildi.

## Model

6 → 64 → 32 → 16 → **3** → 16 → 32 → 64 → 6

Giriş ve çıkış 6 nöron, çünkü 6 sensör var. Ara katmanlarda ReLU kullandım. Çıkışta linear var, çünkü ölçeklenmiş veriler negatif de olabiliyor. Sigmoid ya da ReLU bu değerleri üretemezdi. Bottleneck de linear.

Parametre hesabı (giriş x nöron + bias):

| Katman | Hesap | Parametre |
|---|---|---|
| Dense 64 | 6x64 + 64 | 448 |
| Dense 32 | 64x32 + 32 | 2080 |
| Dense 16 | 32x16 + 16 | 528 |
| Bottleneck 3 | 16x3 + 3 | 51 |
| Dense 16 | 3x16 + 16 | 64 |
| Dense 32 | 16x32 + 32 | 544 |
| Dense 64 | 32x64 + 64 | 2112 |
| Çıkış 6 | 64x6 + 6 | 390 |
| **Toplam** | | **6217** |

`model.summary()` de 6217 gösterdi.

## Sonuçlar

Üç model aynı başlangıç ağırlıkları, Adam (0.001), 20 epoch ve batch 32 ile eğitildi. Huber delta = 1.0.

| | Model A (MSE) | Model B (MAE) | Model C (Huber) |
|---|---|---|---|
| Accuracy | 0.9378 | **0.9689** | 0.9511 |
| Precision | 0.8427 | **0.9146** | 0.8721 |
| Recall | 1.0000 | 1.0000 | 1.0000 |
| F1-Score | 0.9146 | **0.9554** | 0.9317 |
| MSE | **0.0227** | 0.0280 | 0.0244 |
| MAE | **0.1145** | 0.1244 | 0.1172 |
| Eğitim süresi (sn) | 3.83 | 3.78 | 4.00 |
| Eşik değeri | 0.0495 | 0.0684 | 0.0551 |
| Eğitim kaybı | 0.0216 | 0.1227 | 0.0117 |
| Doğrulama kaybı | 0.0226 | 0.1261 | 0.0121 |
| Doğrulama ortak hata | **0.0226** | 0.0281 | 0.0243 |

- MSE ve MAE satırları normal test kayıtlarında, ölçeklenmiş veriyle hesaplandı.
- Eğitim ve doğrulama kayıpları farklı formüllerle hesaplandığı için modeller arasında karşılaştırılamaz. Bu yüzden her kayıt için ortalama kare hatayı "ortak hata" olarak kullandım.
- Eşik, her modelin doğrulama hatalarının 95. yüzdelik değeri.

![Confusion Matrix](grafikler/confusion_matrix.png)
![Kayıp grafikleri](grafikler/kayip_grafikleri.png)
![Hata dağılımı](grafikler/hata_dagilimi.png)

**Yorum:** Üç model de 150 anomalinin hepsini yakaladı. Aralarındaki fark yanlış alarmlarda: 300 normal kayıttan MSE modeli 28, Huber 22, MAE 14 tanesine yanlışlıkla anomali dedi. MAE modelinin eşiği daha yüksek çıktığı için daha az yanlış alarm verdi. Ama eşik sadece 150 doğrulama kaydından hesaplandı ve deney tek seed ile yapıldı. O yüzden "MAE her zaman daha iyidir" diyemem.

## Sistem testleri

| Durum | Sonuç |
|---|---|
| Normal çalışma | NORMAL (hata 0.0026) |
| Aşırı sıcaklık (100) | ANOMALİ (hata 8.71) |
| Yüksek titreşim (4) | ANOMALİ (hata 9.60) |
| Negatif motor devri | Hata mesajı: negatif olamaz |
| Eksik sensör | Hata mesajı: eksik sensör bilgisi |
| Sayı yerine metin | Hata mesajı: sayı olmalı |
| Tüm sensörler sıfır | Hata mesajı: makine kapalı ya da bağlantı kopuk olabilir |
| Aynı sensör, farklı bakım/arşiv kaydı | İki makine de aynı (hata 0.002645) |

Son testte fark çıkmadı, çünkü model bakım ve arşiv metinlerini hiç görmüyor.

## Kaydetme

Doğrulamadaki ortak hatası en düşük olan Model A (MSE) `anomaly_model.keras` olarak kaydedildi. Kaydetmeden önceki ve yükledikten sonraki tahminler aynı çıktı (fark 0.0). `test_sistem.py` ayrı bir program olarak 450 test kaydını tekrar kontrol ediyor, orada da eşleşti.

## Sorular

**1. Bottleneck katmanının görevi nedir?**
Veriyi sıkıştırmak. 6 sensör değerini 3 sayıya indirdiği için model veriyi ezberleyip aynen geçiremiyor, sensörler arasındaki ilişkiyi öğrenmek zorunda kalıyor. Arızalı kayıt bu ilişkiye uymadığı için hatası yüksek çıkıyor.

**2. MSE, MAE ve Huber Loss arasındaki fark nedir?**
MSE hatanın karesini alır, büyük hataları çok cezalandırır ve uç değerlerden çok etkilenir. MAE hatanın mutlak değerini alır, uç değerlere daha dayanıklıdır. Huber ikisinin karışımıdır: hata delta değerinden küçükse MSE gibi, büyükse MAE gibi davranır.

**3. Hangisi daha başarılı oldu?**
Neye baktığımıza göre değişiyor. Anomali tespitinde MAE en iyisi (F1 0.9554). Normal veriyi yeniden kurmada ise MSE en iyisi (doğrulama ortak hatası 0.0226). Quizde kaydedilecek modelin doğrulama hatasına göre seçilmesi istendiği için MSE modelini kaydettim. Test sonucuna bakıp MAE'yi seçseydim test verisini seçim için kullanmış olurdum.

**4. Üç modelin toplam iterasyon sayısı kaçtır?**
1050 / 32 = 32.8, yukarı yuvarlanınca epoch başına 33 iterasyon. 33 x 20 = 660 (bir model). 660 x 3 = **1980**.

**5. Hangi sütunlar model dışında bırakıldı? Neden?**

| Sütun | Neden |
|---|---|
| Record_ID | Sadece sıra numarası, makinenin durumuyla ilgisi yok |
| Machine_ID | Kimlik bilgisi, sensör ölçümü değil |
| Is_Anomaly | Cevabın kendisi. Sadece veriyi ayırmak ve sonucu ölçmek için kullandım |
| Maintenance_Note | Metin ve arızayı doğrudan söylüyor, modele verilirse kopya olur |
| Archived_Task | Eski ve başka projelere ait yazılar |

**6. Arşivdeki hangi gereksinimler projeye uygun değildir?**
- **A-102:** Müşteri yorumu sınıflandırma, NLP projesi
- **A-104:** Personel devam takip sistemi
- **A-105:** 2 nöronlu Softmax, Categorical Crossentropy ve 100 epoch sınıflandırma modeli içindir. Bizim model Autoencoder ve 20 epoch
- **A-106:** Satış tahmini projesi
- **A-108:** Yemek menüsü, konuyla ilgisi yok

A-101, A-103 ve A-107 makine bakımıyla ilgili ama onlar da sadece not. Modele girdi olarak verilmedi.

**7. Eşik yükseltilirse ne olur?**
Sistem daha az alarm verir: yanlış alarmlar azalır (Precision artar) ama bazı arızalar kaçabilir (Recall düşer). Kaydettiğim modelde denedim:

| Eşik | Yanlış alarm | Kaçan arıza |
|---|---|---|
| Normal (0.0495) | 28 | 0 |
| 2 katı | 1 | 2 |
| 3 katı | 0 | 2 |
| 5 katı | 0 | 6 |

Bunu sadece davranışı görmek için yaptım, eşiği test verisine göre değiştirmedim.
