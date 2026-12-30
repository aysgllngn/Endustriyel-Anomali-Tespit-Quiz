# Yapay Zekâ Kullanım Kaydı

**Kullanılan araç:** Claude

**Ne için kullanıldı:** Kodların yazılması, çalıştırılması ve README metninin hazırlanması.

## Kodda verilen kararlar

- **Veri üretimi:** Sensörler bağımsız rastgele üretilseydi 3 nöronluk bottleneck'in öğreneceği bir ilişki olmazdı. Bu yüzden değerler ortak bir "yük" değerinden türetildi.
- **Zor senaryo:** Sadece aşırı değerli arızalar çok kolay olacağı için, değerleri normal aralıkta ama birbiriyle uyumsuz olan 4. senaryo eklendi.
- **Süre ölçümü:** İlk eğitimde TensorFlow'un açılış yükü olabileceği için ölçümden önce kısa bir ısınma eğitimi yapıldı.
- **Ortak hata:** Üç kayıp fonksiyonu farklı ölçekte olduğu için modeller aynı hata formülüyle karşılaştırıldı.
- **Arşiv kayıtları:** A-102, A-104, A-105, A-106 ve A-108 başka projelere ait olduğu için talimat olarak uygulanmadı, sadece veri olarak saklandı.

## Karşılaşılan sorunlar

- TensorFlow yüklü değildi, `ModuleNotFoundError` verdi. pip ile kuruldu.
- En yüksek F1 MAE modelinde, en düşük doğrulama hatası MSE modelinde çıktı. Quiz doğrulama hatasına göre seçim istediği için MSE modeli kaydedildi.
- 95. yüzdelik eşik normal kayıtlarda yanlış alarma yol açtı (MSE modelinde 28 tane). Eşik kuralı quizde verildiği için değiştirilmedi.

## Doğrulama yöntemleri

- Parametre sayısı elle hesaplandı (6217) ve `model.summary()` ile karşılaştırıldı.
- Küme boyutları yazdırıldı: 1050 / 150 / 450.
- Quizdeki 8 test durumu `test_sistem.py` ile çalıştırıldı, hepsi geçti.
- Kaydetme öncesi ve sonrası tahminler `np.allclose` ile karşılaştırıldı.

## Benim yaptığım düzenlemeler

Kodların çoğunluğunu Claude yardımıyla yazdım. Projeyi
Google Colab'da çalıştırıp test ettim. Test değerlerini Claude önerdi:

- Sıcaklık 50, devir 1400, akım 10: NORMAL (hata 0.0026)
- Sıcaklığı 80 yaptım: ANOMALİ (hata 3.0541)
- Devri 1050, akımı 14 yaptım: ANOMALİ (hata 1.0911)

Eşik değeri 0.0495. Üçüncü testte değerler tek tek normal aralıktaydı ama
birbiriyle uyumsuz olduğu için sistem yine anomali dedi.

Karşılaştığım sorun: Colab'da scikit-learn sürümü farklı olduğu için
InconsistentVersionWarning uyarısı çıktı, ama tahminler çalıştı.
