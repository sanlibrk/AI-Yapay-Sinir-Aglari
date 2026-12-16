# Yapay Sinir Ağları: deney dosyaları

Bu ek çalışma sekiz ders notundaki yöntemleri birbirine karıştırmadan uygular. Ana regresyon ödevi, kodu, Colab defteri ve raporu yerinde durur. Yeni deneylerin her biri kendi verisi, başarı ölçütü ve sınırıyla değerlendirilir.

| Çalışma | Bilimsel soru | Ölçülen sonuç | Dosyalar |
|---|---|---|---|
| Doğrusal ve polinom regresyon | BMI yerine 10 özellik veya daha esnek bir denklem ne kazandırıyor? | 89 test kaydında 63,73 → 53,85 RMSE: %15,50 azalma. Eğitim içi CV BMI için derece 1’i seçti. | [Kod](regresyon/experiment.py), [ham sonuçlar](regresyon/sonuclar.json), [yöntem](regresyon/README.md) |
| Bayes, karar ağacı ve orman | Aynı ayrımda model aileleri nasıl değişiyor? | Iris’te NB ve orman 35/38 (%92,11); Penguenlerde ağaç ve orman 86/86 (%100), NB 85/86 (%98,84). | [Yöntem](siniflandirma/README.md), [ölçümler](siniflandirma/results/scores.csv), [grafik](siniflandirma/results/classification.svg) |
| K-means ve Ward | Etiket olmadan kaç küme ayrışıyor? | Iris’te silüet k=2’yi seçti (0,582); kümeler 100/150 (%66,67) ve 50/150 (%33,33) örnek; bu oranlar küme payıdır. | [Kod](kumeleme/experiment.py), [yöntem](kumeleme/README.md), [grafik](kumeleme/sonuclar/kumeleme.png) |
| ADALINE, MADALINE ve MLP | Tek elemanın sınırı ve ağın gerçek bir test üzerindeki performansı nedir? | AND ve MADALINE XOR doğruluk tabloları 4/4 (%100). Digits testinde MLP 433/450 (%96,22), lojistik 440/450 (%97,78). | [Yöntem](sinir_aglari/README.md), [sonuçlar](sinir_aglari/neural-results.json) |
| Yapay zekâ temelleri | Kural, bulanıklık, arama ve çağrışımlı bellek hangi çıktıyı verir? | GA ve rastgele arama eşit bütçeyle %12 optimum. Hopfield iki bit bozulmada %78,57 geri çağırma. | [Sekiz PDF kapsam haritası, yöntem ve sınırlar](temeller/README.md), [ham sonuçlar](temeller/sonuclar.json) |

[Veri setleri ve gerçek kayıtlar](../docs/veri-setleri.md) · [Iris etkileşimli gösterim ve hareketli önizleme](../README.md#iris-canli)

## Akademik rapor ve sunumlar

[**Akademik Rapor PDF**](rapor/Akademik_Rapor.pdf): araştırma soruları, hipotezlerin sınırı, deney protokolleri, ham ve yüzdelik sonuçlar, tekrar adımları ve sekiz PDF kapsamı. Rapor sunumlardan ayrı yayımlanır.


1. [Doğrusal ve polinom regresyon](sunumlar/01_Dogrusal_ve_Polinom_Regresyon.pdf)
2. [Bayes, karar ağacı ve Random Forest](sunumlar/02_Bayes_Karar_Agaci_Random_Forest.pdf)
3. [K-means ve kümeleme](sunumlar/03_KMeans_ve_Kumeleme.pdf)
4. [Sinir ağları ve yapay zekâ temelleri](sunumlar/04_Sinir_Aglari_ve_YZ_Temelleri.pdf)

Her sunum yöntemi, sonuçları ve sonuçların sınırlarını ayrı slaytlarda gösterir. Sunumları düzenlemek için [içeriği](sunumlar/icerik.py) değiştirip `python deneyler/sunumlar/icerik.py` ve ardından `python deneyler/sunumlar/uret.py` çalıştırın. PDF üretimi için `reportlab`, Fraunces Bold ve IBM Plex Sans Regular/Bold gerekir. `--fonts`, `fraunces/` ve `ibm-plex-sans/` alt klasörlerini içeren yazı tipi kökünü seçer. Etkileşimli Iris ve GIF: `python deneyler/sunumlar/canli/uret.py`. Digits test kanıtı: `python deneyler/sunumlar/veri_kaniti.py`.

## Baştan çalıştırma

Python 3.11+ ve depo kökünde bir terminal:

```bash
python -m pip install -r requirements.txt
python deneyler/dogrula.py
```

Doğrulayıcı beş deney CLI’ını geçici klasörlerde çalıştırır. Kayıtlı JSON/CSV sonuçlarını yeniden hesaplanan çıktıyla karşılaştırır; kayıtlı dosyaların üzerine yazmaz. Girdiler scikit-learn’a gömülü öğretim verileri veya kodda tanımlanan sentetik örneklerdir. Kurulumdan sonra veri indirme veya API anahtarı gerekmez. Bulgular sabit tohumlu olup başka veri ve koşullara otomatik genellenmez. Yüzde puan, iki oranın farkı; göreli yüzde değişim ise farkın başlangıç değerine bölümüdür.

## Sonuçları okuma

- **RMSE / MAE:** Hedef puanın biriminde hata; düşük değer daha iyi. R² doğruluk yüzdesi değildir.
- **Doğruluk / makro F1:** İlki doğru tahminlerin payı, ikincisi sınıf bazlı F1 ortalamasıdır. Doğruluğun yanında ham sayı da bulunur.
- **Silüet / ARI / NMI:** Farklı kümeleme niteliklerini ölçer; “yüzde doğru sınıf” olarak okunmaz.
- **Kural, XOR, bellek ve genetik arama:** Deneylerin yüzdeleri fan komutu, doğruluk tablosu, geri çağırma veya optimum bulunan koşu payı gibi farklı şeyleri ifade eder. Klinik, endüstriyel veya genel üstünlük iddiası yoktur.

CNN/RNN/Transformer mimarileri, tarihçe ve donanım notları kapsam haritasında kavramsal başlıklardır. Bu rapor onları eğitilmiş veya ölçülmüş modeller olarak sunmaz.
