# Sekiz ders notundan deney planına

Bu harita, notlarda açıklanan **kavramları** ve kodla **ölçülen bulguları** ayırır. PDF sayfası PDF görüntüleyicisinin numarasıdır; taranmış ADALINE–MADALINE notundaki el yazısı numaraları farklıdır. Farklı veri setinde farklı hedefleri olan sonuçlar tek bir başarı sıralaması değildir.

| Kaynak | Dersin ana konusu | Projedeki karşılığı |
|---|---|---|
| `ders1.pdf` | Yapay zekâya giriş; uzman sistemler (s. 5–7), bulanık mantık (s. 8–13), sinir ağları, genetik algoritma (s. 20–26) | Kural tabanı ve çıkarım izi, Sugeno kontrol, eşit bütçeli genetik arama; sinir ağı ayrı deney. |
| `ders1_1.pdf` | Yapay zekânın gelişimi, öğrenme türleri ve model seçimi; mimari, hiperparametreler ve hesaplama (s. 28–30) | Klasik modeller ve MLP; veri ayrımı, genelleme, model kapasitesi. CNN/RNN/Transformer, donanım ve tarih burada bağlamdır; benchmark değildir. |
| `ders2.pdf` | Makine öğrenmesi ve öğrenme türleri; kümeleme/K-means (s. 22–29); Hebb, delta, Hopfield ve Kohonen (s. 39–44); aşırı eğitim (s. 45) | K-means, sinir ağı öğrenme örnekleri ve ek Hebb–Hopfield/SOM deneyleri. K-means sınıf etiketi ile eğitilmez; SOM kazanan nöronun komşularını da günceller. |
| `Ders04.pdf` | Önsel ve koşullu olasılık, Bayes teoremi, Naive Bayes | Küçük hesap örneği ve denetimli sınıflandırma. Bayes teoremi bağımsızlık gerektirmez; Naive Bayes girdilerin **sınıfa koşullu** bağımsızlığını varsayar. |
| `ders4_regresyon.pdf` | Sayısal hedef, en küçük kareler, artıklar, basit ve çoklu doğrusal regresyon | Mevcut Diabetes karşılaştırması ve aynı ailedeki ek deneyler. Çoklu regresyon çok girdi kullanır; çok katmanlı ağ anlamına gelmez. |
| `ders5_regresyon_Devam.pdf` | Polinom özellikler, derece seçimi, çapraz doğrulama, eksik/aşırı öğrenme, bias–variance | Polinom derecesi ve genelleme. Derece eğitimin içindeki doğrulama ile seçilir; ayrılmış test derece seçmek için kullanılmaz. |
| `ders6_random_forest.pdf` | Karar ağacı, bootstrap, rastgele özellik seçimi, Gini, OOB; çoğunluk oyu ve ortalama | Karar ağacı ve orman karşılaştırması. OOB yalnız eğitimde ağaca seçilmeyen satırlara dayanır; bağımsız test ile aynı şey değildir. |
| `ADALİNE-MADALİNE.pdf` | Tek uyarlanabilir doğrusal eleman ve çoklu eleman ağı; ağırlık ve eşik güncellemesi | ADALINE/MADALINE eğitim ve tanı örnekleri. Standart LMS ile eşiklenmiş sınıflandırma hatasına göre güncelleme aynı değildir; varyant belirtilir. |

## Yardımcı deneyler: yöntem ve tekrar

```bash
python foundations.py --self-test
python foundations.py > sonuclar.json
```

Python 3.11+ ve standart kütüphane yeterli; ağ bağlantısı, ek paket veya gerçek cihaz yok. Bütün problem girdileri kodda belirtilmiştir. Bunlar yöntem mantığını doğrulamak için küçük ve tekrarlanabilir örneklerdir.

### 1. Uzman sistem ve bulanık kontrol: aynı problem, farklı çıkış

Uzman sistem, sıcaklık/yük/sensör durumu olgularını öncelikli bir kural listesine göre işler. İlk eşleşen kuralın kimliği sonuçla birlikte döner; örnekte geçersiz sensör bütün kurallardan önce gelir. Bu bir öğrenme modeli değildir. Bulanık modelde sıcaklığın “sıcak”, yükün “yoğun” üyeliği parçalı doğrusal bir fonksiyonla 0–1 aralığına eşlenir; tümleyicileri diğer terimleri verir. Dört kuralda üyelikler çarpılır; 20, 50, 75 ve 100 sabit sonuçların ağırlıklı ortalaması alınır (sıfırıncı derece Sugeno).

| Sıcaklık (°C) | Yük (%) | Uzman karar | Bulanık komut (%) |
|---:|---:|---|---:|
| 45 | 35 | normal | 20,00 |
| 65 | 35 | hızlandır | 47,50 |
| 64 | 75 | hızlandır | 68,23 |
| 85 | 85 | durdur | 100,00 |
| 86 | 85, arızalı sensör | incele | uygulanmaz |

Sonuçlar eşik davranışını ve yumuşak üyeliği görünür kılar. Bulanık komut yüzdesi **başarım yüzdesi değildir**; farklı çıkışlar nedeniyle yöntemler arasında doğruluk kıyası kurulmaz. Gerçek güvenlik kontrolünde durdurma emri simüle edilen fan komutuna bırakılmaz.

### 2. Genetik algoritma ve rastgele arama

12 nesneli 0/1 sırt çantası, kapasite 22. Kromozom nesnelerin seçilme bitleridir. Geçerli çözüm değeri toplam fayda; aşımlı çözüm negatif ağırlıkla puanlanır. Kesin referans 4.096 vektör enumerasyonu ile **47**. İki arama da tohum 0–49 ve tohum başına 108 uygunluk değerlendirmesi kullanır; tekrar ziyaretler bütçeye dahildir. GA: 12 birey, sekiz yeni nesil, üçlü turnuva, tek noktalı çaprazlama, bit başına 1/12 mutasyon, bir elit.

| Arama | Optimum bulma | Ortalama koşu en iyisi |
|---|---:|---:|
| Genetik | 6/50 (%12,0) | 44,22 |
| Rastgele | 6/50 (%12,0) | 44,06 |

Optimum oranının paydası **seed sayısıdır**. Ortalamadaki 0,16 puan fark, tek sentetik örnekte ve bu bütçede genel üstünlük göstermez. Tam tarama, limitli aramalar arasında bir yarışmacı değil, bağımsız doğrulama olarak kullanıldı.

### 3. Hebb ağırlıkları ve Hopfield çağrışımlı bellek

İki sekiz bileşenli bipolar desenden simetrik dış-çarpım toplamı alınır; öz-bağlantılar sıfırdır. Gürültülü sorgu, belirli sayıda bitin terslenmesidir. Nöronlar sabit sırayla asenkron güncellenir; net girdi sıfırsa durum korunur. Başarı, son vektörün **başlatılan özgün kalıba** tam eşitliğidir. Tüm bozulma kombinasyonları denenir, herhangi bir örnek çekme yoktur.

| Terslenen bit | Tam geri çağırma |
|---:|---:|
| 0 | 2/2 (%100) |
| 1 | 16/16 (%100) |
| 2 | 44/56 (%78,57) |
| 3 | 48/112 (%42,86) |

Ek kontrol: tüm 256 başlangıç durumu için taramalar arasında enerji `E = -sum(i>j, w_ij s_i s_j)` artmadı. Enerjinin artmaması doğru desen garantisi değildir; çekim havzaları, yanlış kararlı durumlar ve güncelleme sırası sonucu etkileyebilir. İki desen sonucu ağ kapasitesi tahmini değildir.

### 4. Kohonen haritası: nicemleme ve topoloji

İki boyutlu sentetik, yaklaşık doğrusal ve gürültülü 180 nokta; 120 eğitim ve 60 ayrı test. Altı nöron çizgi üzerinde konumlanır. Kazanan en küçük Öklid uzaklığıyla bulunur. Kazananın ve komşularının ağırlıkları örneğe yaklaşır; komşuluk genişliği ve öğrenme hızı zamanla azalır. Aynı başlangıç/test noktaları üzerinde eğitim öncesi ve sonrası karşılaştırılır.

| Durum | Ortalama Öklid nicemleme hatası | Topografik hata |
|---|---:|---:|
| Başlangıç | 0,10904 | 44/60 (%73,33) |
| Eğitim sonrası | 0,06767 | 0/60 (%0) |

Topografik hata, en iyi iki nöronun çizgide komşu olmadığı test örneklerinin oranıdır; “sınıflandırma hatası” değildir. Finansal, klinik veya gerçek üretim iddiası yoktur. Tek tohum ve kolay sentetik şekil, daha karmaşık topolojilere genellenemez.

## Ölçülerin doğru okunması

- **Sınıflandırma doğruluğu** doğru tahmin/toplam test örneğidir; dengesiz sınıflarda makro F1 ve karışıklık matrisi ayrıca gerekir.
- **Regresyon RMSE/MAE** hedefin birimini taşır; R² doğruluk yüzdesi değildir. RMSE değişimi bir başlangıç modeline göre göreli hata değişimi olarak verilebilir.
- **Kümeleme silhouette/ARI** yüzde doğruluk değildir; küme numaraları keyfîdir. Etiket kullanılırsa yalnız sonradan dış değerlendirme için kullanılır.
- **Kapsam**: Eğitim türlerinin, klasik yapay zekâ yaklaşımlarının ve mimari seçeneklerin kavramsal karşılaştırması deney sonucu diye sunulmaz. Kaynak notlardan alınan örnekler yerine burada bağımsız küçük girdiler ve açık deney kuralları kullanıldı.
