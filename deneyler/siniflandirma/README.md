# Bayes ve Random Forest: iki veri setinde sınıflandırma

**Araştırma sorusu:** Aynı örnekler üzerinde, ekip (Random Forest), tek ağaç ve Gaussian Naive Bayes modelleri, yalnız çoğunluk sınıfını seçen bir modele göre ne kadar iyileşiyor? Aralarındaki sıralama iki veri setinde aynı mı? Bu bölüm bir sınıflandırma deneyidir; doğrusal regresyon deneyinin sayısal hedefi ve hata ölçütleri bu bölümle karşılaştırılmaz.

![Iris ve penguen test sonuçları](results/classification.svg)

## Olasılık, koşullu olasılık ve Bayes

Bir olayın olasılığı 0 ile 1 arasındadır. \(P(A\mid B)\), \(B\) gerçekleştiği bilinirken \(A\)'nın olasılığıdır. \(P(B)>0\) iken \(P(A\mid B)=P(A\cap B)/P(B)\). Bayes kuralında ise \(P(A\mid B)=P(B\mid A) P(A)/P(B)\). Kural A ve B'nin bağımsız olmasını gerektirmez. Bağımsızlık varsa \(P(A\mid B)=P(A)\) olur.

**Elle hesaplanan örnek:** A kavanozunda 3 mavi ve 4 sarı, B'de 5 mavi ve 2 sarı top var. Kavanozlar eşit olasılıkla seçiliyor. Önsel \(P(A)=1/2\), olabilirlik \(P(M\mid A)=3/7\) ve \(P(M\mid B)=5/7\). Toplam olasılık \(P(M)=(1/2)(3/7)+(1/2)(5/7)=4/7\), yani yaklaşık **%57,14**. Çekilen top mavi ise \(P(A\mid M)=3/8=\%37{,}5\) ve \(P(B\mid M)=5/8=\%62{,}5\). İlk iki olasılık hangi kavanozun seçildiği bilindiğinde mavi gelmesini; son ikisi mavi geldiği bilindiğinde hangi kavanozun seçildiğini anlatır. Kod, sonsal olasılıkları da doğrular.

**Gaussian Naive Bayes:** Her sınıfın önsel olasılığı ve her sayısal özelliğin sınıf içi ortalaması/varyansı yalnız eğitim verisinden öğrenilir. Özelliklerin **sınıf verildiğinde** bağımsız olduğu varsayılır; genel olarak bağımsız olmaları şart değildir. Her sınıf için log-önsel ve özelliklerin sınıfa bağlı Gaussian log-yoğunlukları toplanır, en büyük skorlu sınıf seçilir. Yoğunluk bir kategorinin doğrudan olasılığı değildir. Birbiriyle ilişkili özellikler olduğunda model aynı bilgiyi iki kez sayabilir; yüksek doğruluk olasılıkların kalibre olduğunu göstermez.

## Karar ağacı, Gini ve topluluk

Karar ağacı bir özellik ve eşik ile örnekleri ikiye ayırır; yaprak, sınıf dağılımı verir. Gini safsızlığı \(1-\sum_k p_k^2\)'dir. Örnek olarak %80/%20 sınıf dağılımında \(1-0{,}8^2-0{,}2^2=0{,}32\). Bir bölmede çocuk düğümlerin safsızlığı örnek sayılarına göre ağırlıklandırılır. Amaç ebeveyne göre safsızlığı en fazla azaltan aday bölmeyi bulmaktır.

Random Forest 100 ağacı, eğitim verisinden geri koymalı çekilmiş bootstrap örnekleriyle eğitir; her düğümde aday özellikler için karekök büyüklüğünde rastgele bir alt küme kullanır. Böylece ağaçları çeşitlendirmeye çalışır. Sınıflandırmaya ilişkin “çoğunluk oyu” sezgisinin aksine, burada kullanılan scikit-learn uygulaması ağaçların **sınıf olasılıklarının ortalamasını** alır ve en yüksek ortalamayı seçer. Out-of-bag (OOB), bir eğitim örneğini ilgili ağacın bootstrap örneğine girmediği ağaçlarla değerlendirir. Bu, ayrı test kümesi değildir. Random Forest regresyonda da kullanılabilir; bu deneyde yalnız sınıflandırma yapıldı.

## Protokol

- Iris: **150 örnek, 4 özellik, 3 tür**. Palmer Penguins: **342 örnek, 4 ölçüm, 3 tür**. Iris scikit-learn ile gelir; penguen CSV’si [depoda](data/penguins.csv), ek indirme gerekmez. Dört ölçümü eksik iki satır dışarıda kaldı. Ada, cinsiyet ve yıl modele verilmedi.
- Örneklerin %25'i hedefe göre tabakalandırılarak ayrıldı (tohum 42). Iris'te **112 eğitim / 38 test**, penguenlerde **256 eğitim / 86 test** örneği kullanıldı. Bütün modeller aynı satırları gördü.
- Her model için eğitim kümesinde aynı **5 kat × 3 tekrar** değerlendirmesi yapıldı. Eğitim/test arası veri örtüşmesi ve çapraz doğrulama katlarının sınırları kodda kontrol edilir. Test verisi model seçimine/ağırlık öğrenimine girmez; bu çalışmada hiperparametre araması yapılmadı.
- Dört karşılaştırıcı: çoğunluk sınıfı, Gaussian NB, Gini ölçütlü tek ağaç ve 100 ağaçlı Random Forest. Kullanılan yöntemler için bu deneyde ölçekleme uygulanmadı.
- Ana ölçütler **doğruluk** (doğru / toplam) ve **makro F1** (her sınıfın kesinlik/duyarlılık harmonik ortalamasının sınıf ağırlıksız ortalaması). Dengeli doğruluk, sınıf duyarlılıklarının ortalamasıdır; tek etiketli bu deneyde makro duyarlılıkla aynı sayı çıkar. Karışıklık matrislerinde satırlar gerçek, sütunlar tahmin sınıfıdır. CV ortalaması eğitim bölümündeki 15 katın ortalamasıdır; standard sapma model kararlılığına ilişkin betimleyici bilgi verir, %95 güven aralığı değildir.

## Sonuçlar

| Veri | Model | Doğru/test | Test doğruluğu | Test makro F1 | CV doğruluk ort. |
|---|---|---:|---:|---:|---:|
| Iris | Çoğunluk | 12/38 | %31,58 | %16,00 | %33,91 |
| Iris | Gaussian NB | 35/38 | %92,11 | %92,30 | %96,76 |
| Iris | Karar ağacı | 34/38 | %89,47 | %89,68 | %94,39 |
| Iris | Random Forest | 35/38 | %92,11 | %92,30 | %96,17 |
| Penguen | Çoğunluk | 38/86 | %44,19 | %20,43 | %44,14 |
| Penguen | Gaussian NB | 85/86 | %98,84 | %98,56 | %96,09 |
| Penguen | Karar ağacı | 86/86 | %100,00 | %100,00 | %95,44 |
| Penguen | Random Forest | 86/86 | %100,00 | %100,00 | %97,52 |

- Iris'te orman ile Gaussian NB, testte **35/38** ile eşit. Ormanın tek ağaca göre farkı yalnız **1 örnek**, yani **2,63 yüzde puan**. Çoğunluk bazına göre orman **60,53 yüzde puan** ileride; hata oranı göreli olarak **%88,46** azaldı (26 hatadan 3 hataya). Yüzde puanı farkı ve göreli azalma aynı sayı değildir.
- Penguenlerde ağaç ve orman **86/86**, Gaussian NB **85/86**. Aralarındaki test farkı **1,16 yüzde puan**, yani bir örnek. Ormanın OOB doğruluğu Iris’te **%95,54**, penguenlerde **%97,27**; bu ayrı test doğruluğu değildir. [Gerçek penguen ölçümü #296](../../docs/veri-setleri.md#3-palmer-penguins-vücut-ölçümlerinden-tür-tahmini) Bayes ile ağaçların hangi noktada ayrıldığını gösterir.
- Tek ağaç eğitimde her iki sette **%100** doğruydu, fakat testte daha düşük kaldı. Bu desen kapasite ve genelleme farkıyla uyumludur; mekanizmayı veya aşırı öğrenmeyi tek başına kesin olarak kanıtlamaz.
- Bu sonucun kapsamı iki küçük öğretim veri seti ve tek tutulmuş test ayrımıdır. Penguenlerdeki %100, yeni örneklerde sıfır hata garantisi değildir. Test aynı veri koleksiyonundan rastgele ayrıldı; yeni bir ada veya yıl ayrı tutulup denenmedi. Modellerin genel üstünlüğü, anlamlı üstünlük, olasılık kalibrasyonu veya başka veri setlerinde çalışma iddia edilmez. Sınıflar düzgün temsil edilen küçük veri setleridir; gerçek hayattaki dağılım kayması ve ağır dengesizlik bu deneyde sınanmadı.

## Çalıştırma ve çıktıların izini sürme

Bu klasörde, kök projenin bağımlılıkları kurulduktan sonra:

```bash
python run_classification.py --check-only
python run_classification.py --out results
```

| Dosya | İçerik |
|---|---|
| [scores.csv](results/scores.csv) | Test ve eğitim ölçütleri, CV ve OOB |
| [fold_scores.csv](results/fold_scores.csv) | 120 ayrı CV kat/model ölçümü |
| [predictions.csv](results/predictions.csv) | Satır kimliği, gerçek ve tahmin sınıfı |
| [results.json](results/results.json) | Bölme indeksleri, sınıf sırası, karışıklık matrisleri, Bayes örneği ve sürüm |
| [classification.svg](results/classification.svg) | Test doğruluğu ve F1, ölçümlerden otomatik üretilir |

Ders eşlemesi: **Ders04.pdf** (olasılık, Bayes ve Naive Bayes) ile **ders6_random_forest.pdf** (ağaç/orman, bagging, örnekleme ve Gini). Bu notların PDF'leri depoya kopyalanmaz.
