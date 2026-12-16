# Veri setleri: Bir satır neyi temsil ediyor?

Dört veri seti **scikit-learn ile yerel olarak** gelir; ayrıca indirilmez. Bu dört veri gerçek gözlemlerden oluşturulmuş, küçük öğretim/kıyaslama veri setleridir. [Sentetik temeller](../deneyler/temeller/README.md) aynı tür kanıt değildir. Satır kimlikleri **0 tabanlı veri seti indeksidir**; kimlik numarası, etiket ya da model girdisi değildir.

| Veri seti | Bir örnek | Boyut | Deneyde görev | Eğitim / test |
|---|---|---:|---|---:|
| [Diabetes](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html) | Bir katılımcının başlangıç ölçümleri | 442 × 10 | Bir yıl sonraki sayısal ilerleme puanını tahmin | 353 / 89 |
| [Iris](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html) | Bir iris çiçeğinin dört ölçümü | 150 × 4 | Tür sınıflandırması; ayrı deneyde etiketsiz gruplama | 112 / 38; kümelemede 150/150 analiz |
| [Wine](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html) | Bir şarap örneğinin kimyasal analizi | 178 × 13 | Üç kaynak sınıfından birini tahmin | 133 / 45 |
| [Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) | Tek bir el yazısı rakamın 8×8 görüntüsü | 1.797 × 64 | Görüntüyü 0–9 sınıflarından birine ata | 1.347 / 450 |

## 1. Diabetes: Sağlık verisinde sayısal tahmin

**Girdiler:** Yaş, cinsiyet kodu, BMI, ortalama kan basıncı ve altı serum ölçümü vardır. `s1` toplam serum kolesterolü, `s2` LDL, `s3` HDL, `s4` toplam kolesterol/HDL, `s5` kaynak açıklamasında olası log-trigliserit, `s6` kan şekeri ölçümüdür. `sex` alanı sayısal bir koddur; burada kodların anlamı varsayılmaz. **Hedef:** bir yıl sonraki hastalık ilerleme puanı. Yükleyicinin `scaled=False` seçeneği orijinal girdi ölçeğini korur. Gözlenen hedef aralığı 25–346'dır; bu, hedefin tanı eşiği veya kuramsal aralığı değildir. [Veri sözlüğü ve orijinal kaynak](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset)

**Gerçek test örneği #0:** Yaş 59, BMI 32,1, ortalama kan basıncı 101. Puan 151; yalnız BMI alan model 213,61, on alanlı model 210,74 tahmin etti. İki model de bu satırda fazla tahmin ediyor. Artık `gerçek − tahmin` tanımıyla sırasıyla −62,61 ve −59,74. Buna rağmen *tüm 89 test kaydı* üzerinden çoklu modelin RMSE'si 63,73'ten 53,85'e iniyor (yaklaşık **%15,50 göreli azalma**). Tek satır bulgusu ile set genelindeki sonuç farklı sorulara cevap verir. [Ham veri](../diabetes_veri_seti.csv) · [Test satırları](../test_tahminleri.csv) · [Ölçütler](../sonuclar.csv)

**Gerçek dünyaya aktarım:** Düzenli takipte geçmiş ölçümlerden sayısal bir takip göstergesinin öngörülmesi, bu problem biçiminde kurulabilir. Buradaki çalışma tıbbi teşhis, tedavi seçimi ya da klinik karar modeli değildir. Yeni merkez, dönem ve alt gruplarda hata; kalibrasyon ve sonuçtan etkilenen gruplar ayrıca değerlendirilmeden kullanılamaz.

## 2. Iris: Bir veriyle iki ayrı araştırma sorusu

**Girdiler:** Çanak yaprağı uzunluk/genişliği ve taç yaprağı uzunluk/genişliği (cm). **Gerçek türler:** Setosa, Versicolor, Virginica; her biri 50 örnek (%33,33).

- **Denetimli soru:** Türü bilinen 112 örnekten öğrenip ayrılmış 38 çiçeği sınıflandırabilir miyiz? Satır #134 gerçek Virginica; 6,1 / 2,6 / 5,6 / 1,4 cm girdileriyle orman Versicolor dedi. Bu, benzer türler arasındaki gerçek bir test hatasıdır. [Test tahminleri](../deneyler/siniflandirma/results/predictions.csv)
- **Denetimsiz soru:** Türleri modele vermeden biçimsel gruplar keşfedebilir miyiz? Dört özellik standartlaştırılır ve 150 öğede iç ölçütle küme sayısı seçilir. Satır #7 (5,0 / 3,4 / 1,5 / 0,2 cm), bu koşuda K-means küme ID 1'de. ID 1 **“Setosa” demek değildir**; köken etiketi ancak sonradan kıyaslanır. Silhouette en iyi `k=2` seçer; veri üç etiket taşıdığı hâlde bu farklı hedefler bir çelişki oluşturmaz. K-means kümeleri 100/150 (%66,67) ve 50/150 (%33,33) gözlem içerir. [Satır-küme eşlemesi](../deneyler/kumeleme/sonuclar/ornek_kumeleri.csv) · [K taraması](../deneyler/kumeleme/sonuclar/k_taramasi.csv)

**Gerçek dünyaya aktarım:** Önceden etiketli ölçümlerle yeni örneğe tür öneren bir botanik aracı ile etiketsiz ölçümleri gruplandırıp araştırmacıya inceleme seti hazırlayan araç farklı ürünlerdir. İkisi de yeni saha koşulları, türler, ölçüm cihazları ve gerçek dağılım değişikliklerine karşı ilave doğrulama gerektirir.

## 3. Wine: Kimyasal profil ile çok sınıflı tanıma

**Girdiler:** Alkol, malik asit, kül, kül alkalinitesi, magnezyum, toplam fenoller, flavonoidler, flavonoid dışı fenoller, proantosiyaninler, renk yoğunluğu, renk tonu, OD280/OD315 optik oranı ve prolin. **Hedef:** Aynı bölgeden üç farklı üzüm çeşidiyle ilişkili kaynak sınıfı; tadım notu, marka veya “kalite puanı” değil. Sınıf dağılımı 59/178 (%33,15), 71/178 (%39,89), 48/178 (%26,97). [Köken ve ölçüm açıklaması](https://scikit-learn.org/stable/datasets/toy_dataset.html#wine-recognition-dataset)

**Gerçek test örneği #7:** Alkol alanı 14,06; malik asit 2,15; magnezyum 121; prolin 1.295. Gerçeği `class_0`. Çoğunluk tahmini `class_1` diyerek yanılıyor; Naive Bayes, karar ağacı ve orman bu satırda doğru. Toplam 45 test örneğinde ormanın %100 alması, kaynağı bilinmeyen bütün numunelerde veya başka laboratuvarlarda hatasızlık garantisi değildir. [Gerçek/test tahmin tablosu](../deneyler/siniflandirma/results/predictions.csv) · [Genel ölçüler](../deneyler/siniflandirma/results/scores.csv)

**Gerçek dünyaya aktarım:** Kimyasal cihaz çıktılarından üretim partilerindeki sapmaları incelemek, olası kaynak uyuşmazlıklarını laboratuvar uzmanına işaretlemek için benzer kurulum uygulanabilir. Sınıf etiketlerinin kalitesi, laboratuvar kalibrasyonu, bölgeler ve yıllar arası farklar hesaba katılmalıdır.

## 4. Digits: Bir görüntü nasıl sayısal girdiye dönüşür?

**Girdi** 8 satır, 8 sütun, her pikselde 0–16 yoğunluk; model bunu 64 sayılık dizi olarak alır. **Hedef** elle yazılan tek rakam: 0–9. Sırasıyla sınıf sayıları: 178, 182, 177, 183, 181, 182, 181, 179, 174, 180. Digits, MNIST'in 28×28 verisi değildir. [Görüntülerin kökeni ve tanımı](https://scikit-learn.org/stable/datasets/toy_dataset.html#optical-recognition-of-handwritten-digits-dataset)

**Gerçek test örneği #4:** Etiket 4. İlk dört satır aşağıda; tam matrisi yükleme koduyla alabilirsin:

```text
0 0 0  1 11 0 0 0
0 0 0  7  8 0 0 0
0 0 1 13  6 2 2 0
0 0 7 15  0 9 8 0
```

**Ne ölçüldü?** Aynı 450 test kaydında lojistik regresyon 440/450 (**%97,78**), tek gizli katmanlı MLP 433/450 (**%96,22**). Bu karşılaştırmada karmaşık modelin mutlaka daha iyi olmadığı görülüyor. Kod, testin tek tek tahminlerini değil toplu ölçüleri ve karışıklık matrisini kaydeder. [Sinir ağı deney kodu](../deneyler/sinir_aglari/neural_experiments.py) · [Test ölçüleri](../deneyler/sinir_aglari/neural-results.json)

**Gerçek dünyaya aktarım:** Taratılmış formda tek rakamlı alanın okunması (OCR) benzer bir iş akışıdır. Gerçek uygulamada önce alanı ayırma, eğiklik ve aydınlatma düzeltmesi, boş/okunaksız kayıt seçeneği ve güveni düşük sonuçlarda insan kontrolü gerekir. Proje bunları ölçmez veya sağlamaz.

## 5. Örnekleri aynı satır kimlikleriyle yeniden aç

Aşağıdaki kod, kurulumu yapılmış proje ortamında çalışır. Kullanılan indeksler yükleyiciden dönen sıra numarasıdır. Ayırma doğrulaması, regresyonun %20 test ve sınıflandırmanın tabakalı %25 test protokolünü yeniden kurar. Kümeleme için ayrı eğitim/test doğrulaması değildir.

```python
from sklearn.datasets import load_diabetes, load_iris, load_wine, load_digits
from sklearn.model_selection import train_test_split

cases = [
    ("Diabetes", load_diabetes(scaled=False), 0, 0.20),
    ("Iris", load_iris(), 134, 0.25),
    ("Wine", load_wine(), 7, 0.25),
    ("Digits", load_digits(), 4, 0.25),
]
for name, data, row, ratio in cases:
    stratify = None if name == "Diabetes" else data.target
    train, test = train_test_split(
        list(range(len(data.target))),
        test_size=ratio, random_state=42, stratify=stratify
    )
    assert row in test
    target = data.target[row]
    if name in {"Iris", "Wine"}:
        target = data.target_names[target]
    features = (data.images[row].astype(int) if name == "Digits"
                else dict(zip(data.feature_names, data.data[row])))
    print(f"{name} #{row}: hedef={target}; eğitim={len(train)}, test={len(test)}")
    print(features)
```

## 6. Küçük laboratuvar deneyleri ile gerçek gözlemleri karıştırmamak

| Çalışma | Girdi kaynağı | Sonucun sınırı |
|---|---|---|
| ADALINE/MADALINE | İki bipolar girdinin 4 olası birleşimi, AND/XOR hedefi | Karar yapısını gösterir; 4/4 sonucu yeni örnek genellemesi değildir. |
| Hebb/Hopfield | İki tasarlanmış bipolar desen ve önceden belirtilen gürültüler | Geri çağırma yüzdesi, bu desenlerde denenmiş terslemelerin oranıdır. |
| Kohonen SOM | 180 sentetik gürültülü nokta; 120 eğitim + 60 ayrı test | Nicemleme/topografik hata bu benzetimde desteklenir; başka topolojilere genellenmez. |
| Uzman sistem/Sugeno | Örnek sıcaklık, yük ve sensör kuralları | Eylem/komut üretilir. Fan komutu yüzdesi doğruluk değildir. |
| Genetik algoritma | 12 nesneli tasarlanmış sırt çantası; kesin optimumla kıyas | 50 tohumdaki başarı oranı yalnız bu örnek ve bütçe içindir. |

**Doğru payda:** Sınıflandırma doğruluğu doğru/test adedidir; makro F1 her sınıfa eşit ağırlık verir; regresyon hata değişimi bir referans modelle göreli farktır; küme yüzdesi gözlem payıdır. R², silhouette ve ARI'yi yüzde doğruluk diye sunma.
