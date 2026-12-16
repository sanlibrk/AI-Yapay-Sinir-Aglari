# Yapay Sinir Ağları ve Makine Öğrenmesi

**Ders projesi · Burak Şanlı**

Sekiz ders notunu temel alan, beş deney grubu: regresyon, sınıflandırma, kümeleme, sinir ağları ve yapay zekâ temelleri. Her bölümde araştırma sorusu, yöntem, kod, ham ölçüm ve sonucun neyi gösterdiği birlikte bulunur.

**[Akademik Rapor (PDF)](deneyler/rapor/Akademik_Rapor.pdf)** · **[Dört sunum (PDF)](#sunumlar)** · **[Çalıştır ve doğrula](#calistir-ve-dogrula)**

## Önce veri: Ne kullandık?

| Gerçek veri | Boyut ve hedef | Projede nasıl işlendi? |
|---|---|---|
| **Diabetes** | 442 kişi, 10 başlangıç ölçümü, bir yıl sonraki ilerleme puanı | 353 eğitim + 89 test; BMI ve 10 özellikli modeller aynı testte kıyaslandı. [Gerçek kayıt ve kaynak](docs/veri-setleri.md) |
| **Iris** | 150 çiçek, 4 santimetre ölçümü, 3 tür | Bayes ve ağaçlar tür tahmin etti. K-means ve Ward tür etiketini görmeden grupladı. [Gerçek ölçümler](docs/veri-setleri.md) |
| **Palmer Penguins** | 342 kullanılabilir gözlem, 4 vücut ölçümü, 3 tür | Gaussian NB, tek ağaç ve orman aynı 86 test örneğinde karşılaştırıldı. [Gerçek saha kaydı](docs/veri-setleri.md#3-palmer-penguins-vücut-ölçümlerinden-tür-tahmini) |
| **Digits** | 1.797 el yazısı görüntüsü, 8 × 8 piksel, 10 rakam sınıfı | Lojistik regresyon ve MLP aynı 450 ayrılmış görüntüde değerlendirildi. [Gerçek test örnekleri](deneyler/sunumlar/veri_kaniti.json) |

[**Dört veri setinin kaynakları, sütunları ve gerçek test kayıtları**](docs/veri-setleri.md) · [**Hareketli Iris gösterimi**](#iris-canli)

Bunlar gerçek ölçüm ve görüntülerden derlenen küçük öğretim veri setleridir. AND/XOR, kural/fan, sırt çantası, Hopfield ve SOM bölümleri ise sentetik ya da kontrollü örnektir.

<a name="iris-canli"></a>

### K-means, ölçümlerden kümeye nasıl gidiyor?

![Gerçek Iris örneklerinde küme merkezleri ve atamaların beş tur boyunca değişimi](deneyler/sunumlar/canli/iris-kmeans.gif)

[Adım adım etkileşimli HTML’i indir](https://raw.githubusercontent.com/sanlibrk/AI-Yapay-Sinir-Aglari/main/deneyler/sunumlar/canli/iris-kmeans.html) ve tarayıcıda aç. İki veya üç küme seçebilir, gerçek ölçümleri inceleyebilir ve son turda tür etiketlerini karşılaştırabilirsin. Bu oynatma bir sabit başlangıcı gösterir; 30 başlangıçlı rapor deneyinin yerine geçmez. PCA yalnız görünüm içindir.

## Çalışma dizini

| Bölüm | Doğrudan aç |
|---|---|
| [01 · Doğrusal ve polinom regresyon](#regresyon) | [Yöntem](deneyler/regresyon/README.md) · [Kod](deneyler/regresyon/experiment.py) · [Ölçümler](deneyler/regresyon/sonuclar.json) · [Sunum PDF](deneyler/sunumlar/01_Dogrusal_ve_Polinom_Regresyon.pdf) |
| [02 · Bayes, karar ağacı ve Random Forest](#siniflandirma) | [Yöntem](deneyler/siniflandirma/README.md) · [Kod](deneyler/siniflandirma/run_classification.py) · [Ölçümler](deneyler/siniflandirma/results/scores.csv) · [Sunum PDF](deneyler/sunumlar/02_Bayes_Karar_Agaci_Random_Forest.pdf) |
| [03 · K-means ve Ward kümeleme](#kumeleme) | [Yöntem](deneyler/kumeleme/README.md) · [Kod](deneyler/kumeleme/experiment.py) · [Ölçümler](deneyler/kumeleme/sonuclar/sonuclar.json) · [Sunum PDF](deneyler/sunumlar/03_KMeans_ve_Kumeleme.pdf) |
| [04 · ADALINE, MADALINE ve MLP](#sinir-aglari) | [Yöntem](deneyler/sinir_aglari/README.md) · [Kod](deneyler/sinir_aglari/neural_experiments.py) · [Ölçümler](deneyler/sinir_aglari/neural-results.json) · [Sunum PDF](deneyler/sunumlar/04_Sinir_Aglari_ve_YZ_Temelleri.pdf) |
| [05 · Yapay zekâ temelleri](#yapay-zeka-temelleri) | [Yöntem](deneyler/temeller/README.md) · [Kod](deneyler/temeller/foundations.py) · [Ölçümler](deneyler/temeller/sonuclar.json) · [Sunum PDF](deneyler/sunumlar/04_Sinir_Aglari_ve_YZ_Temelleri.pdf) |

<a name="regresyon"></a>

## 01 · Doğrusal ve polinom regresyon

**Soru:** Tek başına BMI yerine 10 özellik kullanmak veya BMI’ı polinomla genişletmek test hatasını düşürüyor mu? Diabetes verisinde 353 eğitim ve 89 ayrı test örneği kullanıldı. Polinom derecesi yalnız eğitimde beş katlı doğrulamayla seçildi.

| Sonuç | BMI | 10 özellik | Göreli hata azalması |
|---|---:|---:|---:|
| RMSE | 63,73 | 53,85 | **%15,50** |
| MAE | 52,26 | 42,79 | **%18,11** |
| MSE | 4.061,83 | 2.900,19 | **%28,60** |

BMI için en iyi doğrulama sonucu derece 1’den geldi. R², 0,2334’ten 0,4526’ya çıktı; doğruluk yüzdesi değildir.

[Grafikler](regresyon_grafikleri.png) · [Özgün ödevin ayrıntılı anlatımı](docs/ozgun_regresyon_odevi.md) · [Özgün ödevin Colab defteri](https://colab.research.google.com/github/sanlibrk/AI-Yapay-Sinir-Aglari/blob/main/regresyon_odevi.ipynb)

[Ayrıntılı yöntem](deneyler/regresyon/README.md) · [Çalıştırılabilir kod](deneyler/regresyon/experiment.py) · [Ham sonuçlar](deneyler/regresyon/sonuclar.json)

<a name="siniflandirma"></a>

## 02 · Bayes, karar ağacı ve Random Forest

**Soru:** Gaussian Naive Bayes, Gini temelli tek ağaç ve bootstrap kullanan orman, çoğunluk sınıfı tahminini ne kadar geçiyor? Iris ve Palmer Penguins’te modeller aynı tabakalı test ayrımında ölçüldü; 3 × 5 çapraz doğrulama yalnız eğitimde yapıldı.

| Test | Çoğunluk | Gaussian NB | Karar ağacı | Random Forest |
|---|---:|---:|---:|---:|
| Iris | 12/38 (%31,58) | 35/38 (%92,11) | 34/38 (%89,47) | 35/38 (%92,11) |
| Penguen | 38/86 (%44,19) | 85/86 (%98,84) | 86/86 (%100,00) | 86/86 (%100,00) |

Iris’te Bayes ve orman eşit. Penguenlerde ağaç ile orman bu testte eşit; ikisi de Bayes’ten yalnızca bir örnek (**1,16 yüzde puan**) önde. Bu, yeni saha verilerinde hatasızlık garantisi değil. [Karşılaştırma grafiği](deneyler/siniflandirma/results/classification.svg) · [Tekil tahminler](deneyler/siniflandirma/results/predictions.csv)

[Ayrıntılı yöntem](deneyler/siniflandirma/README.md) · [Çalıştırılabilir kod](deneyler/siniflandirma/run_classification.py) · [Ham sonuçlar](deneyler/siniflandirma/results/scores.csv)

<a name="kumeleme"></a>

## 03 · K-means ve Ward kümeleme

**Soru:** Iris’in dört özelliği, tür etiketleri olmadan kaç kümeye ayrışıyor? StandardScaler ile ölçeklenen 150 örnekte, 2–8 küme silüetle tarandı. Tür etiketi yalnız sonradan ARI ve NMI hesabında kullanıldı.

| Yöntem | Silüet | ARI | NMI | Küme dağılımı |
|---|---:|---:|---:|---|
| K-means, k=2 | **0,582** | 0,568 | 0,734 | 100/150 (%66,67), 50/150 (%33,33) |
| Ward, k=2 | 0,577 | 0,544 | 0,692 | 101/150 (%67,33), 49/150 (%32,67) |
| K-means, k=3 (sonradan kontrol) | 0,460 | 0,620 | 0,659 | 53/150 (%35,33), 50/150 (%33,33), 47/150 (%31,33) |

Silüet iki kümeyi seçti; etiketle uyumu ölçen ARI ise üç kümede yükseldi. Küme payları doğruluk değil. [Kümeleme grafiği](deneyler/kumeleme/sonuclar/kumeleme.png) · [Her örneğin kümesi](deneyler/kumeleme/sonuclar/ornek_kumeleri.csv)

[Ayrıntılı yöntem](deneyler/kumeleme/README.md) · [Çalıştırılabilir kod](deneyler/kumeleme/experiment.py) · [Ham sonuçlar](deneyler/kumeleme/sonuclar/sonuclar.json)

<a name="sinir-aglari"></a>

## 04 · ADALINE, MADALINE ve MLP

**Soru:** Tek doğrusal eleman hangi mantık fonksiyonunda yetersiz kalır? Çok katmanlı bir ağ, rakam tanıma testinde doğrusal karşılaştırmayı geçiyor mu?

- **LMS kullanan ADALINE:** AND 4/4 (%100), XOR 2/4 (%50). Tek doğrusal sınır XOR’u ayıramaz.
- **MADALINE Rule I:** XOR 4/4 (%100). Bu, dört olası girişin tamamıdır; bağımsız test değildir.
- **Digits:** 450 ayrılmış test örneğinde çoğunluk 46/450 (%10,22), MLP 433/450 (%96,22), lojistik regresyon 440/450 (%97,78). Lojistik bu ayrımda **7 örnek, 1,56 yüzde puan** önde.

[Ayrıntılı yöntem](deneyler/sinir_aglari/README.md) · [Çalıştırılabilir kod](deneyler/sinir_aglari/neural_experiments.py) · [Ham sonuçlar](deneyler/sinir_aglari/neural-results.json)

<a name="yapay-zeka-temelleri"></a>

## 05 · Yapay zekâ temelleri

| Yöntem | Deney ve bulgu |
|---|---|
| Uzman sistem ve bulanık mantık | Aynı sıcaklık ve yük örneklerinde öncelikli kurallar ile Sugeno fan komutu karşılaştırıldı. Komutun yüzdesi başarım değil. |
| Genetik algoritma | 12 öğeli sırt çantasında kesin optimum 47. Eşit bütçedeki genetik ve rastgele arama, ayrı ayrı **6/50 (%12)** koşuda optimum buldu. |
| Hebb ve Hopfield | Bir bit bozulmada **16/16 (%100)**, iki bit bozulmada **44/56 (%78,57)** doğru geri çağırma. |
| Kohonen SOM | Ayrı sentetik testte kuantalama hatası **0,1090 → 0,0677** düştü. |

[Sekiz ders PDF’inin kapsam haritası](deneyler/temeller/README.md). CNN, RNN ve Transformer kavramsal olarak ele alındı; bu projede eğitilip kıyaslanmadı.

[Ayrıntılı yöntem](deneyler/temeller/README.md) · [Çalıştırılabilir kod](deneyler/temeller/foundations.py) · [Ham sonuçlar](deneyler/temeller/sonuclar.json)

## Sunumlar

1. [Doğrusal ve polinom regresyon](deneyler/sunumlar/01_Dogrusal_ve_Polinom_Regresyon.pdf) · 9 slayt
2. [Bayes, karar ağacı ve Random Forest](deneyler/sunumlar/02_Bayes_Karar_Agaci_Random_Forest.pdf) · 9 slayt
3. [K-means ve Ward kümeleme](deneyler/sunumlar/03_KMeans_ve_Kumeleme.pdf) · 8 slayt
4. [ADALINE, MADALINE ve MLP ve yapay zekâ temelleri](deneyler/sunumlar/04_Sinir_Aglari_ve_YZ_Temelleri.pdf) · 12 slayt

[**Akademik Rapor (10 sayfa)**](deneyler/rapor/Akademik_Rapor.pdf) sunumlardan ayrıdır. Deney protokolleri, sonuç tabloları, sınırlar ve yeniden üretim adımlarını içerir.

<a name="calistir-ve-dogrula"></a>

## Çalıştır ve doğrula

Python 3.11 veya üstü ile depo kökünde:

```bash
python -m pip install -r requirements.txt
python deneyler/dogrula.py
```

Doğrulayıcı beş deney grubunu yeniden çalıştırır ve kayıtlı JSON/CSV sonuçlarıyla karşılaştırır. Kurulumdan sonra ek veri indirme veya API anahtarı gerekmez. [Dosya bütünlüğü](SHA256SUMS) · [Deney ve PDF üretim dosyaları](deneyler/README.md)

## Ölçümleri nasıl okumalı?

Ham sonuç, payda ve anlamlı olduğu yerde yüzde birlikte verilir. İki oranın farkı yüzde puandır; hata düşüşü başlangıç değerine göre yazılır. R², silüet, ARI ve NMI birer doğruluk yüzdesi değildir. Bulgular kullanılan veri, ayrım ve ölçüm koşullarıyla sınırlıdır.
