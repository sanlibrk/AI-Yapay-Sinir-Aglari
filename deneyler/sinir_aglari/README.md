# ADALINE, MADALINE ve çok katmanlı algılayıcı

## Soru ve deney düzeni

Tek doğrusal karar sınırı hangi mantık fonksiyonlarında yeterli? Birden fazla doğrusal birimin birleşimi bu sınırı nasıl aşar? Küçük bir karakter tanıma probleminde MLP, doğrusal bir karşılaştırma modelinden daha iyi mi?

- **ADALINE:** İki kutuplu giriş ve hedef; sabit terim (b) için giriş vektörüne 1 eklenir. Net değer (z=w^\top x); tahmin sırasında sınıf (\operatorname{sign}(z)). Öğrenme sırasında eşiklenmiş sonuç değil, doğrusal çıktı kullanılır: (w\leftarrow w+\eta(t-z)x). Bu standart LMS ayrımı önemlidir: ders notundaki bir örnekte eşikten sonraki sınıf hatası kullanılıyor; bu çalışmada o hesap yerine doğrudan doğrusal kare hata gradyanı kullanıldı.
- **MADALINE Rule I:** Sabit OR çıkışı iki gizli birimin eşiklenmiş çıktılarını birleştirir. Çıkış yanlış ve hedef +1 ise sıfıra en yakın negatif gizli birim +1'e doğru; hedef −1 ise etkin gizli birimler −1'e doğru güncellenir. Bu, çıkış ağırlıklarının da öğrenildiği genel geri yayılım değildir.
- AND için ADALINE dört eğitim örneğinin dördünü doğru sınıfladı. XOR için tek bir doğrusal ayırıcı bulunamaz; bu uygulama dört örneğin ikisini doğru sınıfladı. MADALINE XOR'un dört örneğini de iki tur sonunda doğru sınıfladı (tur sonu yanlış örnek sayıları 1 ve 0). Dört giriş olası giriş uzayının tamamıdır; bunlar tutulan test seti yüzdeleri değildir.

## Digits: ayrılmış test kümesi

8×8 gri tonlu el yazısı rakam görüntüleri; 1.797 örnek, 10 sınıf. Sabit tohum 42 ile tabakalı %75 eğitim/%25 test ayrımı: 1.347 eğitim, 450 test. Ölçekleyici test verisinden öğrenmez. MLP 64 gizli birim kullanır; erken durdurma için eğitim havuzundan ayrılan iç doğrulama kümesi kullanılır. Test kümesi model seçimine verilmez.

| Model | Doğru / test | Doğruluk | Makro F1 |
|---|---:|---:|---:|
| Çoğunluk sınıfı | 46 / 450 | %10,22 | %1,85 |
| Lojistik regresyon | 440 / 450 | %97,78 | %97,76 |
| MLP | 433 / 450 | %96,22 | %96,18 |

Doğruluk doğru test tahminlerinin oranıdır. Makro F1, her sınıf için hesaplanan F1 değerlerinin eşit ağırlıklı ortalamasıdır. MLP taban çizgisinin çok üzerinde olsa da lojistik regresyon bu ayrımda 7 örnek ve 1,56 yüzde puan önde. Tek veri ayrımı genel model üstünlüğü göstermez; sınıf bazlı hatalar ve öğrenme eğrileri JSON içindedir.

```sh
python neural_experiments.py --output neural-results.json
```

Python paketleri: NumPy ve scikit-learn. Sonuçlar paket sürümüne ve sayısal kütüphanelere göre küçük farklılıklar gösterebilir.
