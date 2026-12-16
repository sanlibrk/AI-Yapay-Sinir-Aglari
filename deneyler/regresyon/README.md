# Doğrusal ve polinom regresyon

**Araştırma soruları.** Aynı hasta kayıtları için 10 özellik kullanmak tek başına BMI ile karşılaştırıldığında hatayı düşürür mü? Tek BMI değişkenini polinom terimlerle açmak genelleme kazancı sağlar mı?

## Deney tasarımı

442 satırın 353'ü eğitim, 89'u ayrılmış test. Sabit `random_state=42` kullanılır. Ortalama tahmin, BMI ile en küçük kareler ve 10 özellikle en küçük kareler aynı test sırasını paylaşır. Polinom adaylarının ön işlemesi her eğitim katında ayrı fit edilir. Kazanan, 5 katlı eğitim içi ortalama RMSE ile belirlenir; test değerleri bu seçime katılmaz. Sonlu sayıda aday arasından seçim, tüm olası model aileleri arasında optimum bulma iddiası değildir.

| Ayrılmış test karşılaştırması | RMSE | Yorum |
|---|---:|---|
| Hedef ortalaması | 73,2225 | Eğitimin hedef ortalaması. |
| Doğrusal BMI | 63,7325 | Tek özelliğin referansı. |
| Doğrusal, 10 özellik | 53,8534 | BMI modeline göre RMSE %15,50, MSE %28,60, MAE %18,11 daha düşük. |
| Seçilen BMI polinomu | 63,7325 | Derece 1, dolayısıyla BMI doğrusal modeline eşdeğer tahmin. |

Derece taraması (1, 2, 3, 5, 9, 15): ortalama doğrulama RMSE sırasıyla 62,50 / 62,73 / 62,86 / 62,96 / 62,80 / 3410,72. Yüksek derecenin uç kat hatası, polinomların değerlendirme kapsamı dışında hızla değişebilmesiyle uyumludur. Hatanın tüm veri setlerine genellenmesi veya katsayıların nedensel yorumlanması geçersizdir.

**Çalıştırma:** `python deneyler/regresyon/experiment.py`. JSON'daki test satır konumları ve tahmin dizileri aynı sıradadır. Göreli iyileşme formülü: `100 × (BMI hatası − aday hatası) / BMI hatası`. R² ise oranlı uyum ölçüsüdür, doğruluk değildir.
