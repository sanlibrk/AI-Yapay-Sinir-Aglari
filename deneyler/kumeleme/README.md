# K-means ve Ward

**Soru:** Iris'in dört ölçümünde tür bilgisi olmadan belli bir küme sayısı öne çıkar mı? StandardScaler uygulanan 150×4 veri üzerinde k=2–8 taranır. Otuz başlangıç ve tohum 42 ile en yüksek silüet skoru aranır. Aynı k ile Ward birleştirmeli kümeleme hesaplanır. PCA yalnız görsel içindir. K-means, her örneğin merkezine kareli uzaklığının toplamını en aza indirmeye çalışır.

| Yöntem | Silüet | ARI | NMI | Küme boyutları |
|---|---:|---:|---:|---|
| K-means, k=2 | 0,582 | 0,568 | 0,734 | 100, 50 |
| Ward, k=2 | 0,577 | 0,544 | 0,692 | 101, 49 |
| K-means, k=3 (sonradan kontrol) | 0,460 | 0,620 | 0,659 | 53, 50, 47 |

Iris etiketleri yalnız ARI/NMI ve sonradan çapraz tablo için kullanıldı. İki küme payı %66,67 ve %33,33. Silüetin seçtiği sayı tür sayısından farklı olabilir; geometrik ayrım ve etiket örtüşmesi ayrı hedeflerdir. Aynı 150 satırla model seçilip betimleyici skor ölçüldü; sonuç bağımsız test performansı değildir. Yeni örnekler, farklı uzaklık veya yoğunluk tabanlı yöntemler için bir üstünlük iddiası yoktur.

**Çalıştırma:** `python deneyler/kumeleme/experiment.py --output ./kumeleme-cikti`. K taraması, tür/küme dağılımı ve tek tek örneklerin küme atamaları sonuç klasörüne yazılır.
