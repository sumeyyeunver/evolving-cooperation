# Deneyler (Hayrunnida'nın kısmı)

Deney scriptleri bu klasöre, çıktıları (CSV ve grafikler) `results/` klasörüne gelecek.

Plandaki deneyler:

1. Gürültü: 0, 0.01, 0.05
2. Oyun uzunluğu: kısa (ör. 20 tur) ve uzun (ör. 200 tur)
3. Rakip karışımı: ihanetçilerin az ve çok olduğu ortamlar
4. Held-out test: GA'yı bazı rakiplere karşı eğit, görmediği rakiplere karşı test et
5. Memory-1 ve memory-2 karşılaştırması

Her deney en az 10 farklı seed ile koşulacak. Raporda ortalama, standart sapma ve %95 güven aralığı verilecek.

Hazır fonksiyonlar:

```python
from ipd import round_robin, baseline_strategies

res = round_robin(baseline_strategies(), rounds=200, noise=0.05, repetitions=10, seed=1)
res.ranking()          # [(isim, ort. puan, işbirliği oranı), ...]
res.score_matrix       # kim kime karşı kaç puan aldı
res.to_csv("results/deney.csv")
```
