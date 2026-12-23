# Evolutionary Multi-Agent Strategies (Grup 9)

EFC413 Yapay Zeka ve Uzman Sistemler dersi dönem projesi.

Tekrarlı Mahkûm İkilemi (Iterated Prisoner's Dilemma) oynayan ajanların stratejilerini genetik algoritmayla evrimleştiriyoruz. Asıl sorumuz şu: bencil stratejiler varken işbirliği ayakta kalabilir mi?

**Grup üyeleri:** Sümeyye Nur Ünver, Hayrunnisa Akhan, Hayrunnida Şahin, Ayşenur Küçükaslan

## Kurulum

Python 3.10 veya üstü gerekiyor.

```bash
git clone <repo-adresi>
cd <repo-klasörü>
pip install -r requirements.txt
```

## Çalıştırma

Hazır stratejilerle örnek turnuva:

```bash
python main.py
python main.py --noise 0.05 --repetitions 10 --seed 1
```

Testler:

```bash
python -m unittest -v
```

## Klasör yapısı

```
ipd/
  game.py         Oyun motoru: puan tablosu, iki oyuncu arasında maç, gürültü
  strategies.py   Hazır stratejiler ve kromozomla tanımlanan LookupStrategy
  tournament.py   Round-robin turnuva ve GA için evaluate_against (fitness)
  ga.py           Genetik algoritma: seçim, çaprazlama, mutasyon, run_ga
experiments/      Deney scriptleri (yapılacak)
results/          CSV çıktıları ve grafikler
tests/            Birim testleri
main.py           Örnek turnuva
```

## Oyun kuralları

Her turda iki oyuncu aynı anda C (işbirliği) veya D (ihanet) seçer.

| | Rakip C | Rakip D |
|---|---|---|
| **Ben C** | 3, 3 | 0, 5 |
| **Ben D** | 5, 0 | 1, 1 |

Puanlar tur başına ortalama olarak raporlanır, yani her zaman 0 ile 5 arasındadır. Gürültü (`noise`) bir hamlenin yanlışlıkla tersine dönme olasılığıdır.

## Kromozom

Genetik algoritma `LookupStrategy` kullanır. Kromozom 0/1 listesidir (1 = C, 0 = D).

Memory-1 stratejide 5 gen var:

| Gen | Anlamı |
|---|---|
| 0 | İlk hamle |
| 1 | Geçen tur CC olduysa (ben C, rakip C) |
| 2 | Geçen tur CD olduysa |
| 3 | Geçen tur DC olduysa |
| 4 | Geçen tur DD olduysa |

Örnekler: Tit-for-Tat `[1,1,0,1,0]`, Pavlov `[1,1,0,0,1]`, Hep İhanet `[0,0,0,0,0]`. Bu karşılıklar `KNOWN_MEMORY_ONE` sözlüğünde duruyor.

Memory-2 için `LookupStrategy(kromozom, memory=2)` kullanılır, kromozom 18 gen olur. Uzunluğu `chromosome_length(memory)` verir.

```python
from ipd import LookupStrategy, evaluate_against, baseline_strategies
import random

aday = LookupStrategy([1, 1, 0, 1, 0])
fitness, coop = evaluate_against(aday, baseline_strategies(), rounds=200, rng=random.Random(0))
print(aday.describe(), fitness, coop)
```

Bir fitness hesabı yaklaşık 2–3 ms sürüyor, yani 50 kişilik popülasyonla 100 nesil birkaç saniyede biter.

## Hazır stratejiler

| Strateji | Davranış |
|---|---|
| AlwaysCooperate | Hep işbirliği yapar |
| AlwaysDefect | Hep ihanet eder |
| TitForTat | İlk turda işbirliği, sonra rakibin son hamlesini kopyalar |
| TitForTwoTats | Rakip art arda iki kez ihanet ederse ihanet eder |
| GrimTrigger | Rakip bir kez ihanet ederse bir daha hiç affetmez |
| Pavlov | Kazandıysa aynı hamleye devam eder, kaybettiyse değiştirir |
| Random | %50 ihtimalle işbirliği yapar |

## Deney 6: evrimleşmiş stratejilerle round-robin

GA'nın bulduğu strateji ("Evolved") ve hiç evrimleşmemiş rastgele bir kromozom ("RandomChrom"), 7 hazır stratejiyle aynı turnuvada oynar. Gürültüsüz ve %5 gürültülü ortamda, 10 seed ile koşulur. GA'nın süresi ve evrimleşen stratejinin misilleme ve affetme davranışı da raporlanır.

```bash
python3 -m experiments.exp6_evolved_tournament           # 10 seed, yaklaşık 2 dakika
python3 -m experiments.exp6_evolved_tournament --quick   # 3 seed, demo için
```

## Deney 7: GA ile rastgele aramanın karşılaştırılması (ablation)

GA, aynı bütçeyle (5000 fitness hesabı) evrim yapmayan rastgele aramayla karşılaştırılır. Memory-1/2 ve gürültü 0/%5 koşullarında 10 seed ile koşulur. Her seed'de iki yöntem eşleştirilerek fark ve %95 güven aralığı hesaplanır, bir çalıştırmanın süresi de kaydedilir.

```bash
python3 -m experiments.exp7_ga_vs_random   # 10 seed, yaklaşık 6 dakika
```

## Deney 8: popülasyon içi evrim (coevolution)

Bu deneyde stratejiler sabit rakiplerle değil, popülasyondaki diğer bireylerle oynar; rakipler de evrimleşir. Başlangıçta bencil stratejiler de vardır. Gürültüsüz ve %5 gürültülü ortamda 10 seed ile koşulur, nesiller boyunca popülasyonun işbirliği oranı ve son nesilde baskın olan strateji raporlanır.

```bash
python3 -m ipd.ga --fitness-mode coevolution   # tek çalıştırma, yaklaşık 13 saniye
python3 -m experiments.exp8_coevolution         # 10 seed, yaklaşık 5-6 dakika
```

## Görev bölümü

| Kişi | Kısım | Durum |
|---|---|---|
| Sümeyye | Oyun motoru, hazır stratejiler, turnuva, Deney 6 (evrimleşmiş stratejilerle round-robin), kodun birleştirilmesi | Tamamlandı |
| Hayrunnisa | Genetik algoritma (`ipd/ga.py`) | Tamamlandı |
| Hayrunnida | Deneyler, istatistik, grafikler (`experiments/`) | Tamamlandı |
| Ayşenur | Demo scripti ve rapor | Devam ediyor |

## Çalışma kuralları

- Herkes kendi branch'inde çalışsın (ör. `ga`, `deneyler`), bitince pull request açsın.
- `main` branch'ine göndermeden önce `python -m unittest` çalıştırılsın.
- Rastgelelik kullanan her yerde `seed` verilsin, böylece sonuçlar tekrar üretilebilir.
