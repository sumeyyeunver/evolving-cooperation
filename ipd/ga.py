"""Genetik algoritma (Nisa'nın kısmı).

İyi bir Mahkûm İkilemi stratejisini elle yazmak yerine evrimle bulur.
Kromozom = strateji, 0/1 listesi (1 = C, 0 = D).
memory=1 için 5 gen: [ilk hamle, CC ise, CD ise, DC ise, DD ise]

Bir nesil:
    1. Fitness:     her birey rakiplerle oynar, ortalama puanı fitness'ıdır
    2. Elitizm:     en iyi 2 birey değişmeden sonraki nesle geçer
    3. Seçim:       rastgele 3 bireyden en iyisi ebeveyn olur
    4. Çaprazlama:  iki ebeveyn bir noktadan kesilip birleştirilir
    5. Mutasyon:    her gen küçük bir olasılıkla ters çevrilir

İki fitness seçeneği var (fitness_mode):
    "fixed"        Her birey 7 hazır rakiple oynar (varsayılan).
    "coevolution"  Bireyler popülasyondaki diğer bireylerle oynar. Rakipler de
                   evrimleştiği için "bencil stratejiler varken işbirliği
                   ayakta kalır mı?" sorusuna doğrudan bakar.

Karşılaştırma için random_search da var: aynı sayıda rastgele kromozom dener,
evrim yapmaz. GA'nın rastgele aramadan iyi olup olmadığını görmek için.

Çalıştırmak için:
    python -m ipd.ga
    python -m ipd.ga --memory 2 --noise 0.05 --repetitions 5
"""

from __future__ import annotations

import argparse
import random
import time
from dataclasses import dataclass, field

# Oyun tarafı Sümeyye'nin kodundan geliyor
from .game import play_match
from .strategies import LookupStrategy, baseline_strategies, chromosome_length
from .tournament import evaluate_against


@dataclass
class GenerationStats:
    """Bir neslin özeti (grafik ve canlı demo için)."""

    generation: int
    best_fitness: float
    mean_fitness: float
    mean_coop: float            # popülasyonun ortalama işbirliği oranı (0-1)
    best_chromosome: list[int]


@dataclass
class GAResult:
    best_chromosome: list[int]
    best_fitness: float         # tur başına ortalama puan (0-5)
    best_coop: float            # en iyi stratejinin işbirliği oranı (0-1)
    history: list[GenerationStats]
    memory: int
    evaluations: int = 0        # arama sırasında kaç kez fitness hesaplandı
    final_population: list[list[int]] = field(default_factory=list)   # son nesil
    # Süre her çalıştırmada biraz farklı çıkar; sonuçları karşılaştırırken
    # (==) hesaba katılmasın diye compare=False
    elapsed_seconds: float = field(default=0.0, compare=False)

    @property
    def best_strategy(self) -> LookupStrategy:
        return LookupStrategy(self.best_chromosome, memory=self.memory)


def random_chromosome(n_genes: int, rng: random.Random) -> list[int]:
    # Başlangıçta hiçbir stratejiyi kayırmıyoruz, her gen %50 ihtimalle 0 ya da 1
    return [rng.randint(0, 1) for _ in range(n_genes)]


def tournament_selection(population, fitnesses, k: int, rng: random.Random):
    """Rastgele k farklı birey seçer, fitness'ı en yüksek olanı döndürür.

    Neden direkt en iyiyi seçmiyoruz? Hep en iyiyi seçseydik popülasyon hızla
    tek stratejinin kopyalarına dönerdi. Böylece iyiler kayırılıyor ama
    çeşitlilik de korunuyor. k büyüdükçe seçim baskısı artar.
    """
    candidates = rng.sample(range(len(population)), k)          # k farklı aday
    winner = max(candidates, key=lambda i: fitnesses[i])        # en iyisi kazanır
    return population[winner]


def crossover(parent1, parent2, rng: random.Random):
    """Tek noktalı çaprazlama: 11|010 ve 00|101  ->  11101 ve 00010

    Amaç: iki iyi ebeveynin iyi parçalarını tek çocukta birleştirmek.
    """
    point = rng.randint(1, len(parent1) - 1)   # en baş/sonda kesersek çocuk ebeveynle aynı olur
    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]
    return child1, child2


def mutate(chromosome, rate: float, rng: random.Random):
    """Her geni `rate` olasılıkla ters çevirir (0 -> 1, 1 -> 0).

    Çaprazlama sadece var olan genleri karıştırır; popülasyondan kaybolan bir
    geni ancak mutasyon geri getirebilir. Oran küçük (%2), çünkü büyük olursa
    iyi stratejiler sürekli bozulur.
    """
    mutant = []
    for gene in chromosome:
        if rng.random() < rate:
            gene = 1 - gene   # 0 -> 1, 1 -> 0
        mutant.append(gene)
    return mutant   # yeni liste; ebeveyn bozulmaz


def coevolution_fitness(population, memory: int, rounds: int, noise: float,
                        repetitions: int, rng: random.Random):
    """Popülasyon içi turnuva: her birey diğer her bireyle oynar.

    Fitness = diğer bireylere karşı tur başına ortalama puan. Bir birey kendi
    kopyasıyla oynamaz. (fitness, işbirliği oranı) listesi döndürür.
    """
    n = len(population)
    strategies = [LookupStrategy(c, memory) for c in population]
    score = [0.0] * n
    coop = [0.0] * n
    for i in range(n):
        for j in range(i + 1, n):          # her çift bir kez eşleşir
            for _ in range(repetitions):
                r = play_match(strategies[i], strategies[j], rounds, noise, rng)
                score[i] += r.avg_score1
                score[j] += r.avg_score2
                coop[i] += r.coop_rate1
                coop[j] += r.coop_rate2
    games = (n - 1) * repetitions          # her bireyin oynadığı maç sayısı
    return [(score[i] / games, coop[i] / games) for i in range(n)]


def pick_best(ranked, evaluate, repetitions: int = 1):
    """Puana göre sıralı adaylardan en iyisini daha dikkatli ölçerek seçer.

    Random rakip ve gürültü yüzünden tek ölçüm şanslı çıkabilir. Bu yüzden ilk
    10 farklı aday 20'şer maçla yeniden ölçülür. GA ve rastgele arama ikisi de
    bunu kullanır, böylece karşılaştırma adil olur.
    """
    finalists = []
    for chromosome in ranked:
        if chromosome not in finalists:   # aynı kromozomun kopyalarını atla
            finalists.append(chromosome)
    final_reps = max(20, repetitions)
    best, best_fitness, best_coop = None, -1.0, 0.0
    for chromosome in finalists[:10]:
        fitness, coop = evaluate(chromosome, final_reps)
        if fitness > best_fitness:
            best, best_fitness, best_coop = chromosome, fitness, coop
    return list(best), best_fitness, best_coop


def run_ga(memory: int = 1, pop_size: int = 50, generations: int = 100,
           mutation_rate: float = 0.02, opponents=None, rounds: int = 200,
           noise: float = 0.0, seed: int | None = None,
           crossover_rate: float = 0.9, tournament_k: int = 3,
           elitism: int = 2, repetitions: int = 1,
           on_generation=None, fitness_mode: str = "fixed") -> GAResult:
    """Genetik algoritmayı çalıştırır.

    fitness_mode: "fixed" (7 hazır rakip) veya "coevolution" (popülasyon içi)

    pop_size=50, generations=100: ortalama puan ilk ~10 nesilde yükselip sonra
    yatay gidiyor, yani bu değerler yeterli ve birkaç saniyede bitiyor.
    seed: aynı seed her zaman aynı sonucu verir (deneyler tekrarlanabilsin diye).
    opponents: fitness için rakipler (verilmezse 7 hazır strateji)
    repetitions: her rakiple kaç maç oynanacağı (gürültüde şansı azaltır)
    on_generation: her nesilden sonra çağrılan fonksiyon (canlı grafik için)
    """
    # Hatalı parametreleri baştan yakala
    if not 1 <= tournament_k <= pop_size:
        raise ValueError("tournament_k 1 ile pop_size arasında olmalı")
    if not 0 <= elitism < pop_size:
        raise ValueError("elitism 0 ile pop_size - 1 arasında olmalı")
    if generations < 1:
        raise ValueError("generations en az 1 olmalı")
    if fitness_mode not in ("fixed", "coevolution"):
        raise ValueError('fitness_mode "fixed" veya "coevolution" olmalı')

    start = time.perf_counter()   # hesaplama maliyeti için süre ölçümü
    rng = random.Random(seed)   # tüm rastgelelik buradan gelir
    if opponents is None:
        opponents = baseline_strategies()

    # Fitness fonksiyonu: (ortalama puan, işbirliği oranı) döndürür
    def evaluate(chromosome, reps):
        return evaluate_against(LookupStrategy(chromosome, memory), opponents,
                                rounds, noise, reps, rng)

    n_genes = chromosome_length(memory)   # memory=1 -> 5, memory=2 -> 18
    population = [random_chromosome(n_genes, rng) for _ in range(pop_size)]
    history = []

    for generation in range(generations):
        # 1. Fitness
        if fitness_mode == "fixed":
            results = [evaluate(c, repetitions) for c in population]
        else:   # coevolution: bireyler birbirleriyle oynar
            results = coevolution_fitness(population, memory, rounds, noise,
                                          repetitions, rng)
        fitnesses = [fitness for fitness, _ in results]
        # Bireylerin sıra numaralarını puana göre büyükten küçüğe diz:
        # order[0] en iyi bireyin numarası, order[1] ikincinin...
        order = sorted(range(pop_size), key=lambda i: fitnesses[i], reverse=True)

        stats = GenerationStats(
            generation=generation,
            best_fitness=fitnesses[order[0]],
            mean_fitness=sum(fitnesses) / pop_size,
            mean_coop=sum(coop for _, coop in results) / pop_size,
            best_chromosome=list(population[order[0]]),
        )
        history.append(stats)
        if on_generation is not None:
            on_generation(stats)

        if generation == generations - 1:
            break  # son nesil değerlendirildi, yeni nesil üretmeye gerek yok

        # 2. Elitizm: en iyiler şans eseri kaybolmasın diye aynen kopyalanır
        next_population = [list(population[i]) for i in order[:elitism]]

        # 3-5. Yeni nesil dolana kadar çocuk üret
        while len(next_population) < pop_size:
            parent1 = tournament_selection(population, fitnesses, tournament_k, rng)
            parent2 = tournament_selection(population, fitnesses, tournament_k, rng)
            if rng.random() < crossover_rate:           # %90 çaprazla
                child1, child2 = crossover(parent1, parent2, rng)
            else:                                       # %10 ebeveynleri kopyala
                child1, child2 = parent1, parent2
            next_population.append(mutate(child1, mutation_rate, rng))
            if len(next_population) < pop_size:         # tek sayıda yer kaldıysa
                next_population.append(mutate(child2, mutation_rate, rng))
        population = next_population

    # Son nesilden en iyiyi dikkatli ölçerek seç
    if fitness_mode == "coevolution":
        # Rakipler artık son nesil: adaylar son nesle karşı yeniden ölçülür
        final_opponents = [LookupStrategy(c, memory) for c in population]

        def evaluate(chromosome, reps):
            return evaluate_against(LookupStrategy(chromosome, memory),
                                    final_opponents, rounds, noise, reps, rng)

    best, best_fitness, best_coop = pick_best([population[i] for i in order],
                                              evaluate, repetitions)

    return GAResult(best, best_fitness, best_coop, history, memory,
                    evaluations=pop_size * generations,
                    final_population=[list(c) for c in population],
                    elapsed_seconds=time.perf_counter() - start)


def random_search(memory: int = 1, n_samples: int = 5000, opponents=None,
                  rounds: int = 200, noise: float = 0.0, seed: int | None = None,
                  repetitions: int = 1, batch_size: int = 50,
                  on_generation=None) -> GAResult:
    """Rastgele arama: GA ile karşılaştırmak için (ablation).

    Evrim yok: n_samples tane rastgele kromozom üretir, hepsini ölçer, en
    iyilerini GA ile aynı şekilde (pick_best) seçer. Varsayılan 5000 örnek,
    GA'nın varsayılan bütçesine eşit (50 birey x 100 nesil = 5000 fitness
    hesabı). Yani iki yöntem aynı bütçeyle yarışır.

    Grafikte GA ile yan yana çizilebilsin diye her batch_size örnekte bir
    GenerationStats kaydedilir (GA'daki bir nesle karşılık gelir).
    """
    start = time.perf_counter()
    rng = random.Random(seed)
    if opponents is None:
        opponents = baseline_strategies()

    def evaluate(chromosome, reps):
        return evaluate_against(LookupStrategy(chromosome, memory), opponents,
                                rounds, noise, reps, rng)

    n_genes = chromosome_length(memory)
    scored = []    # (fitness, kromozom) çiftleri
    history = []
    batch = []     # şu anki gruptaki (fitness, işbirliği, kromozom) üçlüleri

    for i in range(n_samples):
        chromosome = random_chromosome(n_genes, rng)
        fitness, coop = evaluate(chromosome, repetitions)
        scored.append((fitness, chromosome))
        batch.append((fitness, coop, chromosome))

        if len(batch) == batch_size or i == n_samples - 1:   # grup doldu
            best_in_batch = max(batch, key=lambda item: item[0])
            stats = GenerationStats(
                generation=len(history),
                best_fitness=best_in_batch[0],
                mean_fitness=sum(f for f, _, _ in batch) / len(batch),
                mean_coop=sum(c for _, c, _ in batch) / len(batch),
                best_chromosome=list(best_in_batch[2]),
            )
            history.append(stats)
            if on_generation is not None:
                on_generation(stats)
            batch = []

    # Tüm örnekleri puana göre sırala, en iyisini GA ile aynı yöntemle seç
    scored.sort(key=lambda item: item[0], reverse=True)
    best, best_fitness, best_coop = pick_best([c for _, c in scored],
                                              evaluate, repetitions)

    return GAResult(best, best_fitness, best_coop, history, memory,
                    evaluations=n_samples,
                    elapsed_seconds=time.perf_counter() - start)


def main():
    # Komut satırından parametre vermek için (ör. --noise 0.05)
    parser = argparse.ArgumentParser(description="IPD stratejilerini GA ile evrimleştirir")
    parser.add_argument("--memory", type=int, default=1, help="kaç tur geriye bakılacağı")
    parser.add_argument("--pop-size", type=int, default=50)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--mutation-rate", type=float, default=0.02)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fitness-mode", choices=["fixed", "coevolution"],
                        default="fixed", help="fixed: 7 hazır rakip, coevolution: popülasyon içi")
    args = parser.parse_args()

    def show(s):   # her 10 nesilde bir satır yazdırır
        if s.generation % 10 == 0 or s.generation == args.generations - 1:
            genes = "".join(map(str, s.best_chromosome))
            print(f"{s.generation:>5}{s.best_fitness:>10.3f}{s.mean_fitness:>10.3f}"
                  f"{s.mean_coop:>11.1%}  {genes}")

    print(f"{'Nesil':>5}{'En iyi':>10}{'Ortalama':>10}{'İşbirliği':>11}  En iyi kromozom")
    result = run_ga(memory=args.memory, pop_size=args.pop_size,
                    generations=args.generations, mutation_rate=args.mutation_rate,
                    rounds=args.rounds, noise=args.noise,
                    repetitions=args.repetitions, seed=args.seed,
                    on_generation=show, fitness_mode=args.fitness_mode)

    print(f"\nBulunan strateji: {result.best_strategy.describe()}")
    print(f"Kromozom: {result.best_chromosome}")
    print(f"Ortalama puan: {result.best_fitness:.3f}   İşbirliği: {result.best_coop:.1%}")
    print(f"Süre: {result.elapsed_seconds:.2f} sn ({result.evaluations} fitness hesabı)")


if __name__ == "__main__":
    main()
