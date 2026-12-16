"""Genetik algoritma (Nisa'nın kısmı).

Amaç: iyi bir Mahkûm İkilemi stratejisini elle yazmak yerine evrimle bulmak.

Her birey bir kromozomdur (0/1 listesi, 1 = C, 0 = D). Bir nesil şöyle işler:

    1. Fitness:     her kromozom rakiplerle oynar, ortalama puanı fitness'ıdır
    2. Elitizm:     en iyi birkaç birey hiç değişmeden sonraki nesle geçer
    3. Seçim:       rastgele k bireyden en iyisi ebeveyn olur
    4. Çaprazlama:  iki ebeveynin genleri bir noktadan kesilip birleştirilir
    5. Mutasyon:    her gen küçük bir olasılıkla ters çevrilir

Çalıştırmak için:
    python -m ipd.ga
    python -m ipd.ga --memory 2 --noise 0.05 --repetitions 5

Koddan kullanmak için:
    from ipd.ga import run_ga
    sonuc = run_ga(memory=1, noise=0.05, seed=1)
    sonuc.best_chromosome, sonuc.best_fitness, sonuc.best_coop
    sonuc.history      # her nesil için bir GenerationStats
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass

from .strategies import LookupStrategy, baseline_strategies, chromosome_length
from .tournament import evaluate_against


@dataclass
class GenerationStats:
    """Bir neslin özeti (grafik çizmek için)."""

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

    @property
    def best_strategy(self) -> LookupStrategy:
        return LookupStrategy(self.best_chromosome, memory=self.memory)


def random_chromosome(n_genes: int, rng: random.Random) -> list[int]:
    return [rng.randint(0, 1) for _ in range(n_genes)]


def tournament_selection(population, fitnesses, k: int, rng: random.Random):
    """Rastgele k farklı birey seçer, fitness'ı en yüksek olanı döndürür.

    k büyüdükçe seçim baskısı artar: iyiler daha hızlı yayılır ama
    çeşitlilik de daha hızlı kaybolur.
    """
    candidates = rng.sample(range(len(population)), k)
    winner = max(candidates, key=lambda i: fitnesses[i])
    return population[winner]


def crossover(parent1, parent2, rng: random.Random):
    """Tek noktalı çaprazlama: kesme noktasından sonraki genler yer değiştirir.

    Örnek (kesme noktası 2):  11|010 ve 00|101  ->  11101 ve 00010
    """
    point = rng.randint(1, len(parent1) - 1)
    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]
    return child1, child2


def mutate(chromosome, rate: float, rng: random.Random):
    """Her geni `rate` olasılıkla ters çevirir (0 -> 1, 1 -> 0). Yeni liste döndürür."""
    return [1 - gene if rng.random() < rate else gene for gene in chromosome]


def run_ga(memory: int = 1, pop_size: int = 50, generations: int = 100,
           mutation_rate: float = 0.02, opponents=None, rounds: int = 200,
           noise: float = 0.0, seed: int | None = None,
           crossover_rate: float = 0.9, tournament_k: int = 3,
           elitism: int = 2, repetitions: int = 1,
           on_generation=None) -> GAResult:
    """Genetik algoritmayı çalıştırır.

    opponents:     fitness için oynanacak rakipler (verilmezse 7 hazır strateji)
    repetitions:   fitness hesabında her rakiple kaç maç yapılacağı. Gürültülü
                   oyunda şans etkisini azaltmak için artırılabilir.
    on_generation: her nesilden sonra GenerationStats ile çağrılan fonksiyon
                   (canlı grafik için). Verilmezse bir şey yapılmaz.
    """
    if not 1 <= tournament_k <= pop_size:
        raise ValueError("tournament_k 1 ile pop_size arasında olmalı")
    if not 0 <= elitism < pop_size:
        raise ValueError("elitism 0 ile pop_size - 1 arasında olmalı")
    if generations < 1:
        raise ValueError("generations en az 1 olmalı")

    rng = random.Random(seed)
    if opponents is None:
        opponents = baseline_strategies()

    def evaluate(chromosome, reps):
        return evaluate_against(LookupStrategy(chromosome, memory), opponents,
                                rounds, noise, reps, rng)

    n_genes = chromosome_length(memory)
    population = [random_chromosome(n_genes, rng) for _ in range(pop_size)]
    history = []

    for generation in range(generations):
        # 1. Fitness
        results = [evaluate(c, repetitions) for c in population]
        fitnesses = [fitness for fitness, _ in results]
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

        # 2. Elitizm
        next_population = [list(population[i]) for i in order[:elitism]]

        # 3-5. Seçim, çaprazlama, mutasyon
        while len(next_population) < pop_size:
            parent1 = tournament_selection(population, fitnesses, tournament_k, rng)
            parent2 = tournament_selection(population, fitnesses, tournament_k, rng)
            if rng.random() < crossover_rate:
                child1, child2 = crossover(parent1, parent2, rng)
            else:
                child1, child2 = parent1, parent2
            next_population.append(mutate(child1, mutation_rate, rng))
            if len(next_population) < pop_size:
                next_population.append(mutate(child2, mutation_rate, rng))
        population = next_population

    # Rastgele oynayan rakip ve gürültü yüzünden tek bir ölçüm şanslı çıkabilir.
    # Bu yüzden son neslin ilk 10 farklı adayı daha çok maçla yeniden ölçülür.
    finalists = []
    for i in order:
        if population[i] not in finalists:
            finalists.append(population[i])
    final_reps = max(20, repetitions)
    scored = [(evaluate(c, final_reps), c) for c in finalists[:10]]
    (best_fitness, best_coop), best = max(scored, key=lambda item: item[0][0])

    return GAResult(list(best), best_fitness, best_coop, history, memory)


def main():
    parser = argparse.ArgumentParser(description="IPD stratejilerini GA ile evrimleştirir")
    parser.add_argument("--memory", type=int, default=1, help="kaç tur geriye bakılacağı")
    parser.add_argument("--pop-size", type=int, default=50)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--mutation-rate", type=float, default=0.02)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    def show(s):
        if s.generation % 10 == 0 or s.generation == args.generations - 1:
            genes = "".join(map(str, s.best_chromosome))
            print(f"{s.generation:>5}{s.best_fitness:>10.3f}{s.mean_fitness:>10.3f}"
                  f"{s.mean_coop:>11.1%}  {genes}")

    print(f"{'Nesil':>5}{'En iyi':>10}{'Ortalama':>10}{'İşbirliği':>11}  En iyi kromozom")
    result = run_ga(**vars(args), on_generation=show)

    print(f"\nBulunan strateji: {result.best_strategy.describe()}")
    print(f"Kromozom: {result.best_chromosome}")
    print(f"Ortalama puan: {result.best_fitness:.3f}   İşbirliği: {result.best_coop:.1%}")


if __name__ == "__main__":
    main()
