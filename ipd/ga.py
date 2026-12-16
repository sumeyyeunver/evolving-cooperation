"""Genetik algoritma (Nisa'nın kısmı).

Bu dosya henüz boş bir iskelet. Fonksiyon isimleri ve parametreler öneridir,
istediğin gibi değiştirebilirsin. Oyun tarafında hazır olanlar:

    from ipd import LookupStrategy, chromosome_length, evaluate_against, baseline_strategies

    n_genes = chromosome_length(memory=1)          # 5
    aday = LookupStrategy([1, 1, 0, 1, 0])         # kromozomdan strateji
    fitness, coop = evaluate_against(aday, baseline_strategies(), rounds=200, rng=rng)

Fitness için iki seçenek var, ikisi de denenebilir:
  1) Sabit rakiplere karşı puan: evaluate_against(aday, baseline_strategies())
  2) Popülasyonun kendi içinde turnuvası (coevolution): round_robin(populasyon)
"""

from __future__ import annotations

import random


def random_chromosome(n_genes: int, rng: random.Random) -> list[int]:
    return [rng.randint(0, 1) for _ in range(n_genes)]


def tournament_selection(population, fitnesses, k: int, rng: random.Random):
    raise NotImplementedError("TODO (Nisa)")


def crossover(parent1, parent2, rng: random.Random):
    raise NotImplementedError("TODO (Nisa)")


def mutate(chromosome, rate: float, rng: random.Random):
    raise NotImplementedError("TODO (Nisa)")


def run_ga(memory: int = 1, pop_size: int = 50, generations: int = 100,
           mutation_rate: float = 0.02, opponents=None, rounds: int = 200,
           noise: float = 0.0, seed: int | None = None):
    """Önerilen dönüş değeri: en iyi kromozom ve her nesildeki en iyi/ortalama fitness."""
    raise NotImplementedError("TODO (Nisa)")
