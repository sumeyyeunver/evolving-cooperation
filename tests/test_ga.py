"""Genetik algoritma testleri.

Çalıştırmak için proje klasöründe:  python -m unittest -v
"""

import itertools
import random
import unittest

from ipd import AlwaysCooperate, LookupStrategy, TitForTat, AlwaysDefect, evaluate_against
from ipd.ga import crossover, mutate, random_chromosome, run_ga, tournament_selection


class TestOperators(unittest.TestCase):
    def test_random_chromosome(self):
        c = random_chromosome(18, random.Random(0))
        self.assertEqual(len(c), 18)
        self.assertTrue(set(c) <= {0, 1})

    def test_selection_picks_best_when_k_is_population(self):
        pop = [[0], [1], [2]]
        self.assertEqual(tournament_selection(pop, [1.0, 3.0, 2.0], 3, random.Random(0)), [1])

    def test_selection_never_picks_worst_when_k_is_two(self):
        rng = random.Random(0)
        pop = [[0], [1], [2]]
        picks = [tournament_selection(pop, [1.0, 3.0, 2.0], 2, rng) for _ in range(200)]
        self.assertNotIn([0], picks)

    def test_crossover_mixes_both_parents(self):
        rng = random.Random(0)
        for _ in range(50):
            a, b = crossover([0] * 5, [1] * 5, rng)
            self.assertEqual(len(a), 5)
            self.assertEqual([x + y for x, y in zip(a, b)], [1] * 5)
            self.assertEqual(set(a), {0, 1})  # iki ebeveynden de gen var

    def test_mutation_limits(self):
        original = [1, 1, 0, 1, 0]
        self.assertEqual(mutate(original, 0.0, random.Random(0)), original)
        self.assertEqual(mutate(original, 1.0, random.Random(0)), [0, 0, 1, 0, 1])
        self.assertEqual(original, [1, 1, 0, 1, 0])  # ebeveyn değişmemeli

    def test_mutation_rate(self):
        flipped = sum(mutate([0] * 10000, 0.02, random.Random(0)))
        self.assertTrue(150 < flipped < 250)


class TestRunGA(unittest.TestCase):
    def test_same_seed_same_result(self):
        args = dict(pop_size=10, generations=5, rounds=20, noise=0.05)
        self.assertEqual(run_ga(seed=1, **args), run_ga(seed=1, **args))

    def test_history_and_callback(self):
        seen = []
        res = run_ga(pop_size=11, generations=6, rounds=20, seed=0,
                     on_generation=seen.append)
        self.assertEqual(len(res.history), 6)
        self.assertEqual(seen, res.history)

    def test_best_never_drops_without_randomness(self):
        # Rakipler rastgele değilse elitizm sayesinde en iyi puan düşmez
        res = run_ga(memory=2, pop_size=20, generations=20, rounds=50, seed=0,
                     opponents=[TitForTat(), AlwaysDefect(), AlwaysCooperate()])
        best = [s.best_fitness for s in res.history]
        self.assertEqual(best, sorted(best))

    def test_learns_to_exploit_always_cooperate(self):
        # Hep işbirliği yapana karşı en iyisi hep ihanet: tur başına 5 puan
        res = run_ga(opponents=[AlwaysCooperate()], generations=30, rounds=50, seed=0)
        self.assertAlmostEqual(res.best_fitness, 5.0)

    def test_finds_true_optimum_for_memory_one(self):
        # memory=1 için sadece 32 strateji var; hepsini deneyip GA ile karşılaştır
        opponents = [TitForTat(), AlwaysDefect(), AlwaysCooperate()]
        optimum = max(evaluate_against(LookupStrategy(c), opponents, 50)[0]
                      for c in itertools.product([0, 1], repeat=5))
        res = run_ga(opponents=opponents, generations=30, rounds=50, seed=0)
        self.assertAlmostEqual(res.best_fitness, optimum)

    def test_memory_two(self):
        res = run_ga(memory=2, pop_size=10, generations=3, rounds=20, seed=0)
        self.assertEqual(len(res.best_chromosome), 18)

    def test_bad_parameters(self):
        with self.assertRaises(ValueError):
            run_ga(pop_size=2, tournament_k=3)


if __name__ == "__main__":
    unittest.main()
