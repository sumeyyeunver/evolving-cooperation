"""Genetik algoritma testleri.

Her GA parçasının (seçim, çaprazlama, mutasyon, run_ga) beklendiği gibi
çalıştığını otomatik kontrol eder.

Çalıştırmak için proje klasöründe:  python -m unittest -v
"""

import itertools
import random
import unittest

from ipd import AlwaysCooperate, LookupStrategy, TitForTat, AlwaysDefect, evaluate_against
from ipd.ga import (coevolution_fitness, crossover, mutate, random_chromosome,
                    random_search, run_ga, tournament_selection)


class TestOperators(unittest.TestCase):
    # Seçim, çaprazlama ve mutasyon fonksiyonlarını tek tek test eder

    def test_random_chromosome(self):
        # Doğru uzunlukta ve sadece 0/1'den oluşmalı
        c = random_chromosome(18, random.Random(0))
        self.assertEqual(len(c), 18)
        self.assertTrue(set(c) <= {0, 1})

    def test_selection_picks_best_when_k_is_population(self):
        # k = popülasyon büyüklüğüyse herkes aday olur, en iyisi (3.0) seçilmeli
        pop = [[0], [1], [2]]
        self.assertEqual(tournament_selection(pop, [1.0, 3.0, 2.0], 3, random.Random(0)), [1])

    def test_selection_never_picks_worst_when_k_is_two(self):
        rng = random.Random(0)
        pop = [[0], [1], [2]]
        # k=2 iken en kötü birey her zaman kendinden iyi biriyle eşleşir, asla kazanamaz
        picks = [tournament_selection(pop, [1.0, 3.0, 2.0], 2, rng) for _ in range(200)]
        self.assertNotIn([0], picks)

    def test_crossover_mixes_both_parents(self):
        rng = random.Random(0)
        for _ in range(50):
            # 00000 ve 11111 çaprazlanınca her çocukta iki ebeveynden de gen olmalı
            a, b = crossover([0] * 5, [1] * 5, rng)
            self.assertEqual(len(a), 5)
            self.assertEqual([x + y for x, y in zip(a, b)], [1] * 5)
            self.assertEqual(set(a), {0, 1})  # iki ebeveynden de gen var

    def test_mutation_limits(self):
        # Oran 0 ise hiçbir gen, 1 ise bütün genler değişmeli
        original = [1, 1, 0, 1, 0]
        self.assertEqual(mutate(original, 0.0, random.Random(0)), original)
        self.assertEqual(mutate(original, 1.0, random.Random(0)), [0, 0, 1, 0, 1])
        self.assertEqual(original, [1, 1, 0, 1, 0])  # ebeveyn değişmemeli

    def test_mutation_rate(self):
        # %2 oranla 10.000 genden yaklaşık 200'ü değişmeli
        flipped = sum(mutate([0] * 10000, 0.02, random.Random(0)))
        self.assertTrue(150 < flipped < 250)


class TestRunGA(unittest.TestCase):
    # Algoritmanın bütününü test eder

    def test_same_seed_same_result(self):
        # Aynı seed her zaman aynı sonucu vermeli (deneyler tekrarlanabilsin)
        args = dict(pop_size=10, generations=5, rounds=20, noise=0.05)
        self.assertEqual(run_ga(seed=1, **args), run_ga(seed=1, **args))

    def test_history_and_callback(self):
        # Her nesil kaydedilmeli ve canlı grafik fonksiyonu her nesilde çağrılmalı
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
        # memory=2 ile 18 genlik kromozom üretmeli
        res = run_ga(memory=2, pop_size=10, generations=3, rounds=20, seed=0)
        self.assertEqual(len(res.best_chromosome), 18)

    def test_bad_parameters(self):
        # 2 kişilik popülasyonda 3 kişilik turnuva yapılamaz, hata vermeli
        with self.assertRaises(ValueError):
            run_ga(pop_size=2, tournament_k=3)

    def test_cost_is_recorded(self):
        # Hesaplama maliyeti: fitness hesabı sayısı ve süre kaydedilmeli
        res = run_ga(pop_size=10, generations=4, rounds=20, seed=0)
        self.assertEqual(res.evaluations, 40)   # 10 birey x 4 nesil
        self.assertGreater(res.elapsed_seconds, 0)


class TestRandomSearch(unittest.TestCase):
    # GA ile karşılaştırma için kullanılan rastgele arama

    def test_budget_and_history(self):
        # 100 örnek, 25'lik gruplar -> 4 kayıt; bütçe kadar fitness hesabı
        res = random_search(n_samples=100, batch_size=25, rounds=20, seed=0)
        self.assertEqual(res.evaluations, 100)
        self.assertEqual(len(res.history), 4)
        self.assertEqual(len(res.best_chromosome), 5)

    def test_same_seed_same_result(self):
        args = dict(n_samples=60, rounds=20, noise=0.05)
        self.assertEqual(random_search(seed=3, **args), random_search(seed=3, **args))

    def test_finds_optimum_in_small_space(self):
        # memory=1'de sadece 32 strateji var; 500 rastgele deneme en iyiyi bulmalı
        opponents = [TitForTat(), AlwaysDefect(), AlwaysCooperate()]
        optimum = max(evaluate_against(LookupStrategy(c), opponents, 50)[0]
                      for c in itertools.product([0, 1], repeat=5))
        res = random_search(opponents=opponents, n_samples=500, rounds=50, seed=0)
        self.assertAlmostEqual(res.best_fitness, optimum)



class TestCoevolution(unittest.TestCase):
    # Popülasyon içi turnuva (bireyler birbirleriyle oynar)

    def test_fitness_values(self):
        # Hep ihanet [00000] ve hep işbirliği [11111]: ihanet eden 5, eden 0 alır
        res = coevolution_fitness([[0] * 5, [1] * 5], 1, 10, 0.0, 1, random.Random(0))
        self.assertEqual(res, [(5.0, 0.0), (0.0, 1.0)])

    def test_no_self_play(self):
        # Üç TFT birbirleriyle hep işbirliği yapar: herkes 3 puan, %100 işbirliği
        res = coevolution_fitness([[1, 1, 0, 1, 0]] * 3, 1, 10, 0.0, 1, random.Random(0))
        self.assertEqual(res, [(3.0, 1.0)] * 3)

    def test_run_and_final_population(self):
        res = run_ga(pop_size=10, generations=4, rounds=20, seed=0,
                     fitness_mode="coevolution")
        self.assertEqual(len(res.history), 4)
        self.assertEqual(len(res.final_population), 10)
        self.assertEqual(res.evaluations, 40)

    def test_same_seed_same_result(self):
        args = dict(pop_size=8, generations=3, rounds=20, noise=0.05,
                    fitness_mode="coevolution")
        self.assertEqual(run_ga(seed=2, **args), run_ga(seed=2, **args))

    def test_bad_mode(self):
        with self.assertRaises(ValueError):
            run_ga(fitness_mode="yanlis")


if __name__ == "__main__":
    unittest.main()
