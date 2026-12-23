"""Oyun motoru ve stratejiler için testler.

Çalıştırmak için proje klasöründe:  python -m unittest -v
"""

import random
import unittest

from ipd import (C, D, play_match, round_robin, evaluate_against,
                 LookupStrategy, KNOWN_MEMORY_ONE, chromosome_length,
                 AlwaysCooperate, AlwaysDefect, TitForTat, TitForTwoTats,
                 GrimTrigger, Pavlov, RandomStrategy, baseline_strategies,
                 behavior_traits)


class TestGame(unittest.TestCase):
    def test_payoffs(self):
        r = play_match(AlwaysCooperate(), AlwaysCooperate(), rounds=10)
        self.assertEqual((r.score1, r.score2), (30, 30))
        r = play_match(AlwaysDefect(), AlwaysCooperate(), rounds=10)
        self.assertEqual((r.score1, r.score2), (50, 0))
        r = play_match(AlwaysDefect(), AlwaysDefect(), rounds=10)
        self.assertEqual((r.score1, r.score2), (10, 10))

    def test_tft_vs_alld(self):
        # TFT ilk turda kaybeder (0-5), sonra hep DD (1-1)
        r = play_match(TitForTat(), AlwaysDefect(), rounds=200)
        self.assertEqual(r.score1, 199)
        self.assertEqual(r.score2, 204)
        self.assertEqual(r.coop1, 1)

    def test_noise_zero_is_deterministic(self):
        a = play_match(TitForTat(), Pavlov(), 100, 0.0, random.Random(1))
        b = play_match(TitForTat(), Pavlov(), 100, 0.0, random.Random(2))
        self.assertEqual(a.history1, b.history1)

    def test_noise_changes_moves(self):
        r = play_match(AlwaysCooperate(), AlwaysCooperate(), 1000, 0.1,
                       random.Random(0))
        self.assertTrue(0.85 < r.coop_rate1 < 0.95)

    def test_seed_reproducible(self):
        a = play_match(RandomStrategy(), TitForTat(), 50, 0.05, random.Random(7))
        b = play_match(RandomStrategy(), TitForTat(), 50, 0.05, random.Random(7))
        self.assertEqual(a.history1, b.history1)


class TestStrategies(unittest.TestCase):
    def test_grim_never_forgives(self):
        s = GrimTrigger()
        self.assertEqual(s.move([C, C, C], [C, D, C], None), D)

    def test_tf2t(self):
        s = TitForTwoTats()
        self.assertEqual(s.move([C], [D], None), C)
        self.assertEqual(s.move([C, C], [D, D], None), D)

    def test_pavlov(self):
        s = Pavlov()
        self.assertEqual(s.move([C], [C], None), C)  # kazandı, devam
        self.assertEqual(s.move([C], [D], None), D)  # kaybetti, değiştir
        self.assertEqual(s.move([D], [C], None), D)  # kazandı, devam
        self.assertEqual(s.move([D], [D], None), C)  # kaybetti, değiştir

    def test_lookup_matches_known_strategies(self):
        """Kromozomlu TFT/Pavlov/ALLC/ALLD, elle yazılmış hâlleriyle aynı oynamalı."""
        pairs = {
            "TitForTat": TitForTat(),
            "Pavlov": Pavlov(),
            "AlwaysCooperate": AlwaysCooperate(),
            "AlwaysDefect": AlwaysDefect(),
        }
        for name, hand in pairs.items():
            evo = LookupStrategy(KNOWN_MEMORY_ONE[name])
            for opp in baseline_strategies():
                a = play_match(evo, opp, 100, 0.0, random.Random(3))
                b = play_match(hand, opp, 100, 0.0, random.Random(3))
                self.assertEqual(a.history1, b.history1, f"{name} vs {opp.name}")

    def test_memory_two(self):
        self.assertEqual(chromosome_length(1), 5)
        self.assertEqual(chromosome_length(2), 18)
        # Son iki turda rakip ihanet ettiyse ihanet, yoksa işbirliği (TF2T benzeri)
        genes = [1, 1] + [0] * 16
        for idx in range(16):
            opp_prev, opp_last = (idx >> 2) & 1, idx & 1
            genes[2 + idx] = 0 if (opp_prev and opp_last) else 1
        evo = LookupStrategy(genes, memory=2)
        for opp in baseline_strategies():
            a = play_match(evo, opp, 100, 0.0, random.Random(5))
            b = play_match(TitForTwoTats(), opp, 100, 0.0, random.Random(5))
            self.assertEqual(a.history1, b.history1, opp.name)

    def test_behavior_traits(self):
        # TFT: iyi niyetli, misilleme yapar, affeder
        t = behavior_traits(KNOWN_MEMORY_ONE["TitForTat"])
        self.assertTrue(t["iyi_niyetli"] and t["misilleme"] and t["affedici"])
        self.assertEqual(t["benzedigi"], "TitForTat")
        # Grim benzeri [1,1,0,0,0]: misilleme yapar ama affetmez
        g = behavior_traits([1, 1, 0, 0, 0])
        self.assertTrue(g["misilleme"])
        self.assertFalse(g["affedici"])
        # AlwaysCooperate ihanete karşılık vermez
        self.assertFalse(behavior_traits([1, 1, 1, 1, 1])["misilleme"])

    def test_wrong_length_raises(self):
        with self.assertRaises(ValueError):
            LookupStrategy([1, 0, 1])


class TestTournament(unittest.TestCase):
    def test_round_robin_shape_and_symmetry(self):
        strats = baseline_strategies()
        res = round_robin(strats, rounds=50, repetitions=2, seed=0)
        n = len(strats)
        self.assertEqual(len(res.score_matrix), n)
        # Her eşleşmede iki tarafın puan toplamı 0 ile 10 arasında olmalı
        for i in range(n):
            for j in range(n):
                if i != j:
                    total = res.score_matrix[i][j] + res.score_matrix[j][i]
                    self.assertTrue(0 <= total <= 10)

    def test_known_values(self):
        res = round_robin([AlwaysCooperate(), AlwaysDefect()], rounds=10,
                          repetitions=1, seed=0)
        self.assertAlmostEqual(res.mean_scores[0], 0.0)
        self.assertAlmostEqual(res.mean_scores[1], 5.0)

    def test_evaluate_against(self):
        score, coop = evaluate_against(AlwaysDefect(),
                                       [AlwaysCooperate(), AlwaysDefect()],
                                       rounds=10)
        self.assertAlmostEqual(score, 3.0)  # (5 + 1) / 2
        self.assertAlmostEqual(coop, 0.0)


if __name__ == "__main__":
    unittest.main()
