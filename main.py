"""Hazır stratejilerle örnek bir round-robin turnuvası koşar.

Kullanım:
    python main.py
    python main.py --rounds 200 --noise 0.05 --repetitions 10 --seed 42
"""

import argparse
import os

from ipd import baseline_strategies, round_robin


def main():
    parser = argparse.ArgumentParser(description="IPD round-robin turnuvası")
    parser.add_argument("--rounds", type=int, default=200, help="maç başına tur sayısı")
    parser.add_argument("--noise", type=float, default=0.0, help="hamle hatası olasılığı (0-1)")
    parser.add_argument("--repetitions", type=int, default=5, help="her eşleşmenin tekrar sayısı")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csv", default="results/baseline_tournament.csv")
    args = parser.parse_args()

    res = round_robin(baseline_strategies(), rounds=args.rounds, noise=args.noise,
                      repetitions=args.repetitions, seed=args.seed)
    res.print_table()

    os.makedirs(os.path.dirname(args.csv), exist_ok=True)
    res.to_csv(args.csv)
    print(f"\nSonuçlar kaydedildi: {args.csv}")


if __name__ == "__main__":
    main()
