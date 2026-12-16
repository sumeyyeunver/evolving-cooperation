"""Deney 1: Gürültü (Noise) Etkisi — 0.0, 0.01, 0.05.

Amaç: Yanlışlıkla hamle yapma (gürültü) olasılığı arttıkça evrimleşen
stratejilerin ortalama puanı, işbirliği oranı ve baskın kromozom yapısı
nasıl değişiyor?

Çalıştırma (repo ana klasöründen):
    python3 -m experiments.exp1_noise
"""

from __future__ import annotations

from collections import Counter
import matplotlib.pyplot as plt

from ipd.ga import run_ga
from experiments.utils import (
    DEFAULT_SEEDS,
    RESULTS_DIR,
    chromosome_to_str,
    ensure_results_dir,
    save_csv,
    summarize,
)

NOISE_LEVELS = [0.0, 0.01, 0.05]


def run_experiment(seeds: list[int] = DEFAULT_SEEDS) -> None:
    raw_rows = []
    summary_rows = []

    print("=== Deney 1: Gürültü (Noise) Analizi ===")
    print(f"Seviyeler: {NOISE_LEVELS} | Seed sayısı: {len(seeds)}\n")

    for noise in NOISE_LEVELS:
        fitnesses = []
        coops = []
        chromosomes = []

        # Gürültülü ortamda şans etkisini azaltmak için tekrar sayısını artırıyoruz
        reps = 3 if noise > 0 else 1

        for seed in seeds:
            res = run_ga(
                memory=1,
                noise=noise,
                repetitions=reps,
                seed=seed,
            )
            chrom_str = chromosome_to_str(res.best_chromosome)
            fitnesses.append(res.best_fitness)
            coops.append(res.best_coop * 100.0)  # yüzde olarak
            chromosomes.append(chrom_str)

            raw_rows.append({
                "noise": noise,
                "seed": seed,
                "best_fitness": round(res.best_fitness, 4),
                "best_coop_pct": round(res.best_coop * 100.0, 2),
                "best_chromosome": chrom_str,
                "strategy_desc": res.best_strategy.describe(),
            })

        fit_stats = summarize(fitnesses)
        coop_stats = summarize(coops)
        most_common_chrom, count = Counter(chromosomes).most_common(1)[0]

        summary_rows.append({
            "noise": noise,
            "n": fit_stats["n"],
            "fitness_mean": round(fit_stats["mean"], 4),
            "fitness_std": round(fit_stats["std"], 4),
            "fitness_ci95": round(fit_stats["ci95"], 4),
            "coop_mean_pct": round(coop_stats["mean"], 2),
            "coop_std_pct": round(coop_stats["std"], 2),
            "coop_ci95_pct": round(coop_stats["ci95"], 2),
            "most_common_chromosome": f"{most_common_chrom} ({count}/{len(seeds)})",
        })

        print(
            f"Noise={noise:<4} | Puan: {fit_stats['mean']:.3f} ± {fit_stats['ci95']:.3f} "
            f"(sd={fit_stats['std']:.3f}) | "
            f"İşbirliği: %{coop_stats['mean']:.1f} ± {coop_stats['ci95']:.1f} | "
            f"Baskın: {most_common_chrom} ({count}/{len(seeds)})"
        )

    save_csv(
        "exp1_noise_raw.csv",
        ["noise", "seed", "best_fitness", "best_coop_pct", "best_chromosome", "strategy_desc"],
        raw_rows,
    )
    save_csv(
        "exp1_noise_summary.csv",
        [
            "noise", "n",
            "fitness_mean", "fitness_std", "fitness_ci95",
            "coop_mean_pct", "coop_std_pct", "coop_ci95_pct",
            "most_common_chromosome",
        ],
        summary_rows,
    )

    plot_results(summary_rows)


def plot_results(summary_rows: list[dict]) -> None:
    ensure_results_dir()
    labels = [f"%{int(r['noise'] * 100)}" for r in summary_rows]
    x = range(len(labels))

    fit_means = [r["fitness_mean"] for r in summary_rows]
    fit_cis = [r["fitness_ci95"] for r in summary_rows]

    coop_means = [r["coop_mean_pct"] for r in summary_rows]
    coop_cis = [r["coop_ci95_pct"] for r in summary_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # Sol grafik: Ortalama Puan
    ax1.bar(x, fit_means, yerr=fit_cis, capsize=6, color="#4C72B0", alpha=0.88, width=0.55)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel("Gürültü Oranı (Noise)")
    ax1.set_ylabel("Tur Başına Ortalama Puan (0–5)")
    ax1.set_title("Gürültüye Göre Ortalama Puan (%95 GA)")
    ax1.set_ylim(0, 3.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # Sağ grafik: İşbirliği Oranı
    ax2.bar(x, coop_means, yerr=coop_cis, capsize=6, color="#55A868", alpha=0.88, width=0.55)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_xlabel("Gürültü Oranı (Noise)")
    ax2.set_ylabel("İşbirliği Oranı (%)")
    ax2.set_title("Gürültüye Göre İşbirliği Oranı (%95 GA)")
    ax2.set_ylim(0, 100)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    out_path = RESULTS_DIR / "exp1_noise.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Grafik kaydedildi: {out_path}")


if __name__ == "__main__":
    run_experiment()