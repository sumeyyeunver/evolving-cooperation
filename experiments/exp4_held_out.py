"""Deney 4: Held-Out Test — Eğitim Rakipleri vs. Görmediği Rakipler.

Amaç: Genetik algoritmanın bulduğu strateji sadece eğitimdeki rakiplere mi
uyum sağlıyor (overfitting / ezberleme), yoksa eğitim sırasında hiç görmediği
yeni stratejilere karşı da yüksek puan ve işbirliği üretebiliyor mu (genelleme)?

Çalıştırma (repo ana klasöründen):
    python3 -m experiments.exp4_held_out
"""

from __future__ import annotations

import random
from collections import Counter
import matplotlib.pyplot as plt

from ipd import baseline_strategies, evaluate_against
from ipd.ga import run_ga
from experiments.utils import (
    DEFAULT_SEEDS,
    RESULTS_DIR,
    chromosome_to_str,
    ensure_results_dir,
    save_csv,
    summarize,
)

# Eğitim kümesine dahil edilecek 4 temel rakip arketipi (sınıf adına göre)
TRAIN_KEYS = ("alwayscooperate", "alwaysdefect", "titfortat", "random")


def split_opponents() -> tuple[list, list]:
    """7 hazır stratejiyi eğitim (4) ve held-out test (3) olarak iki ayrı kümeye böler.

    Eğitim: AlwaysCooperate, AlwaysDefect, TitForTat, RandomStrategy
    Held-Out Test: TitForTwoTats, GrimTrigger, Pavlov
    """
    all_strats = baseline_strategies()
    train_ops = []
    test_ops = []

    for s in all_strats:
        name = type(s).__name__.lower()
        # 'two not in name': TitForTwoTats'ın yanlışlıkla eğitim kümesine girmesini önleyen savunmacı kontrol
        if any(name == k or name.startswith(k) for k in TRAIN_KEYS) and "two" not in name:
            train_ops.append(s)
        else:
            test_ops.append(s)

    return train_ops, test_ops


def run_experiment(seeds: list[int] | None = None) -> None:
    """GA'yı yalnızca eğitim rakipleriyle eğitir, en iyi stratejiyi held-out rakiplerde test eder."""
    if seeds is None:
        seeds = DEFAULT_SEEDS

    train_ops, test_ops = split_opponents()
    train_names = [type(s).__name__ for s in train_ops]
    test_names = [type(s).__name__ for s in test_ops]

    print("=== Deney 4: Held-Out (Genelleme) Testi ===")
    print(f"Eğitim rakipleri ({len(train_ops)}): {', '.join(train_names)}")
    print(f"Test rakipleri   ({len(test_ops)}): {', '.join(test_names)}")
    print(f"Seed sayısı: {len(seeds)}\n")

    raw_rows = []
    train_fits, train_coops = [], []  # Eğitim kümesindeki puan ve işbirliği yüzdeleri
    test_fits, test_coops = [], []    # Hiç görmediği (held-out) kümedeki puan ve işbirliği yüzdeleri
    chromosomes = []                  # Her seed'de evrimleşen en iyi kromozomlar

    for seed in seeds:
        # 1. Aşama (Eğitim): Ajanları yalnızca 4 eğitim rakibine karşı evrimleştir
        res = run_ga(
            memory=1,
            opponents=train_ops,
            rounds=200,
            noise=0.0,
            seed=seed,
        )

        # 2. Aşama (Held-Out Test): Evrimleşen en iyi stratejiyi hiç görmediği 3 rakibe karşı değerlendir.
        # seed + 1000 ile eğitimden bağımsız ama tekrar üretilebilir bir rastgelelik akışı oluşturulur.
        # repetitions=10, test kümesinde rastgelelik/gürültü olması hâlinde kararlı ölçüm sağlar.
        eval_rng = random.Random(seed + 1000)
        test_fit, test_coop = evaluate_against(
            res.best_strategy,
            test_ops,
            rounds=200,
            noise=0.0,
            repetitions=10,
            rng=eval_rng,
        )

        chrom_str = chromosome_to_str(res.best_chromosome)
        train_fits.append(res.best_fitness)
        train_coops.append(res.best_coop * 100.0)
        test_fits.append(test_fit)
        test_coops.append(test_coop * 100.0)
        chromosomes.append(chrom_str)

        # Her seed için eğitim ve test performansını yan yana ham tabloya kaydet
        raw_rows.append({
            "seed": seed,
            "best_chromosome": chrom_str,
            "train_fitness": round(res.best_fitness, 4),
            "train_coop_pct": round(res.best_coop * 100.0, 2),
            "test_fitness": round(test_fit, 4),
            "test_coop_pct": round(test_coop * 100.0, 2),
            "strategy_desc": res.best_strategy.describe(),
        })

    # 10 seed içinde en sık ortaya çıkan (baskın) kromozomu bul
    most_common_chrom, count = Counter(chromosomes).most_common(1)[0]

    # Eğitim ve Held-Out kümeleri için ortalama, std ve %95 güven aralığını ayrı ayrı özetle
    summary_rows = []
    for split_name, fits, coops in [
        ("Eğitim (Train)", train_fits, train_coops),
        ("Görmediği (Held-Out)", test_fits, test_coops),
    ]:
        f_stat = summarize(fits)
        c_stat = summarize(coops)
        summary_rows.append({
            "split": split_name,
            "n": f_stat["n"],
            "fitness_mean": round(f_stat["mean"], 4),
            "fitness_std": round(f_stat["std"], 4),
            "fitness_ci95": round(f_stat["ci95"], 4),
            "coop_mean_pct": round(c_stat["mean"], 2),
            "coop_std_pct": round(c_stat["std"], 2),
            "coop_ci95_pct": round(c_stat["ci95"], 2),
            "most_common_chromosome": f"{most_common_chrom} ({count}/{len(seeds)})",
        })
        print(
            f"{split_name:<22} | Puan: {f_stat['mean']:.3f} ± {f_stat['ci95']:.3f} "
            f"(sd={f_stat['std']:.3f}) | "
            f"İşbirliği: %{c_stat['mean']:.1f} ± {c_stat['ci95']:.1f}"
        )

    print(f"\nBaskın kromozom: {most_common_chrom} ({count}/{len(seeds)})")

    # Ham ve özet sonuçları results/ klasörüne CSV olarak kaydet
    save_csv(
        "exp4_held_out_raw.csv",
        [
            "seed", "best_chromosome",
            "train_fitness", "train_coop_pct",
            "test_fitness", "test_coop_pct",
            "strategy_desc",
        ],
        raw_rows,
    )
    save_csv(
        "exp4_held_out_summary.csv",
        [
            "split", "n",
            "fitness_mean", "fitness_std", "fitness_ci95",
            "coop_mean_pct", "coop_std_pct", "coop_ci95_pct",
            "most_common_chromosome",
        ],
        summary_rows,
    )

    # Eğitim vs. Held-Out karşılaştırma grafiğini çiz
    plot_results(summary_rows)


def plot_results(summary_rows: list[dict]) -> None:
    """Eğitim ve held-out kümelerindeki ortalama puan ve işbirliği oranını çizer."""
    ensure_results_dir()
    labels = [r["split"] for r in summary_rows]
    x = list(range(len(labels)))

    fit_means = [r["fitness_mean"] for r in summary_rows]
    fit_cis = [r["fitness_ci95"] for r in summary_rows]

    coop_means = [r["coop_mean_pct"] for r in summary_rows]
    coop_cis = [r["coop_ci95_pct"] for r in summary_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.5))

    # --- Sol grafik: Eğitim vs. Held-Out Ortalama Puan ---
    ax1.bar(x, fit_means, yerr=fit_cis, capsize=6, color=["#4C72B0", "#DD8452"], alpha=0.88, width=0.45)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel("Değerlendirme Kümesi")
    ax1.set_ylabel("Tur Başına Ortalama Puan (0–5)")
    ax1.set_title("Eğitim vs. Held-Out Ortalama Puan (%95 Güven Aralığı)")
    ax1.set_ylim(0, 3.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    for i, (mean, ci) in enumerate(zip(fit_means, fit_cis)):
        ax1.text(i, mean + ci + 0.08, f"{mean:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # --- Sağ grafik: Eğitim vs. Held-Out İşbirliği Oranı (%) ---
    ax2.bar(x, coop_means, yerr=coop_cis, capsize=6, color=["#55A868", "#8172B3"], alpha=0.88, width=0.45)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_xlabel("Değerlendirme Kümesi")
    ax2.set_ylabel("İşbirliği Oranı (%)")
    ax2.set_title("Eğitim vs. Held-Out İşbirliği Oranı (%95 Güven Aralığı)")
    ax2.set_ylim(0, 105)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    for i, (mean, ci) in enumerate(zip(coop_means, coop_cis)):
        ax2.text(i, mean + ci + 2.5, f"%{mean:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    out_path = RESULTS_DIR / "exp4_held_out.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Grafik kaydedildi: {out_path}")


if __name__ == "__main__":
    run_experiment()