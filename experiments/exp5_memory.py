"""Deney 5: Memory-1 vs. Memory-2 Karşılaştırması.

Amaç: Yalnızca son 1 tura bakmak (5 gen, 2^5 = 32 olası strateji) ile
son 2 tura bakmak (18 gen, 2^18 = 262.144 olası strateji) arasında
ortalama puan, işbirliği oranı ve yakınsama kararlılığı açısından
nasıl bir fark oluştuğunu incelemek.

Çalıştırma (repo ana klasöründen):
    python3 -m experiments.exp5_memory
"""

from __future__ import annotations

from collections import Counter
import matplotlib.pyplot as plt

from ipd.ga import run_ga
from ipd.strategies import chromosome_length
from experiments.utils import (
    DEFAULT_SEEDS,
    RESULTS_DIR,
    chromosome_to_str,
    ensure_results_dir,
    save_csv,
    summarize,
)

# Karşılaştırılacak bellek derinlikleri: son 1 tur (Memory-1) ve son 2 tur (Memory-2)
MEMORY_LEVELS = [1, 2]


def run_experiment(seeds: list[int] | None = None) -> None:
    """Memory-1 ve Memory-2 için GA'yı çoklu seed ile koşturur, CSV ve grafik üretir."""
    if seeds is None:
        seeds = DEFAULT_SEEDS

    raw_rows = []      # Her (memory, seed) çiftinin tekil ham sonuçları
    summary_rows = []  # Bellek seviyesine göre özet istatistikler (mean, std, ci95)

    print("=== Deney 5: Memory-1 vs. Memory-2 Karşılaştırması ===")
    print(f"Hafıza seviyeleri: {MEMORY_LEVELS} | Seed sayısı: {len(seeds)}\n")

    for mem in MEMORY_LEVELS:
        # Gen uzunluğunu doğrudan ipd.strategies'den al (Memory-1 -> 5 gen, Memory-2 -> 18 gen)
        n_genes = chromosome_length(mem)
        search_space = 2 ** n_genes

        fitnesses = []    # Her seed'in en iyi tur başına ortalama puanı
        coops = []        # Her seed'in işbirliği oranı (%)
        chromosomes = []  # Her seed'de evrimleşen en iyi kromozom bit dizisi

        for seed in seeds:
            # Kontrollü deney: Sadece bellek derinliği (memory) değişir;
            # oyun uzunluğu (rounds=200), gürültü (noise=0.0) ve rakip havuzu sabittir.
            res = run_ga(
                memory=mem,
                rounds=200,
                noise=0.0,
                seed=seed,
            )

            chrom_str = chromosome_to_str(res.best_chromosome)
            fitnesses.append(res.best_fitness)
            coops.append(res.best_coop * 100.0)  # 0-1 oranını yüzdeye çevir
            chromosomes.append(chrom_str)

            # Not: 18 bitlik Memory-2 açıklamaları çok uzun olacağından ham CSV'de
            # yalnızca kromozom bit dizisi (best_chromosome) saklanır.
            raw_rows.append({
                "memory": mem,
                "n_genes": n_genes,
                "seed": seed,
                "best_fitness": round(res.best_fitness, 4),
                "best_coop_pct": round(res.best_coop * 100.0, 2),
                "best_chromosome": chrom_str,
            })

        # 10 seed üzerinden ortalama, örneklem standart sapması ve %95 güven aralığını hesapla
        fit_stats = summarize(fitnesses)
        coop_stats = summarize(coops)

        # 10 koşum içinde en sık ortaya çıkan kromozomu bul.
        # Memory-2'de arama uzayı çok büyük ve erişilmeyen (nötr) genler olduğu için
        # aynı puanı alan farklı bit dizileri çıkabilir (düşük yakınsama sıklığı).
        most_common_chrom, count = Counter(chromosomes).most_common(1)[0]

        summary_rows.append({
            "memory": mem,
            "n_genes": n_genes,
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
            f"Memory-{mem} ({n_genes:>2} gen, {search_space:,} strateji) | "
            f"Puan: {fit_stats['mean']:.3f} ± {fit_stats['ci95']:.3f} (sd={fit_stats['std']:.3f}) | "
            f"İşbirliği: %{coop_stats['mean']:.1f} ± {coop_stats['ci95']:.1f} | "
            f"Baskın: {most_common_chrom} ({count}/{len(seeds)})"
        )

    # Ham ve özet sonuçları results/ klasörüne CSV olarak kaydet
    save_csv(
        "exp5_memory_raw.csv",
        ["memory", "n_genes", "seed", "best_fitness", "best_coop_pct", "best_chromosome"],
        raw_rows,
    )
    save_csv(
        "exp5_memory_summary.csv",
        [
            "memory", "n_genes", "n",
            "fitness_mean", "fitness_std", "fitness_ci95",
            "coop_mean_pct", "coop_std_pct", "coop_ci95_pct",
            "most_common_chromosome",
        ],
        summary_rows,
    )

    # Özet istatistiklerden iki panelli karşılaştırma grafiğini çiz
    plot_results(summary_rows)


def plot_results(summary_rows: list[dict]) -> None:
    """Memory-1 ve Memory-2 için ortalama puan ve işbirliği oranını (%95 güven aralığıyla) çizer."""
    ensure_results_dir()
    labels = [f"Memory-{r['memory']}\n({r['n_genes']} gen)" for r in summary_rows]
    x = list(range(len(labels)))

    fit_means = [r["fitness_mean"] for r in summary_rows]
    fit_cis = [r["fitness_ci95"] for r in summary_rows]

    coop_means = [r["coop_mean_pct"] for r in summary_rows]
    coop_cis = [r["coop_ci95_pct"] for r in summary_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))

    # --- Sol grafik: Tur Başına Ortalama Puan ---
    ax1.bar(x, fit_means, yerr=fit_cis, capsize=6, color=["#4C72B0", "#C44E52"], alpha=0.88, width=0.45)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel("Hafıza Derinliği")
    ax1.set_ylabel("Tur Başına Ortalama Puan (0–5)")
    ax1.set_title("Hafıza Derinliğine Göre Ortalama Puan (%95 Güven Aralığı)")
    ax1.set_ylim(0, 3.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # Yakın puanları net göstermek için 3 ondalık basamakla değer etiketi ekle
    for i, (mean, ci) in enumerate(zip(fit_means, fit_cis)):
        ax1.text(i, mean + ci + 0.08, f"{mean:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # --- Sağ grafik: İşbirliği Oranı (%) ---
    ax2.bar(x, coop_means, yerr=coop_cis, capsize=6, color=["#55A868", "#8172B3"], alpha=0.88, width=0.45)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_xlabel("Hafıza Derinliği")
    ax2.set_ylabel("İşbirliği Oranı (%)")
    ax2.set_title("Hafıza Derinliğine Göre İşbirliği Oranı (%95 Güven Aralığı)")
    ax2.set_ylim(0, 105)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    for i, (mean, ci) in enumerate(zip(coop_means, coop_cis)):
        ax2.text(i, mean + ci + 2.5, f"%{mean:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    out_path = RESULTS_DIR / "exp5_memory.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Grafik kaydedildi: {out_path}")


if __name__ == "__main__":
    run_experiment()