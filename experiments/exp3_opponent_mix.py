"""Deney 3: Rakip Karışımı (Opponent Mix) — Az, Orta ve Çok İhanetçi Ortamlar.

Amaç: Popülasyondaki bencil strateji (AlwaysDefect) oranı arttıkça
evrimleşen ajanlar hâlâ işbirliğini koruyabiliyor mu, yoksa belirli bir eşikten
sonra bencil/savunmacı davranışlara mı kayıyor?

Çalıştırma (repo ana klasöründen):
    python3 -m experiments.exp3_opponent_mix
"""

from __future__ import annotations

import copy
from collections import Counter
import matplotlib.pyplot as plt

from ipd import baseline_strategies
from ipd.ga import run_ga
from experiments.utils import (
    DEFAULT_SEEDS,
    RESULTS_DIR,
    chromosome_to_str,
    ensure_results_dir,
    save_csv,
    summarize,
)


def build_opponent_mixes() -> list[tuple[str, list]]:
    """Hazır stratejilerden 3 farklı AlwaysDefect oranına sahip rakip havuzu üretir."""
    base = baseline_strategies()

    # Hazır stratejiler arasından AlwaysDefect'i sınıf adından ayır
    defectors = [s for s in base if "defect" in type(s).__name__.lower()]
    others = [s for s in base if "defect" not in type(s).__name__.lower()]

    if not defectors:
        raise RuntimeError("baseline_strategies() içinde AlwaysDefect bulunamadı.")

    all_d = defectors[0]

    # Not: Her rakip için copy.deepcopy() kullanılarak bağımsız nesne kopyaları oluşturulur.
    # Böylece durum tutan (stateful) stratejilerde geçmiş hamlelerin birbirine karışması önlenir.

    # 1. Az ihanetçi (~%14): Standart 7 strateji (1 AlwaysDefect + 6 diğer strateji -> 1/7 ≈ %14.3)
    low_defect = [copy.deepcopy(s) for s in base]

    # 2. Dengeli (%50): 6 diğer strateji + 6 AlwaysDefect (toplam 12 rakip -> 6/12 = %50)
    balanced = [copy.deepcopy(s) for s in others] + [copy.deepcopy(all_d) for _ in range(len(others))]

    # 3. Çok ihanetçi (%80): İlk 2 diğer strateji + 8 AlwaysDefect (toplam 10 rakip -> 8/10 = %80)
    high_defect = [copy.deepcopy(s) for s in others[:2]] + [copy.deepcopy(all_d) for _ in range(8)]

    return [
        ("Az İhanetçi (%14)", low_defect),
        ("Dengeli (%50)", balanced),
        ("Çok İhanetçi (%80)", high_defect),
    ]


def run_experiment(seeds: list[int] | None = None) -> None:
    """Farklı ihanetçi oranlarında GA'yı çoklu seed ile koşturur, CSV ve grafik üretir."""
    if seeds is None:
        seeds = DEFAULT_SEEDS

    mixes = build_opponent_mixes()
    raw_rows = []      # Her (karışım, seed) çiftinin tekil ham sonuçları
    summary_rows = []  # Ortam bazında özet istatistikler (mean, std, ci95)

    print("=== Deney 3: Rakip Karışımı (Opponent Mix) Analizi ===")
    print(f"Ortam sayısı: {len(mixes)} | Seed sayısı: {len(seeds)}\n")

    for mix_name, opponents in mixes:
        # Deneyin şeffaflığı için o ortamdaki rakip dağılımını ekrana yazdır
        opp_counts = Counter(type(o).__name__ for o in opponents)
        opp_summary = ", ".join(f"{name}x{cnt}" for name, cnt in opp_counts.items())
        print(f"[{mix_name}] Rakipler ({len(opponents)}): {opp_summary}")

        fitnesses = []    # O ortamda her seed'in en iyi tur başına ortalama puanı
        coops = []        # O ortamda her seed'in işbirliği oranı (%)
        chromosomes = []  # Her seed'de evrimleşen en iyi 5-bitlik kromozomlar

        for seed in seeds:
            # Kontrollü deney: Sadece rakip havuzu (opponents) değişir;
            # bellek (memory=1), oyun uzunluğu (rounds=200) ve gürültü (noise=0.0) sabittir.
            res = run_ga(
                memory=1,
                opponents=opponents,
                rounds=200,
                noise=0.0,
                seed=seed,
            )

            chrom_str = chromosome_to_str(res.best_chromosome)
            fitnesses.append(res.best_fitness)
            coops.append(res.best_coop * 100.0)  # 0-1 oranını yüzdeye çevir
            chromosomes.append(chrom_str)

            # Detaylı inceleme için her seed'in sonucunu ham tabloya ekle
            raw_rows.append({
                "mix": mix_name,
                "opponent_count": len(opponents),
                "seed": seed,
                "best_fitness": round(res.best_fitness, 4),
                "best_coop_pct": round(res.best_coop * 100.0, 2),
                "best_chromosome": chrom_str,
                "strategy_desc": res.best_strategy.describe(),
            })

        # 10 seed üzerinden ortalama, örneklem standart sapması ve %95 güven aralığını hesapla
        fit_stats = summarize(fitnesses)
        coop_stats = summarize(coops)

        # En sık ortaya çıkan (baskın) kromozomu ve 10 denemedeki sıklığını bul
        most_common_chrom, count = Counter(chromosomes).most_common(1)[0]

        summary_rows.append({
            "mix": mix_name,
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
            f"{mix_name:<20} | Puan: {fit_stats['mean']:.3f} ± {fit_stats['ci95']:.3f} "
            f"(sd={fit_stats['std']:.3f}) | "
            f"İşbirliği: %{coop_stats['mean']:.1f} ± {coop_stats['ci95']:.1f} | "
            f"Baskın: {most_common_chrom} ({count}/{len(seeds)})\n"
        )

    # Ham ve özet sonuçları CSV olarak kaydet
    save_csv(
        "exp3_opponent_mix_raw.csv",
        ["mix", "opponent_count", "seed", "best_fitness", "best_coop_pct", "best_chromosome", "strategy_desc"],
        raw_rows,
    )
    save_csv(
        "exp3_opponent_mix_summary.csv",
        [
            "mix", "n",
            "fitness_mean", "fitness_std", "fitness_ci95",
            "coop_mean_pct", "coop_std_pct", "coop_ci95_pct",
            "most_common_chromosome",
        ],
        summary_rows,
    )

    # Özet istatistiklerden iki panelli karşılaştırma grafiğini çiz
    plot_results(summary_rows)


def plot_results(summary_rows: list[dict]) -> None:
    """Rakip karışımlarına göre ortalama puan ve işbirliği oranını (%95 güven aralığıyla) çizer."""
    ensure_results_dir()
    labels = [r["mix"] for r in summary_rows]
    x = list(range(len(labels)))

    fit_means = [r["fitness_mean"] for r in summary_rows]
    fit_cis = [r["fitness_ci95"] for r in summary_rows]

    coop_means = [r["coop_mean_pct"] for r in summary_rows]
    coop_cis = [r["coop_ci95_pct"] for r in summary_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    # --- Sol grafik: Tur Başına Ortalama Puan ---
    ax1.bar(x, fit_means, yerr=fit_cis, capsize=6, color="#4C72B0", alpha=0.88, width=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel("Rakip Karışımı")
    ax1.set_ylabel("Tur Başına Ortalama Puan (0–5)")
    ax1.set_title("Rakip Karışımına Göre Ortalama Puan (%95 Güven Aralığı)")
    ax1.set_ylim(0, 3.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    for i, (mean, ci) in enumerate(zip(fit_means, fit_cis)):
        ax1.text(i, mean + ci + 0.08, f"{mean:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # --- Sağ grafik: İşbirliği Oranı (%) ---
    ax2.bar(x, coop_means, yerr=coop_cis, capsize=6, color="#55A868", alpha=0.88, width=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_xlabel("Rakip Karışımı")
    ax2.set_ylabel("İşbirliği Oranı (%)")
    ax2.set_title("Rakip Karışımına Göre İşbirliği Oranı (%95 Güven Aralığı)")
    ax2.set_ylim(0, 105)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    for i, (mean, ci) in enumerate(zip(coop_means, coop_cis)):
        ax2.text(i, mean + ci + 2.5, f"%{mean:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    out_path = RESULTS_DIR / "exp3_opponent_mix.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Grafik kaydedildi: {out_path}")


if __name__ == "__main__":
    run_experiment()