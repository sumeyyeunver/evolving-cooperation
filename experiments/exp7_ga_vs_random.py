"""Deney 7: Genetik Algoritma vs. Rastgele Arama (Ablation).

Amaç: Evrimin (seçim, çaprazlama, mutasyon) gerçekten işe yarayıp yaramadığını
görmek. Rastgele arama aynı sayıda kromozom dener ama evrim yapmaz. GA ondan
daha iyi değilse, evrim bir şey katmıyor demektir.

Adil karşılaştırma için:
    - Aynı bütçe: GA 50 birey x 100 nesil = 5000 fitness hesabı yapar,
      rastgele arama da 5000 rastgele kromozom dener.
    - En iyiyi seçme adımı ikisinde de aynı (ipd.ga.pick_best).
    - Bulunan stratejiler, aramada kullanılmayan ayrı bir rastgelelikle
      100'er maç tekrar ölçülür (bağımsız değerlendirme).

Beklenti: memory-1'de sadece 32 strateji var, 5000 rastgele deneme hepsini
bulur, yani fark çıkmamalı. memory-2'de 262.144 strateji var, 5000 deneme
bunların yaklaşık %2'si; fark varsa burada görünmeli.

Hesaplama maliyeti için her çalıştırmanın süresi de kaydedilir.

Eşleştirilmiş karşılaştırma: her seed'de iki yöntem aynı seed ve aynı bağımsız
ölçümle değerlendirildiği için farkı seed seed hesaplıyoruz (GA - rastgele).
Farkın %95 güven aralığı sıfırı içeriyorsa fark şansla açıklanabilir.

Çalıştırma (repo ana klasöründen):
    python3 -m experiments.exp7_ga_vs_random
"""

from __future__ import annotations

import random

import matplotlib.pyplot as plt

from ipd.ga import random_search, run_ga
from ipd.strategies import baseline_strategies
from ipd.tournament import evaluate_against
from experiments.utils import (
    DEFAULT_SEEDS,
    RESULTS_DIR,
    chromosome_to_str,
    ensure_results_dir,
    save_csv,
    summarize,
)

MEMORY_LEVELS = [1, 2]
NOISE_LEVELS = [0.0, 0.05]
METHODS = {
    "GA": run_ga,                       # varsayılan: 50 birey x 100 nesil
    "Rastgele arama": random_search,    # varsayılan: 5000 örnek (aynı bütçe)
}
EVAL_REPETITIONS = 100   # bağımsız değerlendirmede her rakiple oynanan maç


def independent_score(result, noise: float, seed: int) -> tuple[float, float]:
    """Bulunan stratejiyi aramadan bağımsız bir rastgelelikle yeniden ölçer."""
    eval_rng = random.Random(10_000 + seed)
    return evaluate_against(result.best_strategy, baseline_strategies(),
                            rounds=200, noise=noise,
                            repetitions=EVAL_REPETITIONS, rng=eval_rng)


def run_experiment(seeds: list[int] | None = None) -> None:
    if seeds is None:
        seeds = DEFAULT_SEEDS

    raw_rows = []
    summary_rows = []

    print("=== Deney 7: GA vs. Rastgele Arama (aynı bütçe: 5000 fitness hesabı) ===")
    print(f"Hafıza: {MEMORY_LEVELS} | Gürültü: {NOISE_LEVELS} | Seed sayısı: {len(seeds)}\n")

    for memory in MEMORY_LEVELS:
        for noise in NOISE_LEVELS:
            for method_name, method in METHODS.items():
                fitnesses, coops, times = [], [], []

                for seed in seeds:
                    res = method(memory=memory, noise=noise, rounds=200, seed=seed)
                    fitness, coop = independent_score(res, noise, seed)

                    fitnesses.append(fitness)
                    coops.append(coop * 100.0)
                    times.append(res.elapsed_seconds)
                    raw_rows.append({
                        "method": method_name,
                        "memory": memory,
                        "noise": noise,
                        "seed": seed,
                        "fitness": round(fitness, 4),
                        "coop_pct": round(coop * 100.0, 2),
                        "evaluations": res.evaluations,
                        "seconds": round(res.elapsed_seconds, 3),
                        "best_chromosome": chromosome_to_str(res.best_chromosome),
                    })

                fit_stats = summarize(fitnesses)
                coop_stats = summarize(coops)
                time_stats = summarize(times)
                summary_rows.append({
                    "method": method_name,
                    "memory": memory,
                    "noise": noise,
                    "n": fit_stats["n"],
                    "fitness_mean": round(fit_stats["mean"], 4),
                    "fitness_std": round(fit_stats["std"], 4),
                    "fitness_ci95": round(fit_stats["ci95"], 4),
                    "coop_mean_pct": round(coop_stats["mean"], 2),
                    "seconds_mean": round(time_stats["mean"], 3),
                    "seconds_std": round(time_stats["std"], 3),
                })

                print(f"Memory-{memory} | gürültü {noise:<4} | {method_name:<15} | "
                      f"Puan: {fit_stats['mean']:.3f} ± {fit_stats['ci95']:.3f} "
                      f"(sd={fit_stats['std']:.3f}) | İşbirliği: %{coop_stats['mean']:.1f} | "
                      f"Süre: {time_stats['mean']:.2f} sn")

    save_csv("exp7_ga_vs_random_raw.csv",
             ["method", "memory", "noise", "seed", "fitness", "coop_pct",
              "evaluations", "seconds", "best_chromosome"],
             raw_rows)
    save_csv("exp7_ga_vs_random_summary.csv",
             ["method", "memory", "noise", "n", "fitness_mean", "fitness_std",
              "fitness_ci95", "coop_mean_pct", "seconds_mean", "seconds_std"],
             summary_rows)

    save_paired_comparison(raw_rows)
    plot_results(summary_rows)


def save_paired_comparison(raw_rows: list[dict]) -> list[dict]:
    """Her koşulda GA ile rastgele aramayı seed seed karşılaştırır, CSV'ye yazar."""
    paired_rows = []
    print("\n--- Eşleştirilmiş karşılaştırma (GA - Rastgele arama) ---")
    for memory in MEMORY_LEVELS:
        for noise in NOISE_LEVELS:
            # Aynı koşuldaki puanları seed'e göre eşleştir
            ga = {r["seed"]: r["fitness"] for r in raw_rows
                  if r["method"] == "GA" and r["memory"] == memory and r["noise"] == noise}
            rnd = {r["seed"]: r["fitness"] for r in raw_rows
                   if r["method"] != "GA" and r["memory"] == memory and r["noise"] == noise}
            diffs = [ga[seed] - rnd[seed] for seed in sorted(ga)]

            stats = summarize(diffs)
            wins = sum(d > 0 for d in diffs)
            ties = sum(d == 0 for d in diffs)
            losses = sum(d < 0 for d in diffs)
            # Güven aralığı sıfırı içermiyorsa fark şansla açıklanamaz.
            # Tek seed ile güven aralığı hesaplanamaz, o zaman karar verilmez.
            low, high = stats["mean"] - stats["ci95"], stats["mean"] + stats["ci95"]
            significant = stats["n"] >= 2 and (low > 0 or high < 0)

            paired_rows.append({
                "memory": memory,
                "noise": noise,
                "n": stats["n"],
                "diff_mean": round(stats["mean"], 4),
                "diff_std": round(stats["std"], 4),
                "diff_ci95": round(stats["ci95"], 4),
                "ga_wins": wins,
                "ties": ties,
                "ga_losses": losses,
                "ci_excludes_zero": significant,
            })
            print(f"Memory-{memory} | gürültü {noise:<4} | fark: {stats['mean']:+.4f} "
                  f"± {stats['ci95']:.4f} | GA kazandı/berabere/kaybetti: "
                  f"{wins}/{ties}/{losses} | "
                  f"{'anlamlı' if significant else 'şansla açıklanabilir'}")

    # Not: 4 koşul ayrı ayrı test edildiği için tek bir "anlamlı" sonuç
    # tesadüf olabilir; raporda bunu belirtmek gerekir.
    save_csv("exp7_ga_vs_random_paired.csv",
             ["memory", "noise", "n", "diff_mean", "diff_std", "diff_ci95",
              "ga_wins", "ties", "ga_losses", "ci_excludes_zero"],
             paired_rows)
    return paired_rows


def plot_results(summary_rows: list[dict]) -> None:
    """Sol: bulunan stratejinin puanı. Sağ: bir çalıştırmanın süresi."""
    ensure_results_dir()
    conditions = [(m, n) for m in MEMORY_LEVELS for n in NOISE_LEVELS]
    labels = [f"Memory-{m}\ngürültü {n}" for m, n in conditions]
    colors = {"GA": "#4C72B0", "Rastgele arama": "#DD8452"}
    width = 0.38

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    for k, method_name in enumerate(METHODS):
        rows = {(r["memory"], r["noise"]): r for r in summary_rows if r["method"] == method_name}
        xs = [i + (k - 0.5) * width for i in range(len(conditions))]
        means = [rows[c]["fitness_mean"] for c in conditions]
        cis = [rows[c]["fitness_ci95"] for c in conditions]
        secs = [rows[c]["seconds_mean"] for c in conditions]
        sec_sds = [rows[c]["seconds_std"] for c in conditions]

        ax1.bar(xs, means, width, yerr=cis, capsize=4, label=method_name,
                color=colors[method_name], alpha=0.88)
        for x, m, ci in zip(xs, means, cis):
            ax1.text(x, m + ci + 0.01, f"{m:.3f}", ha="center", va="bottom", fontsize=8)

        ax2.bar(xs, secs, width, yerr=sec_sds, capsize=4, label=method_name,
                color=colors[method_name], alpha=0.88)

    # Puanlar birbirine çok yakın olduğu için eksen 2.0'dan başlıyor
    ax1.set_ylim(2.0, 2.85)
    ax1.set_ylabel("Tur başına ortalama puan (bağımsız ölçüm)")
    ax1.set_title("Bulunan stratejinin puanı (%95 güven aralığı)")
    ax2.set_ylabel("Saniye")
    ax2.set_title("Bir çalıştırmanın süresi (5000 fitness hesabı)")
    for ax in (ax1, ax2):
        ax.set_xticks(range(len(conditions)))
        ax.set_xticklabels(labels)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend()

    plt.tight_layout()
    out_path = RESULTS_DIR / "exp7_ga_vs_random.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Grafik kaydedildi: {out_path}")


if __name__ == "__main__":
    run_experiment()
