"""Deney 8: Popülasyon İçi Evrim (Coevolution) — İşbirliği Ayakta Kalır mı?

HOCANIN İSTEDİĞİ
    "Create a population of agents playing a repeated game. Let their
    strategies evolve and observe what kinds of behavior emerge. Can
    cooperation survive when selfish strategies are present?"

Diğer deneylerden farkı:
    Deney 1-7'de her strateji 7 SABİT hazır rakiple oynuyordu. Burada rakipler
    de popülasyonun kendisi: her birey diğer 49 bireyle oynar ve rakipler de
    nesilden nesile değişir. Başlangıç popülasyonu rastgele olduğu için
    içinde bencil (çok ihanet eden) stratejiler de vardır.

Ölçülenler (her seed için):
    - Her nesilde popülasyonun işbirliği oranı (grafik)
    - En düşük işbirliği oranı ve hangi nesilde görüldüğü (ihanetin yükselişi)
    - Son 20 neslin ortalama işbirliği oranı (işbirliği ayakta kaldı mı?)
    - Son nesilde en yaygın strateji ve bilinen bir stratejiye benzerliği

Çalıştırma (repo ana klasöründen):
    python3 -m experiments.exp8_coevolution   # 10 seed, yaklaşık 5 dakika
"""

from __future__ import annotations

from collections import Counter

import matplotlib.pyplot as plt

from ipd.ga import run_ga
from ipd.strategies import KNOWN_MEMORY_ONE
from experiments.utils import (
    DEFAULT_SEEDS,
    RESULTS_DIR,
    chromosome_to_str,
    ensure_results_dir,
    save_csv,
    summarize,
)

NOISE_LEVELS = [0.0, 0.05]
GENERATIONS = 100
LATE_WINDOW = 20   # "son nesiller" = son 20 nesil

# Kromozom -> bilinen strateji adı (rapor ve yorum için)
KNOWN_NAMES = {chromosome_to_str(c): name for name, c in KNOWN_MEMORY_ONE.items()}
KNOWN_NAMES.setdefault("11000", "Grim benzeri")   # sadece CC sonrası işbirliği


def strategy_name(chromosome_str: str) -> str:
    return KNOWN_NAMES.get(chromosome_str, "-")


def run_experiment(seeds: list[int] | None = None) -> None:
    if seeds is None:
        seeds = DEFAULT_SEEDS

    raw_rows = []        # seed başına özet
    history_rows = []    # her seed ve nesil için işbirliği ve puan
    summary_rows = []

    print("=== Deney 8: Popülasyon İçi Evrim (Coevolution), Memory-1 ===")
    print(f"Gürültü: {NOISE_LEVELS} | Seed sayısı: {len(seeds)} | Nesil: {GENERATIONS}\n")

    for noise in NOISE_LEVELS:
        late_coops, min_coops, seconds = [], [], []
        dominants = Counter()

        for seed in seeds:
            res = run_ga(memory=1, noise=noise, rounds=200, seed=seed,
                         generations=GENERATIONS, fitness_mode="coevolution")

            coop_curve = [h.mean_coop for h in res.history]
            for h in res.history:
                history_rows.append({
                    "noise": noise,
                    "seed": seed,
                    "generation": h.generation,
                    "mean_coop_pct": round(h.mean_coop * 100.0, 2),
                    "mean_fitness": round(h.mean_fitness, 4),
                })

            late_coop = sum(coop_curve[-LATE_WINDOW:]) / LATE_WINDOW * 100.0
            min_coop = min(coop_curve) * 100.0
            min_gen = coop_curve.index(min(coop_curve))

            # Son nesilde en yaygın kromozom
            counts = Counter(chromosome_to_str(c) for c in res.final_population)
            dominant, dominant_count = counts.most_common(1)[0]
            share = dominant_count / len(res.final_population) * 100.0
            dominants[dominant] += 1

            late_coops.append(late_coop)
            min_coops.append(min_coop)
            seconds.append(res.elapsed_seconds)
            raw_rows.append({
                "noise": noise,
                "seed": seed,
                "late_coop_pct": round(late_coop, 2),
                "min_coop_pct": round(min_coop, 2),
                "min_coop_generation": min_gen,
                "dominant_chromosome": dominant,
                "dominant_name": strategy_name(dominant),
                "dominant_share_pct": round(share, 1),
                "seconds": round(res.elapsed_seconds, 3),
            })
            print(f"gürültü {noise:<4} seed {seed}: son {LATE_WINDOW} nesil işbirliği %{late_coop:5.1f} | "
                  f"en düşük %{min_coop:5.1f} ({min_gen}. nesil) | "
                  f"baskın {dominant} {strategy_name(dominant)} (%{share:.0f})")

        late = summarize(late_coops)
        low = summarize(min_coops)
        survived = sum(c > 50 for c in late_coops)
        top = ", ".join(f"{c} {strategy_name(c)} ({k}/{len(seeds)})"
                        for c, k in dominants.most_common(3))
        summary_rows.append({
            "noise": noise,
            "n": late["n"],
            "late_coop_mean_pct": round(late["mean"], 2),
            "late_coop_std_pct": round(late["std"], 2),
            "late_coop_ci95_pct": round(late["ci95"], 2),
            "min_coop_mean_pct": round(low["mean"], 2),
            "seeds_coop_above_50pct": f"{survived}/{len(seeds)}",
            "dominant_strategies": top,
            "seconds_mean": round(summarize(seconds)["mean"], 2),
        })
        print(f"--> gürültü {noise}: son nesillerde işbirliği %{late['mean']:.1f} ± {late['ci95']:.1f} "
              f"(sd={late['std']:.1f}) | %50 üstü: {survived}/{len(seeds)} seed | "
              f"en düşük ortalama %{low['mean']:.1f} | baskın: {top}\n")

    save_csv("exp8_coevolution_raw.csv",
             ["noise", "seed", "late_coop_pct", "min_coop_pct", "min_coop_generation",
              "dominant_chromosome", "dominant_name", "dominant_share_pct", "seconds"],
             raw_rows)
    save_csv("exp8_coevolution_history.csv",
             ["noise", "seed", "generation", "mean_coop_pct", "mean_fitness"],
             history_rows)
    save_csv("exp8_coevolution_summary.csv",
             ["noise", "n", "late_coop_mean_pct", "late_coop_std_pct", "late_coop_ci95_pct",
              "min_coop_mean_pct", "seeds_coop_above_50pct", "dominant_strategies",
              "seconds_mean"],
             summary_rows)

    plot_results(history_rows, seeds)


def plot_results(history_rows: list[dict], seeds: list[int]) -> None:
    """Her gürültü seviyesi için nesillere göre işbirliği oranı.

    İnce çizgiler tek tek seed'ler, kalın çizgi ortalamaları.
    """
    ensure_results_dir()
    fig, axes = plt.subplots(1, len(NOISE_LEVELS), figsize=(12, 4.5), sharey=True)
    colors = {0.0: "#4C72B0", 0.05: "#C44E52"}

    for ax, noise in zip(axes, NOISE_LEVELS):
        curves = []
        for seed in seeds:
            curve = [r["mean_coop_pct"] for r in history_rows
                     if r["noise"] == noise and r["seed"] == seed]
            curves.append(curve)
            ax.plot(range(len(curve)), curve, color=colors[noise], alpha=0.25, linewidth=1)
        mean_curve = [sum(vals) / len(vals) for vals in zip(*curves)]
        ax.plot(range(len(mean_curve)), mean_curve, color=colors[noise],
                linewidth=2.5, label=f"{len(seeds)} seed ortalaması")
        ax.set_title(f"Gürültü {noise}")
        ax.set_xlabel("Nesil")
        ax.set_ylim(0, 105)
        ax.grid(linestyle="--", alpha=0.4)
        ax.legend(loc="lower right")
    axes[0].set_ylabel("Popülasyonun işbirliği oranı (%)")
    fig.suptitle("Popülasyon içi evrim: işbirliği nesiller boyunca (ince çizgiler: tek seed'ler)")

    plt.tight_layout()
    out_path = RESULTS_DIR / "exp8_coevolution.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Grafik kaydedildi: {out_path}")


if __name__ == "__main__":
    run_experiment()
