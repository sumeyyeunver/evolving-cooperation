"""Deney 6: Hazır, Rastgele ve Evrimleşmiş Stratejilerin Round-Robin Turnuvası.

HOCANIN İSTEDİĞİ
    Proje tanımında şu cümle var: "Compare fixed strategies (e.g., Tit-for-Tat,
    Always Cooperate, Always Defect), random strategies and evolved strategies
    in round-robin and held-out tournaments."
    Held-out kısmını Deney 4 yapıyor. Bu deney de round-robin kısmını yapıyor.

BU DENEY NE YAPIYOR?
    Her seed için:
      1) Genetik algoritmayı çalıştırıp en iyi stratejiyi bulur ("Evolved").
      2) Hiç evrimleşmemiş, tamamen rastgele bir kromozom oluşturur ("RandomChrom").
         Bu bir kontrol grubu: evrim olmadan rastgele seçilmiş bir strateji
         ne kadar başarılı olurdu?
      3) Bu ikisini 7 hazır stratejiyle birlikte aynı round-robin turnuvaya sokar
         (toplam 9 strateji, herkes herkesle oynar).
      4) Her stratejinin sırasını, ortalama puanını ve işbirliği oranını kaydeder.
    Bunu gürültüsüz (noise=0) ve %5 gürültülü (noise=0.05) ortamda tekrarlar.

    Ayrıca:
      - GA'nın eğitim süresini ve turnuvanın süresini ölçer (hesaplama maliyeti).
      - Evrimleşen stratejinin misilleme yapıp yapmadığını, affedip affetmediğini
        behavior_traits() ile yorumlar (hoca "cooperation, retaliation and
        forgiveness" incelenmesini istiyor).

NEDEN "RandomStrategy" VARKEN BİR DE "RandomChrom" VAR?
    RandomStrategy her turda yazı tura atar (%50 C). RandomChrom ise rastgele
    seçilmiş ama sabit bir kuraldır, ör. [0,1,1,0,1]. GA da rastgele kromozomlarla
    başlıyor, yani "GA'nın bulduğu, başladığı yerden ne kadar iyi?" sorusunun
    cevabı Evolved ile RandomChrom karşılaştırması.

Çalıştırma (repo ana klasöründen):
    python3 -m experiments.exp6_evolved_tournament           # 10 seed, ~2 dakika
    python3 -m experiments.exp6_evolved_tournament --quick   # 3 seed, demo için ~30 saniye
"""

from __future__ import annotations

import argparse
import random
import time
from collections import Counter, defaultdict

import matplotlib.pyplot as plt

from ipd import (LookupStrategy, baseline_strategies, behavior_traits,
                 round_robin)
from ipd.ga import random_chromosome, run_ga
from experiments.utils import (DEFAULT_SEEDS, RESULTS_DIR, chromosome_to_str,
                               ensure_results_dir, save_csv, summarize)

NOISE_LEVELS = [0.0, 0.05]   # gürültüsüz ve %5 gürültülü ortam
ROUNDS = 200                 # her maç 200 tur (diğer deneylerle aynı)
REPETITIONS = 5              # turnuvada her eşleşme 5 kez oynanır


def run_one(noise: float, seed: int) -> dict:
    """Tek bir (gürültü, seed) için: GA'yı çalıştır, turnuvayı yap, sonuçları döndür."""

    # 1) EĞİTİM: GA, 7 hazır stratejiye karşı en iyi stratejiyi arıyor.
    #    time.perf_counter() saniye cinsinden hassas bir saat. Başta ve sonda
    #    okuyup farkını alınca GA'nın kaç saniye sürdüğünü buluyoruz.
    t0 = time.perf_counter()
    ga = run_ga(memory=1, rounds=ROUNDS, noise=noise, seed=seed)
    train_seconds = time.perf_counter() - t0

    evolved = LookupStrategy(ga.best_chromosome, name="Evolved")

    # 2) KONTROL GRUBU: evrim olmadan, rastgele seçilmiş sabit bir kromozom.
    #    seed + 500: GA'dan bağımsız ama yine tekrar üretilebilir bir rastgelelik.
    rand_rng = random.Random(seed + 500)
    random_chrom = LookupStrategy(random_chromosome(5, rand_rng), name="RandomChrom")

    # 3) TURNUVA (test aşaması): 7 hazır + Evolved + RandomChrom = 9 strateji.
    players = baseline_strategies() + [evolved, random_chrom]
    t0 = time.perf_counter()
    tour = round_robin(players, rounds=ROUNDS, noise=noise,
                       repetitions=REPETITIONS, seed=seed)
    tournament_seconds = time.perf_counter() - t0

    # ranking() puana göre sıralı liste verir. Sırayı (1, 2, 3...) kaydediyoruz.
    ranks = {name: i for i, (name, _, _) in enumerate(tour.ranking(), 1)}

    return {
        "ga": ga,
        "random_chrom": random_chrom.chromosome,
        "tour": tour,
        "ranks": ranks,
        "train_seconds": train_seconds,
        "tournament_seconds": tournament_seconds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Deney 6: evrimleşmiş stratejilerle round-robin")
    parser.add_argument("--quick", action="store_true",
                        help="10 yerine 3 seed ile hızlı çalıştır (demo için)")
    args = parser.parse_args()
    seeds = DEFAULT_SEEDS[:3] if args.quick else DEFAULT_SEEDS

    print("=== Deney 6: Hazır vs Rastgele vs Evrimleşmiş (Round-Robin) ===")
    print(f"Gürültü seviyeleri: {NOISE_LEVELS} | Seed sayısı: {len(seeds)} | "
          f"Tur: {ROUNDS} | Tekrar: {REPETITIONS}\n")

    raw_rows = []       # her (gürültü, seed, strateji) için bir satır
    summary_rows = []   # her (gürültü, strateji) için ortalama ± güven aralığı
    cost_rows = []      # eğitim ve turnuva süreleri
    trait_rows = []     # evrimleşen stratejilerin davranış yorumu
    plot_data = {}      # grafik için: gürültü -> strateji -> (ortalama, ci95)

    for noise in NOISE_LEVELS:
        # defaultdict(list): olmayan anahtara ilk erişimde otomatik boş liste açar
        scores = defaultdict(list)
        coops = defaultdict(list)
        rank_lists = defaultdict(list)
        evolved_chroms = []
        train_times, tour_times = [], []

        for seed in seeds:
            r = run_one(noise, seed)
            tour = r["tour"]
            chrom = chromosome_to_str(r["ga"].best_chromosome)
            evolved_chroms.append(chrom)
            train_times.append(r["train_seconds"])
            tour_times.append(r["tournament_seconds"])

            for name, score, coop in tour.ranking():
                scores[name].append(score)
                coops[name].append(coop * 100.0)
                rank_lists[name].append(r["ranks"][name])
                raw_rows.append({
                    "noise": noise, "seed": seed, "strategy": name,
                    "rank": r["ranks"][name], "mean_score": round(score, 4),
                    "coop_pct": round(coop * 100.0, 2),
                    "chromosome": chrom if name == "Evolved" else (
                        chromosome_to_str(r["random_chrom"]) if name == "RandomChrom" else ""),
                })

            print(f"noise={noise:<4} seed={seed}  Evolved={chrom}  "
                  f"sıra={r['ranks']['Evolved']}/9  "
                  f"RandomChrom={chromosome_to_str(r['random_chrom'])} "
                  f"sıra={r['ranks']['RandomChrom']}/9  "
                  f"(GA {r['train_seconds']:.1f} sn)")

        # --- Bu gürültü seviyesinin özeti ---
        print(f"\n--- Özet (noise={noise}), ortalama puana göre ---")
        print(f"{'Strateji':<16}{'Ort. sıra':>10}{'Puan':>9}{'± %95 GA':>10}{'İşbirliği':>11}")
        plot_data[noise] = {}
        # Stratejileri ortalama puana göre sırala
        order = sorted(scores, key=lambda n: summarize(scores[n])["mean"], reverse=True)
        for name in order:
            s = summarize(scores[name])
            c = summarize(coops[name])
            mean_rank = sum(rank_lists[name]) / len(rank_lists[name])
            plot_data[noise][name] = (s["mean"], s["ci95"])
            summary_rows.append({
                "noise": noise, "strategy": name, "n": s["n"],
                "mean_rank": round(mean_rank, 2),
                "score_mean": round(s["mean"], 4), "score_std": round(s["std"], 4),
                "score_ci95": round(s["ci95"], 4),
                "coop_mean_pct": round(c["mean"], 2), "coop_ci95_pct": round(c["ci95"], 2),
            })
            print(f"{name:<16}{mean_rank:>10.1f}{s['mean']:>9.3f}{s['ci95']:>10.3f}{c['mean']:>10.1f}%")

        # --- Evrimleşen stratejinin davranışı (misilleme / affetme) ---
        dominant, count = Counter(evolved_chroms).most_common(1)[0]
        traits = behavior_traits([int(ch) for ch in dominant])
        print(f"\nBaskın evrimleşmiş kromozom: {dominant} ({count}/{len(seeds)})")
        print(f"Benzediği strateji: {traits['benzedigi']}")
        print(f"Davranışı: {traits['ozet']}")
        trait_rows.append({
            "noise": noise, "dominant_chromosome": f"{dominant} ({count}/{len(seeds)})",
            "benzedigi": traits["benzedigi"],
            "iyi_niyetli": traits["iyi_niyetli"], "misilleme": traits["misilleme"],
            "affedici": traits["affedici"], "baris_arayan": traits["baris_arayan"],
            "ozet": traits["ozet"],
        })

        # --- Hesaplama maliyeti: eğitim (GA) ve test (turnuva) ayrı ayrı ---
        tr, to = summarize(train_times), summarize(tour_times)
        print(f"Süre: GA eğitimi {tr['mean']:.2f} ± {tr['ci95']:.2f} sn, "
              f"turnuva {to['mean']:.2f} ± {to['ci95']:.2f} sn\n")
        cost_rows.append({
            "noise": noise,
            "train_seconds_mean": round(tr["mean"], 3), "train_seconds_std": round(tr["std"], 3),
            "tournament_seconds_mean": round(to["mean"], 3),
            "tournament_seconds_std": round(to["std"], 3),
        })

    # --- Sonuçları kaydet ---
    save_csv("exp6_tournament_raw.csv",
             ["noise", "seed", "strategy", "rank", "mean_score", "coop_pct", "chromosome"],
             raw_rows)
    save_csv("exp6_tournament_summary.csv",
             ["noise", "strategy", "n", "mean_rank", "score_mean", "score_std",
              "score_ci95", "coop_mean_pct", "coop_ci95_pct"],
             summary_rows)
    save_csv("exp6_behavior.csv",
             ["noise", "dominant_chromosome", "benzedigi", "iyi_niyetli", "misilleme",
              "affedici", "baris_arayan", "ozet"],
             trait_rows)
    save_csv("exp6_cost.csv",
             ["noise", "train_seconds_mean", "train_seconds_std",
              "tournament_seconds_mean", "tournament_seconds_std"],
             cost_rows)
    plot(plot_data)


def plot(plot_data: dict) -> None:
    """Her gürültü seviyesi için yatay çubuk grafik: stratejilerin ortalama puanı ve %95 GA.

    Evolved turuncu, RandomChrom gri, hazır stratejiler mavi.
    """
    ensure_results_dir()
    fig, axes = plt.subplots(1, len(plot_data), figsize=(13, 5), sharex=True)
    for ax, (noise, data) in zip(axes, plot_data.items()):
        # En iyi en üstte görünsün diye küçükten büyüğe sıralayıp çiziyoruz
        names = sorted(data, key=lambda n: data[n][0])
        means = [data[n][0] for n in names]
        cis = [data[n][1] for n in names]
        colors = ["#D85A30" if n == "Evolved" else "#878787" if n == "RandomChrom"
                  else "#378ADD" for n in names]
        ax.barh(names, means, xerr=cis, color=colors, capsize=3)
        ax.set_title(f"Gürültü = {noise}  (round-robin, 9 strateji)")
        ax.set_xlabel("Tur başına ortalama puan (%95 güven aralığı)")
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Deney 6: Evrimleşmiş (turuncu), rastgele kromozom (gri) ve hazır stratejiler (mavi)")
    fig.tight_layout()
    path = RESULTS_DIR / "exp6_evolved_tournament.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Grafik kaydedildi: {path}")


if __name__ == "__main__":
    main()
