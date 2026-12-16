"""Round-robin turnuva ve genetik algoritma için değerlendirme fonksiyonu."""

from __future__ import annotations

import random
from dataclasses import dataclass

from .game import play_match


@dataclass
class TournamentResult:
    names: list[str]
    # score_matrix[i][j]: i'nin j'ye karşı tur başına ortalama puanı
    score_matrix: list[list[float]]
    # coop_matrix[i][j]: i'nin j'ye karşı işbirliği oranı (0-1)
    coop_matrix: list[list[float]]
    mean_scores: list[float]   # her stratejinin tur başına ortalama puanı
    coop_rates: list[float]    # her stratejinin ortalama işbirliği oranı
    settings: dict

    def ranking(self) -> list[tuple[str, float, float]]:
        """(isim, ortalama puan, işbirliği oranı) listesi, puana göre sıralı."""
        rows = zip(self.names, self.mean_scores, self.coop_rates)
        return sorted(rows, key=lambda r: r[1], reverse=True)

    def print_table(self) -> None:
        print(f"Ayarlar: {self.settings}")
        print(f"{'Sıra':<5}{'Strateji':<22}{'Ort. puan':>10}{'İşbirliği':>11}")
        for i, (name, score, coop) in enumerate(self.ranking(), 1):
            print(f"{i:<5}{name:<22}{score:>10.3f}{coop:>10.1%}")

    def to_csv(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            f.write("strategy,mean_score,coop_rate\n")
            for name, score, coop in self.ranking():
                f.write(f"{name},{score:.4f},{coop:.4f}\n")


def round_robin(strategies, rounds: int = 200, noise: float = 0.0,
                repetitions: int = 5, self_play: bool = False,
                seed: int | None = None) -> TournamentResult:
    """Her strateji diğer her stratejiyle `repetitions` kez oynar.

    self_play=True ise her strateji kendi kopyasıyla da oynar.
    Puanlar tur başına ortalama olarak verilir (0 ile 5 arası), böylece
    farklı oyun uzunlukları birbiriyle karşılaştırılabilir.
    """
    rng = random.Random(seed)
    n = len(strategies)
    score = [[0.0] * n for _ in range(n)]
    coop = [[0.0] * n for _ in range(n)]

    for i in range(n):
        for j in range(i, n):
            if i == j and not self_play:
                continue
            for _ in range(repetitions):
                # Kendine karşı oynarken aynı nesne iki tarafta da kullanılır.
                # Bu sorun değil, çünkü move() geçmişi parametre olarak alır.
                r =play_match(strategies[i], strategies[j], rounds, noise, rng)
                score[i][j] += r.avg_score1 / repetitions
                coop[i][j] += r.coop_rate1 / repetitions
                if i != j:
                    score[j][i] += r.avg_score2 / repetitions
                    coop[j][i] += r.coop_rate2 / repetitions

    def row_mean(m, i):
        vals = [m[i][j] for j in range(n) if self_play or j != i]
        return sum(vals) / len(vals)

    return TournamentResult(
        names=[s.name for s in strategies],
        score_matrix=score,
        coop_matrix=coop,
        mean_scores=[row_mean(score, i) for i in range(n)],
        coop_rates=[row_mean(coop, i) for i in range(n)],
        settings={"rounds": rounds, "noise": noise,
                  "repetitions": repetitions, "self_play": self_play,
                  "seed": seed},
    )


def evaluate_against(strategy, opponents, rounds: int = 200,
                     noise: float = 0.0, repetitions: int = 1,
                     rng: random.Random | None = None) -> tuple[float, float]:
    """Bir stratejinin rakip listesine karşı ortalama puanını ve işbirliği oranını döndürür.

    Genetik algoritmada fitness fonksiyonu olarak doğrudan kullanılabilir:
        fitness, _ = evaluate_against(aday, rakipler, rng=rng)
    """
    rng = rng or random.Random()
    total_score = 0.0
    total_coop = 0.0
    count = 0
    for opp in opponents:
        for _ in range(repetitions):
            r = play_match(strategy, opp, rounds, noise, rng)
            total_score += r.avg_score1
            total_coop += r.coop_rate1
            count += 1
    return total_score / count, total_coop / count
