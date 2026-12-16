"""Tekrarlı Mahkûm İkilemi (Iterated Prisoner's Dilemma) oyun motoru.

Hamleler: C = işbirliği, D = ihanet.
Puan tablosu standart Axelrod değerleridir: T=5, R=3, P=1, S=0.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

C = "C"
D = "D"

# (benim hamlem, rakibin hamlesi) -> (benim puanım, rakibin puanı)
PAYOFF = {
    (C, C): (3, 3),  # R: ikimiz de işbirliği
    (C, D): (0, 5),  # S / T: ben enayi, rakip kazandı
    (D, C): (5, 0),  # T / S: ben kazandım
    (D, D): (1, 1),  # P: ikimiz de ihanet
}


def flip(move: str) -> str:
    return D if move == C else C


@dataclass
class MatchResult:
    """İki oyuncu arasındaki tek bir maçın sonucu."""

    name1: str
    name2: str
    rounds: int
    score1: int = 0
    score2: int = 0
    coop1: int = 0  # oyuncu 1'in kaç turda işbirliği yaptığı
    coop2: int = 0
    history1: list[str] = field(default_factory=list)
    history2: list[str] = field(default_factory=list)

    @property
    def avg_score1(self) -> float:
        return self.score1 / self.rounds

    @property
    def avg_score2(self) -> float:
        return self.score2 / self.rounds

    @property
    def coop_rate1(self) -> float:
        return self.coop1 / self.rounds

    @property
    def coop_rate2(self) -> float:
        return self.coop2 / self.rounds


def play_match(p1, p2, rounds: int = 200, noise: float = 0.0,
               rng: random.Random | None = None) -> MatchResult:
    """İki stratejiyi `rounds` tur boyunca oynatır.

    noise: her hamlenin yanlışlıkla tersine dönme olasılığı (ör. 0.01 = %1).
    Gürültü uygulandıktan sonraki gerçek hamle geçmişe yazılır, yani iki
    oyuncu da gerçekte ne oynandığını görür.
    """
    rng = rng or random.Random()
    p1.reset()
    p2.reset()
    res = MatchResult(p1.name, p2.name, rounds)
    h1, h2 = res.history1, res.history2

    for _ in range(rounds):
        m1 = p1.move(h1, h2, rng)
        m2 = p2.move(h2, h1, rng)
        if noise > 0:
            if rng.random() < noise:
                m1 = flip(m1)
            if rng.random() < noise:
                m2 = flip(m2)
        s1, s2 = PAYOFF[(m1, m2)]
        res.score1 += s1
        res.score2 += s2
        res.coop1 += m1 == C
        res.coop2 += m2 == C
        h1.append(m1)
        h2.append(m2)

    return res
