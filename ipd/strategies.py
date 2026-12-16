"""Stratejiler.

Her strateji `move(my_history, opp_history, rng)` metoduyla bir sonraki
hamlesini ("C" veya "D") döndürür.

Genetik algoritmanın kullanacağı strateji `LookupStrategy` sınıfıdır.
Kromozom 0/1 listesidir (1 = C, 0 = D):

  memory=1 için 5 gen:
    gen[0]   -> ilk hamle
    gen[1]   -> geçen tur (ben C, rakip C) olduysa
    gen[2]   -> geçen tur (ben C, rakip D) olduysa
    gen[3]   -> geçen tur (ben D, rakip C) olduysa
    gen[4]   -> geçen tur (ben D, rakip D) olduysa

  memory=n için genel hâli:
    ilk n gen      -> ilk n turdaki hamleler
    kalan 4**n gen -> son n turun her olası durumu için cevap
  (memory=2 için 2 + 16 = 18 gen)
"""

from __future__ import annotations

import random

from .game import C, D


class Strategy:
    name = "Strategy"

    def reset(self) -> None:
        """Her maçın başında çağrılır. Durum tutan stratejiler burada sıfırlanır."""

    def move(self, my_history: list[str], opp_history: list[str],
             rng: random.Random) -> str:
        raise NotImplementedError

    def __repr__(self) -> str:
        return self.name


# ---------------------------------------------------------------------------
# Genetik algoritmanın kullanacağı kromozom tabanlı strateji
# ---------------------------------------------------------------------------

def chromosome_length(memory: int) -> int:
    return memory + 4 ** memory


class LookupStrategy(Strategy):
    """Kromozomla tanımlanan, son `memory` tura bakan strateji."""

    def __init__(self, chromosome, memory: int = 1, name: str | None = None):
        chromosome = [int(g) for g in chromosome]
        expected = chromosome_length(memory)
        if len(chromosome) != expected:
            raise ValueError(
                f"memory={memory} için kromozom {expected} gen olmalı, "
                f"{len(chromosome)} verildi")
        self.chromosome = chromosome
        self.memory = memory
        self.name = name or "Evolved[" + "".join(map(str, chromosome)) + "]"

    def move(self, my_history, opp_history, rng):
        t = len(my_history)
        n = self.memory
        if t < n:
            return C if self.chromosome[t] else D
        # Son n turu bir indekse çevir. Her tur 2 bit: (ben D mi?, rakip D mi?)
        # Böylece memory=1 için sıra CC=0, CD=1, DC=2, DD=3 olur.
        idx = 0
        for i in range(t - n, t):
            idx = idx * 4 + (my_history[i] == D) * 2 + (opp_history[i] == D)
        return C if self.chromosome[n + idx] else D

    def describe(self) -> str:
        """memory=1 stratejiyi okunur şekilde yazar (rapor ve sunum için)."""
        if self.memory != 1:
            return self.name
        g = ["C" if x else "D" for x in self.chromosome]
        return (f"ilk: {g[0]} | CC->{g[1]}  CD->{g[2]}  "
                f"DC->{g[3]}  DD->{g[4]}")


# ---------------------------------------------------------------------------
# Hazır (baseline) stratejiler
# ---------------------------------------------------------------------------

# Memory-1 stratejilerin kromozom karşılıkları. GA sonucunu bunlarla
# karşılaştırmak için kullanılabilir ("evrimleşen strateji TFT'ye benziyor" gibi).
KNOWN_MEMORY_ONE = {
    "AlwaysCooperate": [1, 1, 1, 1, 1],
    "AlwaysDefect":    [0, 0, 0, 0, 0],
    "TitForTat":       [1, 1, 0, 1, 0],
    "Pavlov":          [1, 1, 0, 0, 1],  # Win-Stay Lose-Shift
    "SuspiciousTFT":   [0, 1, 0, 1, 0],
}


class AlwaysCooperate(Strategy):
    name = "AlwaysCooperate"

    def move(self, my_history, opp_history, rng):
        return C


class AlwaysDefect(Strategy):
    name = "AlwaysDefect"

    def move(self, my_history, opp_history, rng):
        return D


class TitForTat(Strategy):
    """İlk turda işbirliği yapar, sonra rakibin son hamlesini kopyalar."""
    name = "TitForTat"

    def move(self, my_history, opp_history, rng):
        return opp_history[-1] if opp_history else C


class TitForTwoTats(Strategy):
    """Rakip art arda iki kez ihanet ederse ihanet eder. Daha affedici."""
    name = "TitForTwoTats"

    def move(self, my_history, opp_history, rng):
        return D if opp_history[-2:] == [D, D] else C


class GrimTrigger(Strategy):
    """Rakip bir kez ihanet ederse sonsuza kadar ihanet eder. Hiç affetmez."""
    name = "GrimTrigger"

    def move(self, my_history, opp_history, rng):
        return D if D in opp_history else C


class Pavlov(Strategy):
    """Win-Stay Lose-Shift: iyi puan aldıysa aynı hamleyi tekrarlar, yoksa değiştirir."""
    name = "Pavlov"

    def move(self, my_history, opp_history, rng):
        if not my_history:
            return C
        # İki oyuncu aynı hamleyi yaptıysa (CC veya DD) işbirliği, değilse ihanet
        return C if my_history[-1] == opp_history[-1] else D


class RandomStrategy(Strategy):
    def __init__(self, p_cooperate: float = 0.5):
        self.p = p_cooperate
        self.name = "Random" if p_cooperate == 0.5 else f"Random({p_cooperate})"

    def move(self, my_history, opp_history, rng):
        return C if rng.random() < self.p else D


def baseline_strategies() -> list[Strategy]:
    """Karşılaştırmada kullanılacak tüm hazır stratejiler."""
    return [
        AlwaysCooperate(),
        AlwaysDefect(),
        TitForTat(),
        TitForTwoTats(),
        GrimTrigger(),
        Pavlov(),
        RandomStrategy(),
    ]


def get_strategy(name: str) -> Strategy:
    """İsimle strateji oluşturur. Ör. get_strategy("TitForTat")."""
    for s in baseline_strategies():
        if s.name == name:
            return s
    raise KeyError(f"Bilinmeyen strateji: {name}")
