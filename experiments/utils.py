"""Tüm deneyler için ortak istatistik, CSV ve grafik yardımcıları."""

from __future__ import annotations

import csv
import math
import os
import statistics
from pathlib import Path

# 10 farklı seed varsayılanı (tekrar üretilebilirlik için sabit)
DEFAULT_SEEDS = list(range(10))

# Çıktıların kaydedileceği klasör
RESULTS_DIR = Path("results")

# %95 güven aralığı için t-tablosu kritik değerleri (serbestlik derecesi df = n - 1)
_T_CRITICAL_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    14: 2.145, 19: 2.093, 29: 2.045,
}


def ensure_results_dir() -> Path:
    """results/ klasörü yoksa oluşturur."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR


def summarize(values: list[float]) -> dict[str, float]:
    """Bir ölçüm listesi için ortalama, standart sapma ve %95 güven aralığı hesaplar."""
    n = len(values)
    if n == 0:
        raise ValueError("Boş liste özetlenemez.")

    mean = statistics.mean(values)
    if n == 1:
        return {"n": 1, "mean": mean, "std": 0.0, "ci95": 0.0}

    std = statistics.stdev(values)  # örneklem standart sapması (n - 1)
    t_crit = _T_CRITICAL_95.get(n - 1, 1.96)
    ci95 = t_crit * (std / math.sqrt(n))

    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ci95": ci95,
    }


def save_csv(filename: str, fieldnames: list[str], rows: list[dict]) -> Path:
    """Satırları results/<filename> içine CSV olarak yazar."""
    ensure_results_dir()
    path = RESULTS_DIR / filename
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV kaydedildi: {path}")
    return path


def chromosome_to_str(chromosome: list[int]) -> str:
    """[1, 1, 0, 0, 0] listesini '11000' metnine çevirir."""
    return "".join(str(g) for g in chromosome)