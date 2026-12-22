"""Tüm deneyler için ortak istatistik, CSV ve kromozom biçimlendirme yardımcıları."""

from __future__ import annotations

import csv
import math
import statistics
from pathlib import Path

# Tekrar üretilebilirlik (reproducibility) için 10 sabit seed değeri.
# Her deney aynı seed'lerle koşulduğunda sonuçlar birebir yeniden elde edilebilir.
DEFAULT_SEEDS = list(range(10))

# Tüm CSV ve grafik çıktılarının kaydedileceği klasör (proje kök dizinine göre).
RESULTS_DIR = Path("results")

# İki kuyruklu %95 güven aralığı için Student's t-tablosu kritik değerleri.
# Anahtarlar serbestlik derecesini (df = n - 1) temsil eder.
# Küçük örneklemlerde (ör. n=10 -> df=9 -> t=2.262) z=1.96 yerine t kullanmak daha doğrudur.
_T_CRITICAL_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    14: 2.145, 19: 2.093, 29: 2.045,
}


def ensure_results_dir() -> Path:
    """results/ klasörü yoksa (gerekirse üst klasörleriyle birlikte) oluşturur."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR


def summarize(values: list[float]) -> dict[str, float]:
    """Bir deney ölçüm listesi için n, ortalama, örneklem std ve %95 güven aralığı döndürür.

    Dönen 'ci95' değeri güven aralığının yarı genişliğidir (hata payı): ortalama ± ci95.
    """
    n = len(values)
    if n == 0:
        raise ValueError("Boş liste özetlenemez.")

    mean = statistics.mean(values)

    # n=1 iken örneklem standart sapması (n-1=0 paydası) tanımsız olacağından 0 döndürülür.
    if n == 1:
        return {"n": 1, "mean": mean, "std": 0.0, "ci95": 0.0}

    # statistics.stdev, popülasyon (n) değil örneklem standart sapmasını (n - 1) hesaplar.
    std = statistics.stdev(values)

    # Tabloda tanımlı değilse büyük örneklem yaklaşımı olarak z = 1.96 kullanılır.
    t_crit = _T_CRITICAL_95.get(n - 1, 1.96)

    # Standart hata (std / sqrt(n)) ile t kritik değerinin çarpımı -> %95 GA yarı genişliği.
    ci95 = t_crit * (std / math.sqrt(n))

    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ci95": ci95,
    }


def save_csv(filename: str, fieldnames: list[str], rows: list[dict]) -> Path:
    """Sözlük listesi hâlindeki sonuç satırlarını results/<filename> içine CSV olarak yazar."""
    ensure_results_dir()
    path = RESULTS_DIR / filename

    # newline="": Windows'ta ekstra boş satır oluşmasını önler.
    # encoding="utf-8": Türkçe karakterlerin bozulmadan kaydedilmesini sağlar.
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"CSV kaydedildi: {path}")
    return path


def chromosome_to_str(chromosome: list[int]) -> str:
    """Bit listesini okunabilir metne çevirir (ör. [1, 1, 0, 0, 0] -> '11000').

    Memory-1 (5 bit) ve Memory-2 (daha uzun) kromozomların ikisinde de çalışır.
    """
    return "".join(str(g) for g in chromosome)