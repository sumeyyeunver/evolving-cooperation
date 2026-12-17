"""Round-robin turnuva ve genetik algoritma için değerlendirme fonksiyonu.

BU DOSYA NE YAPIYOR?
    1) round_robin: verilen stratejilerin hepsini birbiriyle oynatır
       (lig usulü, herkes herkesle) ve kimin ne kadar iyi olduğunu ölçer.
    2) evaluate_against: TEK bir stratejiyi bir rakip listesine karşı
       oynatıp ortalama puanını verir. Genetik algoritma bunu fitness
       (uygunluk) olarak kullanır.

NEDEN TEKRAR (repetitions) VAR?
    Random gibi stratejiler veya gürültü olduğunda aynı eşleşme her
    seferinde farklı sonuç verebilir. Her maçı birkaç kez oynatıp
    ortalamasını alınca tesadüfün etkisi azalır.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .game import play_match   # tek bir maçı oynatan fonksiyon


@dataclass
class TournamentResult:
    """Bir turnuvanın bütün sonuçlarını tutar."""

    names: list[str]                 # stratejilerin isimleri, sırasıyla

    # score_matrix[i][j]: i. stratejinin j. stratejiye karşı
    # tur başına ortalama puanı. Örneğin 7 strateji varsa 7x7'lik bir tablo.
    score_matrix: list[list[float]]

    # coop_matrix[i][j]: i. stratejinin j. stratejiye karşı işbirliği oranı (0-1)
    coop_matrix: list[list[float]]

    mean_scores: list[float]   # her stratejinin bütün rakiplere karşı ortalama puanı
    coop_rates: list[float]    # her stratejinin ortalama işbirliği oranı
    settings: dict             # turnuvanın ayarları (tur sayısı, gürültü, seed...)

    def ranking(self) -> list[tuple[str, float, float]]:
        """Stratejileri puana göre büyükten küçüğe sıralar.

        Dönüş: [(isim, ortalama puan, işbirliği oranı), ...]
        """
        # zip üç listeyi yan yana birleştirir:
        # ("TFT", 2.54, 0.75), ("Grim", 2.67, 0.67), ...
        rows = zip(self.names, self.mean_scores, self.coop_rates)
        # key=lambda r: r[1] -> her satırın 2. elemanına (puana) göre sırala
        # reverse=True -> büyükten küçüğe
        return sorted(rows, key=lambda r: r[1], reverse=True)

    def print_table(self) -> None:
        """Sıralamayı terminale tablo olarak yazdırır."""
        print(f"Ayarlar: {self.settings}")
        # :<5 sola yasla 5 karakter, :>10 sağa yasla 10 karakter (hizalama için)
        print(f"{'Sıra':<5}{'Strateji':<22}{'Ort. puan':>10}{'İşbirliği':>11}")
        # enumerate(..., 1): sıra numarasını 1'den başlatır
        for i, (name, score, coop) in enumerate(self.ranking(), 1):
            # .3f -> virgülden sonra 3 basamak, .1% -> yüzde olarak 1 basamak
            print(f"{i:<5}{name:<22}{score:>10.3f}{coop:>10.1%}")

    def to_csv(self, path: str) -> None:
        """Sıralamayı CSV dosyasına kaydeder (Excel'de açılabilir)."""
        with open(path, "w", encoding="utf-8") as f:
            f.write("strategy,mean_score,coop_rate\n")   # başlık satırı
            for name, score, coop in self.ranking():
                f.write(f"{name},{score:.4f},{coop:.4f}\n")


def round_robin(strategies, rounds: int = 200, noise: float = 0.0,
                repetitions: int = 5, self_play: bool = False,
                seed: int | None = None) -> TournamentResult:
    """Her strateji diğer her stratejiyle `repetitions` kez oynar.

    Parametreler:
        strategies  : turnuvaya katılacak stratejilerin listesi
        rounds      : her maç kaç tur
        noise       : hamle hatası olasılığı (0 = hata yok)
        repetitions : her eşleşme kaç kez tekrarlanacak
        self_play   : True ise her strateji kendi kopyasıyla da oynar
        seed        : aynı seed aynı sonucu verir (tekrar üretilebilirlik)

    Puanlar tur başına ortalama olarak verilir (0 ile 5 arası), böylece
    farklı oyun uzunlukları birbiriyle karşılaştırılabilir.
    """
    # Bütün turnuva tek bir rastgele sayı üretecini kullanır.
    # Seed sabitse turnuvanın her çalıştırılışı birebir aynı sonucu verir.
    rng = random.Random(seed)
    n = len(strategies)

    # n x n boyutunda, içi 0 dolu iki tablo oluştur.
    score = [[0.0] * n for _ in range(n)]
    coop = [[0.0] * n for _ in range(n)]

    # Her eşleşmeyi bir kez oynatmak için j'yi i'den başlatıyoruz.
    # (A-B oynandıysa B-A'yı tekrar oynatmaya gerek yok, çünkü bir maçta
    # iki tarafın sonucunu da aynı anda alıyoruz.)
    for i in range(n):
        for j in range(i, n):
            # i == j strateji kendine karşı demek. self_play kapalıysa atla.
            if i == j and not self_play:
                continue
            for _ in range(repetitions):
                # Kendine karşı oynarken aynı nesne iki tarafta da kullanılır.
                # Bu sorun değil, çünkü move() geçmişi parametre olarak alır.
                r = play_match(strategies[i], strategies[j], rounds, noise, rng)
                # Her tekrarın sonucunu repetitions'a bölerek ekliyoruz.
                # Döngü bitince tablodaki değer doğrudan ortalama olur.
                score[i][j] += r.avg_score1 / repetitions
                coop[i][j] += r.coop_rate1 / repetitions
                # Aynı maçtan rakibin sonucunu da tablonun karşı hücresine yaz.
                if i != j:
                    score[j][i] += r.avg_score2 / repetitions
                    coop[j][i] += r.coop_rate2 / repetitions

    def row_mean(m, i):
        """Tablonun i. satırının ortalaması = i. stratejinin genel ortalaması.

        self_play kapalıysa köşegen (kendine karşı, hep 0) hesaba katılmaz.
        """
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
    """Bir stratejinin rakip listesine karşı ortalama puanını ve işbirliği oranını verir.

    round_robin'den farkı: sadece bizim stratejimizin sonucunu hesaplar,
    rakiplerin birbiriyle oynamasıyla uğraşmaz. Bu yüzden çok daha hızlıdır
    ve genetik algoritmada her birey için tekrar tekrar çağrılabilir.

    Genetik algoritmada fitness fonksiyonu olarak kullanılır:
        fitness, _ = evaluate_against(aday, rakipler, rng=rng)
    (_ işareti "işbirliği oranını şimdilik kullanmıyorum" demek.)

    Dönüş: (ortalama puan, ortalama işbirliği oranı)
    """
    rng = rng or random.Random()
    total_score = 0.0
    total_coop = 0.0
    count = 0
    # Her rakiple repetitions kez oyna, hepsinin toplamını tut.
    for opp in opponents:
        for _ in range(repetitions):
            r = play_match(strategy, opp, rounds, noise, rng)
            total_score += r.avg_score1
            total_coop += r.coop_rate1
            count += 1
    # Toplamı maç sayısına bölünce ortalama çıkar.
    return total_score / count, total_coop / count
