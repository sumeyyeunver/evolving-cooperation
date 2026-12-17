"""Tekrarlı Mahkûm İkilemi (Iterated Prisoner's Dilemma) oyun motoru.

BU DOSYA NE YAPIYOR?
    Oyunun kurallarını tutar ve iki oyuncuyu birbirine karşı oynatır.
    Projedeki her şey (turnuva, genetik algoritma, deneyler) maç oynatmak
    için sonunda buradaki play_match fonksiyonunu çağırır.

OYUN KISACA
    Her turda iki oyuncu aynı anda bir hamle seçer:
        C (Cooperate) = işbirliği yap
        D (Defect)    = ihanet et
    Puanlar PAYOFF tablosuna göre verilir. Oyun aynı iki oyuncu arasında
    birçok tur (varsayılan 200) tekrarlanır, bu yüzden adı "tekrarlı".

PUAN TABLOSU (Axelrod'un klasik değerleri)
    T = 5  (Temptation, ayartma): ben ihanet, rakip işbirliği
    R = 3  (Reward, ödül): ikimiz de işbirliği
    P = 1  (Punishment, ceza): ikimiz de ihanet
    S = 0  (Sucker, enayi): ben işbirliği, rakip ihanet
    Mahkûm İkilemi olması için T > R > P > S şartı sağlanmalı (5 > 3 > 1 > 0).
"""

# Bu satır sayesinde "str | None" gibi tip ipuçları eski Python
# sürümlerinde (3.9) de hata vermez. Kodun çalışmasını etkilemez.
from __future__ import annotations

import random                                # gürültü için rastgele sayı üretmek
from dataclasses import dataclass, field     # sonuç sınıfını kısa yazmak için

# Hamleleri her yerde "C" ve "D" metinleriyle temsil ediyoruz.
# Sabit olarak tanımlamamızın sebebi yazım hatasını önlemek: "c" yazarsak
# hata fark edilmez ama C yerine Cc yazarsak Python hemen hata verir.
C = "C"
D = "D"

# Puan tablosu bir sözlük (dictionary).
# Anahtar: (benim hamlem, rakibin hamlesi)
# Değer:   (benim puanım, rakibin puanı)
# Örnek: PAYOFF[("D", "C")] -> (5, 0) yani ben ihanet ettim, rakip işbirliği
# yaptı, ben 5 puan aldım, rakip 0 aldı.
PAYOFF = {
    (C, C): (3, 3),  # R: ikimiz de işbirliği yaptık, ikimiz de ödül aldık
    (C, D): (0, 5),  # S / T: ben saf davrandım, rakip beni sömürdü
    (D, C): (5, 0),  # T / S: ben rakibi sömürdüm
    (D, D): (1, 1),  # P: ikimiz de ihanet ettik, ikimiz de cezalandık
}


def flip(move: str) -> str:
    """Hamleyi tersine çevirir: C ise D, D ise C döndürür.

    Gürültü (yanlışlıkla yapılan hamle) uygularken kullanılır.
    """
    return D if move == C else C


# @dataclass: Python'un bu sınıf için __init__ gibi metotları otomatik
# yazmasını sağlar. Yani sadece alanları tanımlamamız yeterli.
@dataclass
class MatchResult:
    """İki oyuncu arasındaki TEK bir maçın sonucunu tutar.

    Örnek kullanım:
        r = play_match(TitForTat(), AlwaysDefect(), rounds=200)
        r.score1      -> 199  (TFT'nin toplam puanı)
        r.avg_score1  -> 0.995 (tur başına ortalama puan)
        r.history1    -> ["C", "D", "D", ...]  (TFT'nin her turdaki hamlesi)
    """

    name1: str          # 1. oyuncunun adı
    name2: str          # 2. oyuncunun adı
    rounds: int         # maç kaç tur sürdü
    score1: int = 0     # 1. oyuncunun TOPLAM puanı
    score2: int = 0     # 2. oyuncunun TOPLAM puanı
    coop1: int = 0      # 1. oyuncu kaç turda işbirliği (C) yaptı
    coop2: int = 0      # 2. oyuncu kaç turda işbirliği (C) yaptı
    # Liste gibi değiştirilebilir alanlar için field(default_factory=list)
    # kullanmak zorunlu. Böylece her maça yeni, boş bir liste açılır.
    history1: list[str] = field(default_factory=list)  # 1. oyuncunun hamleleri
    history2: list[str] = field(default_factory=list)  # 2. oyuncunun hamleleri

    # @property: metodu parantezsiz, alan gibi kullanmamızı sağlar.
    # r.avg_score1() yerine r.avg_score1 yazarız.

    @property
    def avg_score1(self) -> float:
        """1. oyuncunun tur başına ortalama puanı (0 ile 5 arası).

        Toplam puanı değil ortalamayı kullanıyoruz, çünkü 20 turluk ve 200
        turluk maçları ancak böyle birbiriyle karşılaştırabiliriz.
        """
        return self.score1 / self.rounds

    @property
    def avg_score2(self) -> float:
        """2. oyuncunun tur başına ortalama puanı."""
        return self.score2 / self.rounds

    @property
    def coop_rate1(self) -> float:
        """1. oyuncunun işbirliği oranı (0 ile 1 arası, 0.75 = turların %75'i)."""
        return self.coop1 / self.rounds

    @property
    def coop_rate2(self) -> float:
        """2. oyuncunun işbirliği oranı."""
        return self.coop2 / self.rounds


def play_match(p1, p2, rounds: int = 200, noise: float = 0.0,
               rng: random.Random | None = None) -> MatchResult:
    """İki stratejiyi `rounds` tur boyunca birbirine karşı oynatır.

    Parametreler:
        p1, p2 : oynayacak iki strateji (strategies.py içindeki sınıflar)
        rounds : maç kaç tur sürecek
        noise  : her hamlenin yanlışlıkla tersine dönme olasılığı.
                 0.0 = hiç hata yok, 0.05 = her hamlede %5 hata ihtimali.
                 Gerçek hayattaki yanlış anlaşılmaları temsil eder.
        rng    : rastgele sayı üreteci. Aynı seed ile oluşturulursa aynı
                 maç birebir aynı sonucu verir (tekrar üretilebilirlik).

    Önemli nokta: gürültü uygulandıktan SONRAKİ hamle geçmişe yazılır.
    Yani oyuncu "C oynamak istedim ama D oldu" durumunu bilmez, iki taraf da
    sadece gerçekte ne oynandığını görür. Gürültünün işbirliğini bozmasının
    sebebi tam olarak bu.
    """
    # rng verilmediyse yeni bir tane oluştur. "or" şöyle çalışır:
    # rng None ise sağdaki ifade kullanılır.
    rng = rng or random.Random()

    # Bazı stratejiler maç içinde bilgi tutabilir. Her maçın başında
    # temiz bir sayfa açmaları için reset() çağırıyoruz.
    p1.reset()
    p2.reset()

    # Sonuç nesnesini oluştur. Puanlar ve sayaçlar 0'dan başlar.
    res = MatchResult(p1.name, p2.name, rounds)

    # Kısa isimler: h1 ve h2 aslında res.history1 ve res.history2 listelerinin
    # kendisi (kopyası değil). h1'e eklenen her şey sonuca da yazılmış olur.
    h1, h2 = res.history1, res.history2

    # Her tur için:
    for _ in range(rounds):
        # 1) İki oyuncu da hamlesini seçer.
        #    Dikkat: p1 kendi geçmişini (h1) ve rakibinkini (h2) görür.
        #    p2 için sıra ters: kendi geçmişi h2, rakibinki h1.
        #    Böylece her strateji kendini hep "ben", karşısındakini "rakip" olarak görür.
        m1 = p1.move(h1, h2, rng)
        m2 = p2.move(h2, h1, rng)

        # 2) Gürültü varsa her hamle, noise olasılığıyla tersine döner.
        #    rng.random() 0 ile 1 arasında rastgele bir sayı verir.
        #    noise = 0.05 ise bu sayı %5 ihtimalle 0.05'ten küçük çıkar.
        if noise > 0:
            if rng.random() < noise:
                m1 = flip(m1)
            if rng.random() < noise:
                m2 = flip(m2)

        # 3) Puan tablosundan bu turun puanlarını al ve toplamlara ekle.
        s1, s2 = PAYOFF[(m1, m2)]
        res.score1 += s1
        res.score2 += s2

        # 4) İşbirliği sayaçlarını güncelle.
        #    (m1 == C) ifadesi True veya False döner. Python'da True = 1,
        #    False = 0 sayıldığı için hamle C ise sayaç 1 artar, değilse artmaz.
        res.coop1 += m1 == C
        res.coop2 += m2 == C

        # 5) Bu turun gerçek hamlelerini geçmişe ekle.
        #    Bir sonraki turda stratejiler bu geçmişe bakarak karar verecek.
        h1.append(m1)
        h2.append(m2)

    return res
