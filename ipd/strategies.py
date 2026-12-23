"""Stratejiler: oyuncuların nasıl oynayacağına karar veren kurallar.

BU DOSYA NE YAPIYOR?
    İki tür strateji içerir:
    1) Hazır (baseline) stratejiler: Tit-for-Tat, Grim gibi literatürde
       bilinen stratejiler. Karşılaştırma ve rakip olarak kullanılır.
    2) LookupStrategy: davranışı bir kromozomla (0/1 listesi) belirlenen
       strateji. Genetik algoritma bu stratejiyi evrimleştirir.

ORTAK KURAL
    Her strateji move(my_history, opp_history, rng) metoduna sahiptir ve
    bir sonraki hamlesini ("C" veya "D") döndürür.
        my_history  : benim şimdiye kadarki hamlelerim, ör. ["C", "C", "D"]
        opp_history : rakibin şimdiye kadarki hamleleri
        rng         : rastgele sayı üreteci (sadece Random stratejisi kullanır)
    Geçmiş listeleri ilk turda boştur ([]).

KROMOZOM (LookupStrategy için)
    Kromozom 0/1 listesidir: 1 = C (işbirliği), 0 = D (ihanet).

    memory=1 (sadece bir önceki tura bakan) strateji için 5 gen:
        gen[0] -> ilk turda ne oynanacak
        gen[1] -> geçen tur (ben C, rakip C) olduysa ne oynanacak
        gen[2] -> geçen tur (ben C, rakip D) olduysa
        gen[3] -> geçen tur (ben D, rakip C) olduysa
        gen[4] -> geçen tur (ben D, rakip D) olduysa

    Örnek: Tit-for-Tat = [1, 1, 0, 1, 0]
        ilk tur C, rakip C oynadıysa C, rakip D oynadıysa D.
        Yani rakip ne yaptıysa onu yapar.

    memory=n için genel hâli:
        ilk n gen      -> ilk n turdaki hamleler (henüz n turluk geçmiş yok)
        kalan 4**n gen -> son n turun her olası durumu için cevap
    Bir turda 4 olası durum var (CC, CD, DC, DD). n tura bakınca 4**n durum olur.
    memory=2 için: 2 + 16 = 18 gen.
"""

from __future__ import annotations

import random

from .game import C, D   # hamle sabitlerini oyun motorundan al


class Strategy:
    """Bütün stratejilerin ortak atası (temel sınıf).

    Yeni bir strateji yazmak için bu sınıftan türetip move() metodunu
    yazmak yeterli. Örnek:
        class HepC(Strategy):
            name = "HepC"
            def move(self, my_history, opp_history, rng):
                return C
    """

    name = "Strategy"   # turnuva tablosunda görünecek isim

    def reset(self) -> None:
        """Her maçın başında çağrılır.

        Maç içinde bilgi biriktiren bir strateji olsaydı burada sıfırlanırdı.
        Bizim stratejilerimiz bilgiyi geçmiş listelerinden okuduğu için
        şu an hiçbiri bunu kullanmıyor, ama ileride lazım olursa hazır.
        """

    def move(self, my_history: list[str], opp_history: list[str],
             rng: random.Random) -> str:
        """Bir sonraki hamleyi döndürür. Her alt sınıf bunu kendisi yazmalı."""
        raise NotImplementedError

    def __repr__(self) -> str:
        # print(strateji) yazınca anlamsız bir adres yerine adı görünsün diye.
        return self.name


# ===========================================================================
# GENETİK ALGORİTMANIN KULLANDIĞI KROMOZOMLU STRATEJİ
# ===========================================================================

def chromosome_length(memory: int) -> int:
    """Verilen hafıza için kromozomun kaç gen olması gerektiğini hesaplar.

    memory=1 -> 1 + 4  = 5
    memory=2 -> 2 + 16 = 18
    memory=3 -> 3 + 64 = 67
    """
    return memory + 4 ** memory


class LookupStrategy(Strategy):
    """Davranışı kromozomla belirlenen, son `memory` tura bakan strateji.

    "Lookup" (tablodan bakma) denmesinin sebebi: strateji hiçbir hesap
    yapmaz, sadece son turlarda ne olduğuna bakar ve kromozomdaki ilgili
    geni okur. Kromozom aslında bir cevap tablosu.
    """

    def __init__(self, chromosome, memory: int = 1, name: str | None = None):
        # Gelen kromozomun her genini tam sayıya çevir.
        # Böylece [True, False, ...] ya da "11010" gibi girdiler de çalışır.
        chromosome = [int(g) for g in chromosome]

        # Uzunluk kontrolü: yanlış uzunlukta kromozom gelirse hemen hata ver.
        # Hata sessizce geçseydi strateji yanlış genleri okurdu ve sonuçlar
        # fark edilmeden bozulurdu.
        expected = chromosome_length(memory)
        if len(chromosome) != expected:
            raise ValueError(
                f"memory={memory} için kromozom {expected} gen olmalı, "
                f"{len(chromosome)} verildi")

        self.chromosome = chromosome
        self.memory = memory
        # İsim verilmediyse kromozomun kendisini isim yap: "Evolved[11010]"
        self.name = name or "Evolved[" + "".join(map(str, chromosome)) + "]"

    def move(self, my_history, opp_history, rng):
        t = len(my_history)   # şu ana kadar kaç tur oynandı
        n = self.memory       # kaç tur geriye bakıyoruz

        # Oyunun başında henüz n turluk geçmiş yok. Bu turlarda kromozomun
        # ilk n genini kullan. memory=1 için bu sadece ilk tur (gen[0]).
        if t < n:
            return C if self.chromosome[t] else D

        # Son n turu tek bir sayıya (indekse) çeviriyoruz.
        # Her tur 2 bitle ifade edilir: (ben D mi?, rakip D mi?)
        #     CC -> 0, CD -> 1, DC -> 2, DD -> 3
        # Birden fazla tur varsa sayıyı 4 tabanında büyütüyoruz.
        # (Onluk sistemde bir rakam eklerken 10 ile çarpmak gibi.)
        #
        # memory=1 örneği: geçen tur ben C, rakip D oynadı
        #     idx = 0 * 4 + (False)*2 + (True) = 0 + 0 + 1 = 1
        #     kromozomda bakılacak gen: n + idx = 1 + 1 = gen[2]  (CD durumu)
        idx = 0
        for i in range(t - n, t):   # son n turun indeksleri
            idx = idx * 4 + (my_history[i] == D) * 2 + (opp_history[i] == D)

        # İlk n gen başlangıç turları için ayrıldığı için n kadar kaydırıyoruz.
        return C if self.chromosome[n + idx] else D

    def describe(self) -> str:
        """memory=1 stratejiyi okunur şekilde yazar (demo ve rapor için).

        Örnek çıktı: "ilk: C | CC->C  CD->D  DC->C  DD->D"
        Bu TFT demektir.
        """
        if self.memory != 1:
            return self.name
        g = ["C" if x else "D" for x in self.chromosome]
        return (f"ilk: {g[0]} | CC->{g[1]}  CD->{g[2]}  "
                f"DC->{g[3]}  DD->{g[4]}")


def behavior_traits(chromosome) -> dict:
    """Memory-1 kromozomun davranışını hocanın istediği kavramlarla yorumlar.

    Hoca proje tanımında "işbirliği, misilleme ve affetmeyi inceleyin" diyor.
    Bu fonksiyon kromozomun 5 genine bakıp bu soruları cevaplıyor.

    Kromozom sırası: [ilk, CC, CD, DC, DD]   (1 = C, 0 = D)

    Dönen sözlük:
        iyi_niyetli : ilk turda işbirliği yapıyor mu?          -> gen[0] == 1
        isbirligini_surduruyor : ikimiz de C yaptıysak C'ye devam ediyor mu? -> gen[1] == 1
        misilleme   : ben C yaptım, rakip D yaptı. Karşılık veriyor mu (D)? -> gen[2] == 0
        affedici    : ben D yaptım (misilleme), rakip C'ye döndü.
                      Ben de C'ye dönüyor muyum?                -> gen[3] == 1
        baris_arayan: ikimiz de D yaptıysak C'yi deneyerek
                      kısır döngüyü kırıyor mu?                 -> gen[4] == 1
        benzedigi   : bilinen bir stratejiyle birebir aynıysa onun adı
        ozet        : hepsinin tek cümlelik Türkçe özeti

    Örnek: TFT [1,1,0,1,0] -> iyi niyetli, misilleme yapar, affeder.
           Grim benzeri [1,1,0,0,0] -> iyi niyetli, misilleme yapar, affetmez.
    """
    g = [int(x) for x in chromosome]
    if len(g) != 5:
        raise ValueError("behavior_traits sadece memory-1 (5 gen) kromozomlar için")

    traits = {
        "iyi_niyetli": g[0] == 1,
        "isbirligini_surduruyor": g[1] == 1,
        "misilleme": g[2] == 0,
        "affedici": g[3] == 1,
        "baris_arayan": g[4] == 1,
    }

    # Bilinen stratejilerden biriyle aynı mı? [1,1,0,0,0] memory-1 dünyasında
    # Grim'in karşılığı olduğu için onu da listeye ekliyoruz.
    known = dict(KNOWN_MEMORY_ONE)
    known["GrimTrigger (memory-1)"] = [1, 1, 0, 0, 0]
    traits["benzedigi"] = next((name for name, c in known.items() if c == g), "bilinen bir strateji değil")

    # Okunur özet cümlesi (demo ve rapor için)
    parcalar = [
        "iyi niyetli başlar" if traits["iyi_niyetli"] else "ihanetle başlar",
        "misilleme yapar" if traits["misilleme"] else "ihanete karşılık vermez",
        "affeder" if traits["affedici"] else "affetmez",
    ]
    if not traits["isbirligini_surduruyor"]:
        parcalar.append("işbirliği varken bile ihanet eder (sömürür)")
    if traits["baris_arayan"]:
        parcalar.append("karşılıklı ihanetten sonra barışı dener")
    traits["ozet"] = ", ".join(parcalar)
    return traits


# ===========================================================================
# HAZIR (BASELINE) STRATEJİLER
# ===========================================================================

# Bilinen memory-1 stratejilerin kromozom karşılıkları.
# Genetik algoritmanın bulduğu kromozomu bunlarla karşılaştırıp
# "evrimleşen strateji TFT'ye benziyor" gibi yorumlar yapabiliriz.
#                   [ilk, CC, CD, DC, DD]
KNOWN_MEMORY_ONE = {
    "AlwaysCooperate": [1, 1, 1, 1, 1],   # ne olursa olsun C
    "AlwaysDefect":    [0, 0, 0, 0, 0],   # ne olursa olsun D
    "TitForTat":       [1, 1, 0, 1, 0],   # rakibin son hamlesini kopyala
    "Pavlov":          [1, 1, 0, 0, 1],   # aynı hamle olduysa C, farklıysa D
    "SuspiciousTFT":   [0, 1, 0, 1, 0],   # TFT gibi ama ilk turda D ile başlar
}


class AlwaysCooperate(Strategy):
    """Her zaman işbirliği yapar. En saf strateji, kolayca sömürülür."""
    name = "AlwaysCooperate"

    def move(self, my_history, opp_history, rng):
        return C


class AlwaysDefect(Strategy):
    """Her zaman ihanet eder. En bencil strateji."""
    name = "AlwaysDefect"

    def move(self, my_history, opp_history, rng):
        return D


class TitForTat(Strategy):
    """Göze göz: ilk turda işbirliği yapar, sonra rakibin son hamlesini kopyalar.

    Axelrod'un 1980'deki ünlü turnuvasını kazanan strateji.
    İyi niyetli (ilk C), misillemeci (D'ye D ile cevap) ve affedici
    (rakip C'ye dönerse o da döner).
    """
    name = "TitForTat"

    def move(self, my_history, opp_history, rng):
        # opp_history boşsa (ilk tur) C, değilse rakibin son hamlesi.
        # opp_history[-1] listenin son elemanı demek.
        return opp_history[-1] if opp_history else C


class TitForTwoTats(Strategy):
    """Rakip art arda İKİ kez ihanet ederse ihanet eder. TFT'den daha affedici.

    Tek bir ihaneti (belki yanlışlıkla yapılmıştır) görmezden gelir.
    """
    name = "TitForTwoTats"

    def move(self, my_history, opp_history, rng):
        # opp_history[-2:] rakibin son iki hamlesi.
        # İkisi de D ise ihanet, değilse işbirliği.
        # İlk turlarda liste kısa olduğu için [D, D]'ye eşit olmaz, yani C oynar.
        return D if opp_history[-2:] == [D, D] else C


class GrimTrigger(Strategy):
    """Rakip bir kez bile ihanet ederse sonsuza kadar ihanet eder. Hiç affetmez."""
    name = "GrimTrigger"

    def move(self, my_history, opp_history, rng):
        # Rakibin geçmişinde herhangi bir D varsa D, yoksa C.
        return D if D in opp_history else C


class Pavlov(Strategy):
    """Win-Stay Lose-Shift (Kazandıysan devam et, kaybettiysen değiştir).

    İyi puan aldıysa (3 veya 5) aynı hamleyi tekrarlar,
    kötü puan aldıysa (0 veya 1) hamlesini değiştirir.
    Pratikte bu şu kurala denk gelir: geçen tur iki taraf aynı hamleyi
    yaptıysa (CC veya DD) C oyna, farklı yaptıysa (CD veya DC) D oyna.
    Gürültülü ortamlarda TFT'den iyi çalışabilir, çünkü karşılıklı
    misilleme döngüsünden kendiliğinden çıkabilir.
    """
    name = "Pavlov"

    def move(self, my_history, opp_history, rng):
        if not my_history:   # ilk tur
            return C
        return C if my_history[-1] == opp_history[-1] else D


class RandomStrategy(Strategy):
    """Rastgele oynar. Varsayılan olarak %50 işbirliği, %50 ihanet."""

    def __init__(self, p_cooperate: float = 0.5):
        self.p = p_cooperate   # işbirliği yapma olasılığı
        self.name = "Random" if p_cooperate == 0.5 else f"Random({p_cooperate})"

    def move(self, my_history, opp_history, rng):
        # rng.random() 0 ile 1 arası sayı verir. p'den küçükse C.
        return C if rng.random() < self.p else D


def baseline_strategies() -> list[Strategy]:
    """Karşılaştırmada kullanılacak tüm hazır stratejilerin listesi.

    Her çağrıldığında YENİ nesneler oluşturur, böylece bir deneyde yapılan
    değişiklik başka bir deneyi etkilemez.
    """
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
    """İsimle strateji oluşturur. Örnek: get_strategy("TitForTat")."""
    for s in baseline_strategies():
        if s.name == name:
            return s
    raise KeyError(f"Bilinmeyen strateji: {name}")
