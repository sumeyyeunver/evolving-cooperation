"""Hazır stratejilerle örnek bir round-robin turnuvası koşar.

BU DOSYA NE YAPIYOR?
    Projenin "giriş kapısı". Terminalden çalıştırınca 7 hazır stratejiyi
    birbiriyle oynatır, sıralamayı ekrana yazar ve CSV dosyasına kaydeder.

Kullanım:
    python3 main.py
    python3 main.py --rounds 200 --noise 0.05 --repetitions 10 --seed 42

    --rounds      : her maç kaç tur sürsün (varsayılan 200)
    --noise       : hamle hatası olasılığı, 0.05 = %5 (varsayılan 0)
    --repetitions : her eşleşme kaç kez tekrarlansın (varsayılan 5)
    --seed        : aynı seed her zaman aynı sonucu verir (varsayılan 42)
    --csv         : sonuçların kaydedileceği dosya
"""

import argparse   # terminalden gelen --noise gibi ayarları okumak için
import os         # klasör oluşturmak için

from ipd import baseline_strategies, round_robin


def main():
    # Terminal ayarlarını tanımla. Kullanıcı bir ayarı yazmazsa default değeri geçerli olur.
    parser = argparse.ArgumentParser(description="IPD round-robin turnuvası")
    parser.add_argument("--rounds", type=int, default=200, help="maç başına tur sayısı")
    parser.add_argument("--noise", type=float, default=0.0, help="hamle hatası olasılığı (0-1)")
    parser.add_argument("--repetitions", type=int, default=5, help="her eşleşmenin tekrar sayısı")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csv", default="results/baseline_tournament.csv")
    args = parser.parse_args()   # args.noise, args.rounds ... olarak kullanılır

    # Turnuvayı koş: 7 hazır strateji herkes herkesle oynar.
    res = round_robin(baseline_strategies(), rounds=args.rounds, noise=args.noise,
                      repetitions=args.repetitions, seed=args.seed)

    # Sonuç tablosunu ekrana yazdır.
    res.print_table()

    # results klasörü yoksa oluştur (exist_ok=True: varsa hata verme),
    # sonra sonuçları CSV olarak kaydet.
    os.makedirs(os.path.dirname(args.csv), exist_ok=True)
    res.to_csv(args.csv)
    print(f"\nSonuçlar kaydedildi: {args.csv}")


# Bu dosya doğrudan çalıştırıldıysa (python3 main.py) main() fonksiyonunu çağır.
# Başka bir dosya bunu import ederse turnuva kendiliğinden başlamaz.
if __name__ == "__main__":
    main()
