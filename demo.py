import os
import csv
import sys
import subprocess
import matplotlib.pyplot as plt

from ipd import baseline_strategies, round_robin
from ipd.ga import run_ga

# ============================================================
# 1. HAZIR STRATEJİLER TURNUVASI
# ============================================================

def run_tournament():
    # Demoda hangi aşamada olduğumuzu ekrana yazdırıyoruz.
    print("\n" + "=" * 50)
    print("1. HAZIR STRATEJİLER TURNUVASI")
    print("=" * 50)

    # Projede önceden tanımlanmış hazır stratejileri alıyoruz.
    strategies = baseline_strategies()

    # Her strateji diğer stratejilerle karşılıklı olarak oynar.
    result = round_robin(
        strategies,
        rounds=200,
        noise=0.0,
        repetitions=5,
        seed=42
    )

    # Turnuva sonuçlarını ekrana yazdırıyoruz.
    result.print_table()

    # Sonuçları CSV dosyasına kaydediyoruz.
    os.makedirs("results", exist_ok=True)
    result.to_csv("results/demo_tournament.csv")

    print("\nTurnuva tamamlandı!")


# ============================================================
# 2. GENETİK ALGORİTMA
# ============================================================

def run_genetic_algorithm():
    # Genetik algoritmayı belirlediğimiz parametrelerle çalıştırıyoruz.
    print("\n" + "=" * 50)
    print("2. GENETİK ALGORİTMA")
    print("=" * 50)

    result = run_ga(
        memory=1,
        pop_size=50,
        generations=100,
        mutation_rate=0.02,
        rounds=200,
        noise=0.0,
        seed=42
    )

    # En iyi stratejinin sonuçlarını gösteriyoruz.
    print("\nBulunan en iyi strateji:")
    print(result.best_strategy.describe())
    print("Kromozom:", result.best_chromosome)
    print("Ortalama puan:", round(result.best_fitness, 3))
    print("İşbirliği oranı:", f"%{result.best_coop * 100:.1f}")

    # Genetik algoritmanın gelişim grafiklerini oluşturuyoruz.
    plot_ga_results(result)


# ============================================================
# 3. GENETİK ALGORİTMA GRAFİKLERİ
# ============================================================

def plot_ga_results(result):
    # Her neslin sonuçlarını ayrı listelere aktarıyoruz.
    generations = [s.generation for s in result.history]
    best_fitness = [s.best_fitness for s in result.history]
    mean_fitness = [s.mean_fitness for s in result.history]
    mean_coop = [s.mean_coop * 100 for s in result.history]

    # --------------------------------------------------------
    # Grafik 1: Fitness gelişimi
    # --------------------------------------------------------

    plt.figure(figsize=(10, 5))

    plt.plot(generations, best_fitness, label="En iyi fitness")
    plt.plot(generations, mean_fitness, label="Ortalama fitness")

    plt.xlabel("Nesil")
    plt.ylabel("Ortalama puan")
    plt.title("Genetik Algoritmanın Nesiller Boyunca Gelişimi")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Grafiği kaydediyoruz.
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/ga_progress.png", dpi=150)

    plt.show()

    # --------------------------------------------------------
    # Grafik 2: İşbirliği oranı
    # --------------------------------------------------------

    plt.figure(figsize=(10, 5))

    plt.plot(
        generations,
        mean_coop,
        label="Ortalama işbirliği oranı",
        color="green"
    )

    plt.xlabel("Nesil")
    plt.ylabel("İşbirliği oranı (%)")
    plt.title("Nesiller Boyunca İşbirliği Oranının Gelişimi")
    plt.ylim(0, 100)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # İkinci grafiği de kaydediyoruz.
    plt.savefig("results/ga_cooperation.png", dpi=150)

    plt.show()

# # ============================================================
# 4. DENEY 1: GÜRÜLTÜ ETKİSİNİN SONUÇLARINI GÖSTERME
# ============================================================

def show_noise_results():
    # Önceden çalıştırılmış gürültü deneyinin CSV sonuçlarını okuyoruz.
    print("\n" + "=" * 50)
    print("DENEY 1: GÜRÜLTÜ ETKİSİ")
    print("=" * 50)

    with open("results/exp1_noise_summary.csv", "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        print("\nGürültü | Ortalama Puan | İşbirliği | Baskın Kromozom")
        print("-" * 65)

        for row in reader:
            print(
                f"%{float(row['noise']) * 100:<6.0f} | "
                f"{float(row['fitness_mean']):<13.3f} | "
                f"%{float(row['coop_mean_pct']):<9.1f} | "
                f"{row['most_common_chromosome']}"
            )
# ============================================================
# 5. DENEY 2: TUR SAYISININ ETKİSİ
# ============================================================

def show_rounds_results():
    # Farklı oyun uzunluklarında elde edilen sonuçları okuyoruz.
    print("\n" + "=" * 50)
    print("DENEY 2: TUR SAYISININ ETKİSİ")
    print("=" * 50)

    with open("results/exp2_rounds_summary.csv", "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        print("\nTur Sayısı | Ortalama Puan | İşbirliği | Baskın Kromozom")
        print("-" * 70)

        for row in reader:
            print(
                f"{row['rounds']:<10} | "
                f"{float(row['fitness_mean']):<13.3f} | "
                f"%{float(row['coop_mean_pct']):<9.2f} | "
                f"{row['most_common_chromosome']}"
            )

# ============================================================
# 6. DENEY 3: RAKİP DAĞILIMININ ETKİSİ
# ============================================================

def show_opponent_mix_results():
    # Farklı ihanetçi rakip oranlarında elde edilen sonuçları okuyoruz.
    print("\n" + "=" * 50)
    print("DENEY 3: RAKİP DAĞILIMININ ETKİSİ")
    print("=" * 50)

    with open("results/exp3_opponent_mix_summary.csv", "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        print("\nRakip Dağılımı | Ortalama Puan | İşbirliği | Baskın Kromozom")
        print("-" * 80)

        for row in reader:
            print(
                f"{row['mix']:<24} | "
                f"{float(row['fitness_mean']):<13.3f} | "
                f"%{float(row['coop_mean_pct']):<9.2f} | "
                f"{row['most_common_chromosome']}"
            )
# ============================================================
# 7. DENEY 4: GÖRÜLMEMİŞ RAKİPLER
# ============================================================

def show_held_out_results():
    # Eğitimde görülen ve görülmeyen rakiplere karşı performansı karşılaştırıyoruz.
    print("\n" + "=" * 50)
    print("DENEY 4: GÖRÜLMEMİŞ RAKİPLER")
    print("=" * 50)

    with open("results/exp4_held_out_summary.csv", "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        print("\nTest Grubu | Ortalama Puan | İşbirliği | Baskın Kromozom")
        print("-" * 75)

        for row in reader:
            print(
                f"{row['split']:<24} | "
                f"{float(row['fitness_mean']):<13.3f} | "
                f"%{float(row['coop_mean_pct']):<9.2f} | "
                f"{row['most_common_chromosome']}"
            )


# ============================================================
# 8. DENEY 5: BELLEK UZUNLUĞUNUN ETKİSİ
# ============================================================

def show_memory_results():
    # Farklı bellek uzunluklarıyla elde edilen sonuçları okuyoruz.
    print("\n" + "=" * 50)
    print("DENEY 5: BELLEK UZUNLUĞUNUN ETKİSİ")
    print("=" * 50)

    with open("results/exp5_memory_summary.csv", "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        print("\nBellek | Gen Sayısı | Ortalama Puan | İşbirliği | Baskın Kromozom")
        print("-" * 95)

        for row in reader:
            print(
                f"{row['memory']:<7} | "
                f"{row['n_genes']:<10} | "
                f"{float(row['fitness_mean']):<13.3f} | "
                f"%{float(row['coop_mean_pct']):<9.2f} | "
                f"{row['most_common_chromosome']}"
            )

# ============================================================
# 9. DENEY 6: GELİŞTİRİLMİŞ STRATEJİNİN TURNUVA PERFORMANSI
# ============================================================

def show_evolved_tournament_results():
    # Geliştirilmiş stratejiyi hazır stratejilerle karşılaştırıyoruz.
    print("\n" + "=" * 50)
    print("DENEY 6: STRATEJİ TURNUVASI")
    print("=" * 50)

    with open("results/exp6_tournament_summary.csv", "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        print("\nGürültü | Strateji | Ortalama Sıra | Ortalama Puan | İşbirliği")
        print("-" * 75)

        for row in reader:
            print(
                f"%{float(row['noise']) * 100:<6.0f} | "
                f"{row['strategy']:<17} | "
                f"{float(row['mean_rank']):<13.2f} | "
                f"{float(row['score_mean']):<13.3f} | "
                f"%{float(row['coop_mean_pct']):.2f}"
            )


# ============================================================
# 10. DENEY 7: GA VE RASTGELE ARAMA KARŞILAŞTIRMASI
# ============================================================

def show_ga_vs_random_results():
    # Genetik algoritma ile rastgele aramanın sonuçlarını karşılaştırıyoruz.
    print("\n" + "=" * 50)
    print("DENEY 7: GA VE RASTGELE ARAMA")
    print("=" * 50)

    with open("results/exp7_ga_vs_random_summary.csv", "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        print("\nYöntem | Bellek | Gürültü | Ortalama Puan | İşbirliği | Süre (sn)")
        print("-" * 80)

        for row in reader:
            print(
                f"{row['method']:<16} | "
                f"{row['memory']:<6} | "
                f"%{float(row['noise']) * 100:<6.0f} | "
                f"{float(row['fitness_mean']):<13.3f} | "
                f"%{float(row['coop_mean_pct']):<9.2f} | "
                f"{float(row['seconds_mean']):.2f}"
            )

def show_ga_vs_random_paired_results():
    # GA ve rastgele arama sonuçları arasındaki istatistiksel anlamlılığı inceliyoruz.
    print("\n" + "=" * 50)
    print("DENEY 7: GA VE RASTGELE ARAMA İSTATİSTİKSEL KARŞILAŞTIRMA")
    print("=" * 50)

    path = "results/exp7_ga_vs_random_paired.csv"

    if not os.path.exists(path):
        print("İstatistiksel sonuç dosyası bulunamadı.")
        return

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        print("\nBellek | Gürültü | Fark (GA-Rastgele) | GA kazandı/berabere/kaybetti | Sonuç")
        print("-" * 85)

        for row in reader:
            sonuc = "anlamlı" if row["ci_excludes_zero"] == "True" else "şansla açıklanabilir"
            print(f"{row['memory']:<6} | %{float(row['noise']) * 100:<6.0f} | "
                  f"{float(row['diff_mean']):+.4f} ± {float(row['diff_ci95']):.4f}  | "
                  f"{row['ga_wins']}/{row['ties']}/{row['ga_losses']:<24} | {sonuc}")
# ============================================================
# 11. DENEY 8: CANLI BİRLİKTE EVRİM (COEVOLUTION)
# ============================================================

def run_coevolution():
    # Coevolution algoritmasını canlı olarak çalıştırıyoruz.
    print("\n" + "=" * 50)
    print("DENEY 8: CANLI BİRLİKTE EVRİM (COEVOLUTION)")
    print("=" * 50)

    print("\nStratejiler birbirlerine karşı evrimleşiyor...")
    print("Bu işlem yaklaşık 15 saniye sürebilir.\n")

    # GA modülünü coevolution modunda ayrı bir süreçte çalıştırıyoruz.
    result = subprocess.run(
   [sys.executable, "-m", "ipd.ga", "--fitness-mode", "coevolution"],
    capture_output=True,
    text=True,
    encoding="utf-8",
    env={**os.environ, "PYTHONIOENCODING": "utf-8"}
)
    # Çalıştırma başarılıysa terminal çıktısını gösteriyoruz.
    if result.returncode == 0:
        print(result.stdout)
        print("\nCoevolution başarıyla tamamlandı!")
    else:
        print("Coevolution çalıştırılırken hata oluştu:")
        print(result.stderr)


# ============================================================
# DEMO BAŞLANGICI
# ============================================================
if __name__ == "__main__":
    run_tournament()
    run_genetic_algorithm()
    show_noise_results()
    show_rounds_results()
    show_opponent_mix_results()
    show_held_out_results()
    show_memory_results()
    show_evolved_tournament_results()
    show_ga_vs_random_results()
    show_ga_vs_random_paired_results()
    run_coevolution()