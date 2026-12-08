import sys
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

# Dosya doğrudan çalıştırıldığında config klasörünün bulunabilmesi için ana dizini ekle
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    BASE_DAILY_DEMAND,
    DATA_DIR,
    DEMAND_DATA_PATH,
    DONOR_DATA_PATH,
    EMERGENCY_CALL_WEIGHTS,
    GENDER_DISTRIBUTION,
    LEGAL_WAIT_DAYS,
    MAX_DONOR_AGE,
    MIN_DONOR_AGE,
    NUM_DAYS,
    NUM_DONORS,
    RANDOM_SEED,
    START_DATE,
    TR_BLOOD_GROUP_DISTRIBUTION,
)


def sigmoid(x):
    """Doğrusal skoru 0 ile 1 arasında olasılık değerine dönüştürür."""
    return 1.0 / (1.0 + np.exp(-x))


def normalize_turkish_text(text):
    """E-posta adresi üretimi için Türkçe karakterleri İngilizce karşılıklarına çevirir."""
    tr_map = str.maketrans("çğıöşüÇĞİÖŞÜ ", "cgiosuCGIOSU.")
    return text.translate(tr_map).lower()


def generate_donor_dataset(num_donors=NUM_DONORS, seed=RANDOM_SEED):
    """
    Türkiye Kızılay istatistiklerine ve yasal bekleme sürelerine kalibre edilmiş
    sentetik bağışçı havuzu veri setini üretir.
    """
    rng = np.random.default_rng(seed)
    fake = Faker("tr_TR")
    fake.seed_instance(seed)

    # 1. Cinsiyet ve Kan Grubu örneklemesi (Kızılay oranlarına göre)
    genders = rng.choice(
        list(GENDER_DISTRIBUTION.keys()),
        size=num_donors,
        p=list(GENDER_DISTRIBUTION.values()),
    )

    blood_groups = rng.choice(
        list(TR_BLOOD_GROUP_DISTRIBUTION.keys()),
        size=num_donors,
        p=list(TR_BLOOD_GROUP_DISTRIBUTION.values()),
    )

    # 2. Yaş dağılımı (18-65 arası, genç yetişkin yoğunluklu gerçekçi dağılım)
    raw_ages = rng.normal(loc=33, scale=10.5, size=num_donors)
    ages = np.clip(np.round(raw_ages), MIN_DONOR_AGE, MAX_DONOR_AGE).astype(int)

    # 3. Kimlik ve iletişim bilgileri (Yalnızca arayüzde maskeli gösterim içindir, ML eğitimine girmez)
    donor_ids = [f"DNR_{i:05d}" for i in range(1, num_donors + 1)]
    full_names = []
    emails = []
    contact_numbers = []

    domains = ["gmail.com", "hotmail.com", "outlook.com", "yahoo.com"]
    operator_prefixes = ["530", "532", "533", "535", "542", "544", "553", "555"]

    for i, gender in enumerate(genders):
        first_name = fake.first_name_male() if gender == "Erkek" else fake.first_name_female()
        last_name = fake.last_name()
        full_name = f"{first_name} {last_name}"
        full_names.append(full_name)

        email_prefix = normalize_turkish_text(f"{first_name}.{last_name}")
        domain = domains[i % len(domains)]
        emails.append(f"{email_prefix}{i + 1}@{domain}")

        prefix = rng.choice(operator_prefixes)
        part1 = rng.integers(100, 1000)
        part2 = rng.integers(10, 100)
        part3 = rng.integers(10, 100)
        contact_numbers.append(f"+90 {prefix} {part1} {part2} {part3}")

    # 4. Hastaneye mesafe (km) - Çoğunluk hastaneye yakın çevrede olacak şekilde sağa çarpık dağılım
    distances_km = np.round(np.clip(rng.gamma(shape=2.2, scale=4.5, size=num_donors), 0.5, 35.0), 1)

    # 5. Bağış geçmişi ve yasal uygunluk
    # Bağışçıların ~%80'i yasal bekleme süresini doldurmuş, ~%20'si bekleme döneminde olsun
    last_donation_days = np.where(
        rng.random(num_donors) < 0.20,
        rng.integers(5, 115, size=num_donors),
        rng.integers(121, 540, size=num_donors),
    )

    legal_limits = np.where(genders == "Erkek", LEGAL_WAIT_DAYS["Erkek"], LEGAL_WAIT_DAYS["Kadın"])
    is_eligible = (last_donation_days >= legal_limits).astype(int)

    # Toplam bağış sayısı (yaş ilerledikçe artma eğilimli)
    age_factor = (ages - MIN_DONOR_AGE) / 10.0
    total_donations = np.clip(
        rng.poisson(lam=1.5 + age_factor * 1.4) + 1,
        1,
        30,
    )

    # 6. Bağışçı yorgunluğu (Donor Fatigue) öznitelikleri
    notifications_last_30d = np.clip(rng.poisson(lam=3.0, size=num_donors), 0, 12)

    # Üst üste yanıtsız bırakılan çağrı sayısı, son bildirimlerle ilişkili
    ignored_streak = np.array([
        rng.integers(0, min(n, 6) + 1) if n > 0 else 0
        for n in notifications_last_30d
    ])

    # Geçmiş çağrılara dönüş oranı (0.0 - 1.0 arası), üst üste reddetme arttıkça düşer
    base_response_tendency = rng.beta(a=2.5, b=2.2, size=num_donors)
    past_response_rate = np.round(
        np.clip(base_response_tendency - 0.08 * ignored_streak + rng.normal(0, 0.05, num_donors), 0.05, 0.98),
        2,
    )

    # 7. Hedef değişken (Will_Respond): Olasılıksal yorgunluk ve mesafe modeli + gerçekçi gürültü
    # Yasal olarak kan veremeyecek durumdaki bağışçılar acil çağrıya katılamaz (0)
    log_odds = (
        0.35
        - 0.09 * (distances_km - 10.0)            # Uzaklık arttıkça katılım düşer
        - 0.32 * (notifications_last_30d - 3.0)   # Çok sık bildirim yorgunluk yaratır
        - 0.48 * ignored_streak                   # Arka arkaya yanıtsız bırakma güçlü yorgunluk sinyalidir
        + 2.40 * (past_response_rate - 0.50)      # Geçmişte sık dönen bağışçı tekrar dönmeye meyillidir
        + 0.15 * np.log1p(total_donations)        # Düzenli bağışçı sadakati
        + rng.normal(0, 0.70, size=num_donors)    # Gerçek hayat belirsizliği (o an müsait olmama vb.)
    )

    respond_prob = sigmoid(log_odds)
    will_respond = np.where(
        is_eligible == 1,
        (rng.random(num_donors) < respond_prob).astype(int),
        0,
    )

    donor_df = pd.DataFrame({
        "Donor_ID": donor_ids,
        "Full_Name": full_names,
        "Gender": genders,
        "Age": ages,
        "Blood_Group": blood_groups,
        "Contact_Number": contact_numbers,
        "Email": emails,
        "Distance_km": distances_km,
        "Last_Donation_Days": last_donation_days,
        "Is_Eligible": is_eligible,
        "Total_Donations": total_donations,
        "Notifications_Last_30d": notifications_last_30d,
        "Ignored_Streak": ignored_streak,
        "Past_Response_Rate": past_response_rate,
        "Will_Respond": will_respond,
    })

    return donor_df


def generate_demand_dataset(num_days=NUM_DAYS, start_date=START_DATE, seed=RANDOM_SEED):
    """
    Tek merkez hastane için 4 yıllık (1460 günlük) günlük kan talebi zaman serisini
    ve kan gruplarına göre acil talep kırılımını üretir.
    """
    rng = np.random.default_rng(seed + 1)
    dates = pd.date_range(start=start_date, periods=num_days, freq="D")

    # Haftanın günlerine göre baz etki (0: Pazartesi ... 6: Pazar)
    # Hafta içi planlı ameliyatlar nedeniyle talep yüksek, hafta sonu daha düşüktür
    weekday_effects = {
        0: 5.0,   # Pazartesi
        1: 6.0,   # Salı
        2: 5.5,   # Çarşamba
        3: 4.5,   # Perşembe
        4: 2.0,   # Cuma
        5: -7.5,  # Cumartesi
        6: -9.0,  # Pazar
    }

    blood_groups = list(EMERGENCY_CALL_WEIGHTS.keys())
    weights = np.array(list(EMERGENCY_CALL_WEIGHTS.values()), dtype=float)
    weights = weights / weights.sum()  # Kayan nokta hassasiyeti güvenliği

    records = []
    prev_shock = 0.0  # Bir önceki günün yoğunluğunun bugüne kısmi etkisi (otokorelasyon)

    for dt in dates:
        day_of_week = dt.dayofweek
        month = dt.month
        day_of_year = dt.dayofyear
        is_weekend = 1 if day_of_week >= 5 else 0

        # Yıllık mevsimsellik: Kış aylarında (Aralık-Ocak) zirve, yaz ortasında (Haziran-Temmuz) dip
        seasonal_effect = 6.5 * np.cos(2 * np.pi * (day_of_year - 15) / 365.25)

        # Kısa vadeli hastane yoğunluğu sürekliliği + günlük rastgele dalgalanma
        daily_noise = rng.normal(0.0, 3.2)
        current_shock = 0.30 * prev_shock + daily_noise
        prev_shock = current_shock

        total_demand = BASE_DAILY_DEMAND + weekday_effects[day_of_week] + seasonal_effect + current_shock
        total_demand = int(max(15, round(total_demand)))

        # Toplam günlük talebi, acil çağrı yüzdelik ağırlıklarına göre 8 kan grubuna dağıt
        group_counts = rng.multinomial(total_demand, weights)

        row = {
            "Date": dt.strftime("%Y-%m-%d"),
            "Day_of_Week": day_of_week,
            "Month": month,
            "Is_Weekend": is_weekend,
            "Total_Demand": total_demand,
        }
        for bg, count in zip(blood_groups, group_counts):
            row[f"Demand_{bg}"] = int(count)

        records.append(row)

    return pd.DataFrame(records)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("1/2: Türkiye kalibrasyonlu sentetik bağışçı havuzu üretiliyor...")
    donor_df = generate_donor_dataset()
    donor_df.to_csv(DONOR_DATA_PATH, index=False, encoding="utf-8-sig")

    print("2/2: 4 yıllık günlük hastane kan talebi zaman serisi üretiliyor...")
    demand_df = generate_demand_dataset()
    demand_df.to_csv(DEMAND_DATA_PATH, index=False, encoding="utf-8-sig")

    # Doğrulama özeti
    print("\n--- ÜRETİM TAMAMLANDI ---")
    print(f"Bağışçı veri seti : {DONOR_DATA_PATH} ({len(donor_df)} satır, {donor_df.shape[1]} sütun)")
    print(f"Olumlu yanıt oranı (Will_Respond=1): %{donor_df['Will_Respond'].mean() * 100:.2f}")
    print("Bağışçı kan grubu yüzdeleri (%):")
    print((donor_df["Blood_Group"].value_counts(normalize=True) * 100).round(2).to_string())

    print(f"\nTalep veri seti   : {DEMAND_DATA_PATH} ({len(demand_df)} gün, {demand_df.shape[1]} sütun)")
    print(
        f"Günlük toplam talep -> Ortalama: {demand_df['Total_Demand'].mean():.1f}, "
        f"Min: {demand_df['Total_Demand'].min()}, Max: {demand_df['Total_Demand'].max()}"
    )


if __name__ == "__main__":
    main()