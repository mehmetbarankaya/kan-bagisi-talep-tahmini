import json
import sys
from pathlib import Path

import joblib
import pandas as pd

# Dosya doğrudan çalıştırıldığında config paketinin bulunabilmesi için proje kök dizinini ekle
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    DEMAND_DATA_PATH,
    DONOR_DATA_PATH,
    MODELS_DIR,
)

# Model ve metrik dosya yolları (donor_model.py ve demand_forecast.py ile birebir uyumlu)
DONOR_MODEL_PATH = MODELS_DIR / "donor_fatigue_model.joblib"
DONOR_METRICS_PATH = MODELS_DIR / "donor_model_metrics.json"
DEMAND_MODEL_PATH = MODELS_DIR / "demand_forecast_model.joblib"
DEMAND_METRICS_PATH = MODELS_DIR / "demand_model_metrics.json"

# Kızılay yasal tam kan bağışı bekleme süreleri (gün)
LEGAL_WAITING_DAYS = {
    "Erkek": 90,
    "Kadın": 120,
}

# Tam kan / Eritrosit süspansiyonu tıbbi uyumluluk matrisi
# Anahtar: Hastanın (alıcının) kan grubu -> Değer: Kan verebilecek bağışçı grupları
# Sıralama bilinçli olarak birebir eşleşmeden başlayıp kritik '0-' grubunu en sona bırakır.
BLOOD_COMPATIBILITY_MATRIX = {
    "0-": ["0-"],
    "0+": ["0+", "0-"],
    "A-": ["A-", "0-"],
    "A+": ["A+", "A-", "0+", "0-"],
    "B-": ["B-", "0-"],
    "B+": ["B+", "B-", "0+", "0-"],
    "AB-": ["AB-", "A-", "B-", "0-"],
    "AB+": ["AB+", "AB-", "A+", "B+", "A-", "B-", "0+", "0-"],
}


# =============================================================================
# 1. KVKK UYUMLU VERİ MASKELEME FONKSİYONLARI
# =============================================================================

def mask_full_name(full_name):
    """
    Ad ve soyadın her kelimesinde yalnızca ilk harfi açık bırakır, kalanını '*' ile gizler.
    Örnek: 'Zamir Sakarya' -> 'Z**** S******'
    """
    if pd.isna(full_name) or not str(full_name).strip():
        return "***"

    parts = str(full_name).strip().split()
    masked_parts = []
    for part in parts:
        if len(part) <= 1:
            masked_parts.append("*")
        else:
            masked_parts.append(part[0] + "*" * (len(part) - 1))
    return " ".join(masked_parts)


def mask_phone_number(phone):
    """
    Telefon numarasında ülke kodu, operatör kodu ve son iki haneyi koruyup orta kısmı gizler.
    Örnek: '+90 542 819 56 52' -> '+90 542 *** ** 52'
    """
    if pd.isna(phone) or not str(phone).strip():
        return "***"

    text = str(phone).strip()
    parts = text.split()

    # Standart '+90 542 819 56 52' (5 parçalı) formatı
    if len(parts) == 5:
        return f"{parts[0]} {parts[1]} *** ** {parts[4]}"

    # Farklı formatlarda güvenli yedek maskeleme
    if len(text) <= 6:
        return "*" * len(text)
    return f"{text[:4]}***{text[-2:]}"


def mask_email(email):
    """
    E-posta adresinde kullanıcı adının ilk iki karakterini ve alan adını koruyup kalanını gizler.
    Örnek: 'zamir.sakarya5@gmail.com' -> 'za***@gmail.com'
    """
    if pd.isna(email) or "@" not in str(email):
        return "***"

    local_part, domain = str(email).strip().split("@", 1)
    if len(local_part) <= 2:
        masked_local = local_part[0] + "***"
    else:
        masked_local = local_part[:2] + "***"
    return f"{masked_local}@{domain}"


def mask_donor_table(df):
    """
    Bağışçı DataFrame'inin kopyasını oluşturur ve tüm kişisel veri sütunlarını
    KVKK gereği maskeleyerek arayüz/rapor gösterimine güvenli hale getirir.
    """
    masked_df = df.copy()
    if "Full_Name" in masked_df.columns:
        masked_df["Full_Name"] = masked_df["Full_Name"].apply(mask_full_name)
    if "Contact_Number" in masked_df.columns:
        masked_df["Contact_Number"] = masked_df["Contact_Number"].apply(mask_phone_number)
    if "Email" in masked_df.columns:
        masked_df["Email"] = masked_df["Email"].apply(mask_email)
    return masked_df


# =============================================================================
# 2. TIBBİ KAN GRUBU UYUMLULUK YARDIMCILARI
# =============================================================================

def get_compatible_donor_groups(patient_blood_group, include_compatible=True):
    """
    Hastanın ihtiyaç duyduğu kan grubuna tıbben kan verebilecek bağışçı gruplarını döndürür.
    include_compatible=False verilirse yalnızca birebir (exact) kan grubunu döndürür.
    """
    group = str(patient_blood_group).strip().upper()
    if group not in BLOOD_COMPATIBILITY_MATRIX:
        valid_groups = ", ".join(BLOOD_COMPATIBILITY_MATRIX.keys())
        raise ValueError(f"Geçersiz kan grubu: '{group}'. Geçerli değerler: {valid_groups}")

    if not include_compatible:
        return [group]
    return list(BLOOD_COMPATIBILITY_MATRIX[group])


def get_match_type_label(patient_blood_group, donor_blood_group):
    """Bağışçının hasta ile birebir mi yoksa uyumlu alternatif mi eşleştiğini etiketler."""
    p_group = str(patient_blood_group).strip().upper()
    d_group = str(donor_blood_group).strip().upper()

    if p_group == d_group:
        return "Birebir Eşleşme"
    if d_group in BLOOD_COMPATIBILITY_MATRIX.get(p_group, []):
        return "Uyumlu Alternatif"
    return "Uyumsuz"


# =============================================================================
# 3. YASAL UYGUNLUK VE YORGUNLUK ETİKETLEYİCİLERİ
# =============================================================================

def calculate_remaining_wait_days(gender, last_donation_days):
    """
    Bağışçının cinsiyetine ve son bağışından bu yana geçen gün sayısına göre
    yasal bekleme süresinin bitmesine kaç gün kaldığını hesaplar (uygunsa 0 döner).
    """
    required_days = LEGAL_WAITING_DAYS.get(str(gender).strip(), 120)
    remaining = required_days - int(last_donation_days)
    return max(0, remaining)


def is_legally_eligible(gender, last_donation_days):
    """Bağışçının Kızılay yasal bekleme süresini doldurup doldurmadığını döndürür."""
    return calculate_remaining_wait_days(gender, last_donation_days) == 0


def classify_fatigue_level(notifications_last_30d, ignored_streak):
    """
    Son 30 gündeki bildirim sayısı ve üst üste yanıtsız bırakılan çağrı sayısına göre
    bağışçının çağrı yorgunluğu risk seviyesini belirler.
    """
    notif = int(notifications_last_30d)
    streak = int(ignored_streak)

    if streak >= 3 or notif >= 4:
        return "Yüksek Yorgunluk"
    if streak >= 1 or notif >= 2:
        return "Orta Yorgunluk"
    return "Düşük (Dinlenmiş)"


# =============================================================================
# 4. MERKEZİ VERİ, MODEL VE METRİK YÜKLEYİCİLERİ
# =============================================================================

def _ensure_file_exists(filepath, hint_command):
    """Hedef dosya yoksa kullanıcıya hangi scripti çalıştırması gerektiğini açıkça bildirir."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"Dosya bulunamadı: {path}\n"
            f"Önce şu komutu çalıştırın: {hint_command}"
        )
    return path


def load_donor_pool(filepath=DONOR_DATA_PATH):
    """10.000 bağışçılık sentetik havuz CSV dosyasını yükler."""
    path = _ensure_file_exists(filepath, "python src/data_generator.py")
    return pd.read_csv(path)


def load_demand_history(filepath=DEMAND_DATA_PATH):
    """4 yıllık günlük hastane kan talebi CSV dosyasını tarih sıralı olarak yükler."""
    path = _ensure_file_exists(filepath, "python src/data_generator.py")
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date").reset_index(drop=True)


def load_donor_model(filepath=DONOR_MODEL_PATH):
    """Eğitilmiş bağışçı yorgunluğu LightGBM Pipeline modelini yükler."""
    path = _ensure_file_exists(filepath, "python src/donor_model.py")
    return joblib.load(path)


def load_demand_model(filepath=DEMAND_MODEL_PATH):
    """Eğitilmiş günlük kan talebi LightGBM regresyon modelini yükler."""
    path = _ensure_file_exists(filepath, "python src/demand_forecast.py")
    return joblib.load(path)


def load_model_metrics(model_type):
    """
    Kaydedilmiş JSON metrik raporlarını yükler.
    model_type: 'donor' veya 'demand'
    """
    if model_type == "donor":
        path = _ensure_file_exists(DONOR_METRICS_PATH, "python src/donor_model.py")
    elif model_type == "demand":
        path = _ensure_file_exists(DEMAND_METRICS_PATH, "python src/demand_forecast.py")
    else:
        raise ValueError("model_type yalnızca 'donor' veya 'demand' olabilir.")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# =============================================================================
# DOĞRULAMA TESTİ
# =============================================================================

def run_self_test():
    """Tüm yardımcı fonksiyonların veri setleri ve modellerle uyumunu doğrular."""
    print("=== 1. KVKK MASKELEME TESTİ ===")
    donor_df = load_donor_pool()
    sample_raw = donor_df[["Donor_ID", "Full_Name", "Contact_Number", "Email"]].head(3)
    sample_masked = mask_donor_table(sample_raw)
    print("Ham ilk 3 kayıt:")
    print(sample_raw.to_string(index=False))
    print("\nMaskelenmiş ilk 3 kayıt:")
    print(sample_masked.to_string(index=False))

    print("\n=== 2. KAN GRUBU UYUMLULUK TESTİ ===")
    for bg in ["0-", "A+", "AB+"]:
        exact_only = get_compatible_donor_groups(bg, include_compatible=False)
        all_compat = get_compatible_donor_groups(bg, include_compatible=True)
        print(f"  Hasta {bg:<3} | Sadece Birebir: {exact_only} | Tüm Uyumlu: {all_compat}")
    print(f"  Etiket Kontrolü (A+ hasta, 0- bağışçı): {get_match_type_label('A+', '0-')}")

    print("\n=== 3. YASAL UYGUNLUK VE YORGUNLUK TESTİ ===")
    print(f"  Kadın, 95 gün  -> Uygun mu: {is_legally_eligible('Kadın', 95)} | Kalan gün: {calculate_remaining_wait_days('Kadın', 95)}")
    print(f"  Erkek, 95 gün  -> Uygun mu: {is_legally_eligible('Erkek', 95)} | Kalan gün: {calculate_remaining_wait_days('Erkek', 95)}")
    print(f"  0 bildirim, 0 ihmal -> {classify_fatigue_level(0, 0)}")
    print(f"  2 bildirim, 1 ihmal -> {classify_fatigue_level(2, 1)}")
    print(f"  4 bildirim, 3 ihmal -> {classify_fatigue_level(4, 3)}")

    print("\n=== 4. VERİ, MODEL VE METRİK YÜKLEME TESTİ ===")
    demand_df = load_demand_history()
    donor_model = load_donor_model()
    demand_model = load_demand_model()
    donor_metrics = load_model_metrics("donor")
    demand_metrics = load_model_metrics("demand")

    print(f"  Bağışçı havuzu yüklendi : {len(donor_df)} satır")
    print(f"  Talep geçmişi yüklendi  : {len(demand_df)} gün")
    print(f"  Bağışçı modeli yüklendi : {type(donor_model).__name__} (Test ROC-AUC: {donor_metrics['test_metrics']['roc_auc']})")
    print(f"  Talep modeli yüklendi   : {type(demand_model).__name__} (Test RMSE: {demand_metrics['final_test_metrics']['rmse']})")
    print("\nTÜM YARDIMCI FONKSİYON TESTLERİ BAŞARIYLA TAMAMLANDI.")


if __name__ == "__main__":
    run_self_test()