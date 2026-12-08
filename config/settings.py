from pathlib import Path

# Proje ana dizini ve veri kayıt yolları
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

DONOR_DATA_PATH = DATA_DIR / "tr_bagisci_havuzu.csv"
DEMAND_DATA_PATH = DATA_DIR / "tr_hastane_kan_talebi.csv"

# Tekrarlanabilirlik (aynı kodu çalıştırdığında aynı veriyi üretmek için)
RANDOM_SEED = 42

# Veri seti boyutları
NUM_DONORS = 10000
NUM_DAYS = 1460          # 4 yıllık kesintisiz günlük zaman serisi
START_DATE = "2022-01-01"

# Türk Kızılay ulusal kan grubu dağılımı (toplam = 1.000)
TR_BLOOD_GROUP_DISTRIBUTION = {
    "A+": 0.371,
    "0+": 0.298,
    "B+": 0.143,
    "AB+": 0.066,
    "A-": 0.050,
    "0-": 0.042,
    "B-": 0.021,
    "AB-": 0.009,
}

# Kan gruplarına göre acil çağrı / talep ağırlık yüzdeleri (toplam = 1.000)
# Türkiye nüfus oranları + acil travmada evrensel verici (0- ve 0+) önceliği kalibrasyonu
EMERGENCY_CALL_WEIGHTS = {
    "0+": 0.330,
    "A+": 0.320,
    "B+": 0.115,
    "0-": 0.105,   # Nüfusta %4,2 olmasına rağmen acil çağrılarda kritik artış
    "A-": 0.055,
    "AB+": 0.045,
    "B-": 0.020,
    "AB-": 0.010,
}

# Türk Kızılay bağışçı demografi ve yasal kuralları
GENDER_DISTRIBUTION = {
    "Erkek": 0.82,
    "Kadın": 0.18,
}

LEGAL_WAIT_DAYS = {
    "Erkek": 90,
    "Kadın": 120,
}

MIN_DONOR_AGE = 18
MAX_DONOR_AGE = 65

# Hastane günlük talep simülasyonu baz parametresi (tek merkez hastane)
BASE_DAILY_DEMAND = 45.0