import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import TimeSeriesSplit

# Dosya doğrudan çalıştırıldığında config paketinin bulunabilmesi için proje kök dizinini ekle
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    DEMAND_DATA_PATH,
    EMERGENCY_CALL_WEIGHTS,
    MODELS_DIR,
    RANDOM_SEED,
)

# Model ve metrik kayıt yolları
DEMAND_MODEL_PATH = MODELS_DIR / "demand_forecast_model.joblib"
DEMAND_METRICS_PATH = MODELS_DIR / "demand_model_metrics.json"

TEST_HORIZON_DAYS = 365       # Son 1 tam yıl (4 mevsimi eksiksiz test etmek için)
CV_SPLITS = 4                 # En küçük eğitim penceresi 361 gün (~1 yıl) olacak şekilde 4 kat
CV_VAL_DAYS = 180             # Her doğrulama penceresi ~6 ay
THEORETICAL_RMSE_FLOOR = 3.20
THEORETICAL_MAE_FLOOR = 2.55

FEATURE_COLUMNS = [
    "Day_of_Week",
    "Is_Weekend",
    "DayOfYear_Sin",
    "DayOfYear_Cos",
    "Lag_1",
    "Lag_7",
    "Rolling_Mean_7",
    "Rolling_Mean_14",
]
TARGET_COLUMN = "Total_Demand"

# Expanding Window CV ile seçilen, düşük overfitting makasına sahip final LightGBM parametreleri
FINAL_MODEL_PARAMS = {
    "n_estimators": 250,
    "learning_rate": 0.02,
    "num_leaves": 7,
    "max_depth": 3,
    "min_child_samples": 25,
    "reg_alpha": 1.0,
    "reg_lambda": 3.0,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
}


def load_and_prepare_features(filepath=DEMAND_DATA_PATH):
    """
    Günlük talep verisini kronolojik olarak sıralar ve veri sızıntısına (leakage)
    kapalı takvim, gecikme (lag) ve kayan ortalama özniteliklerini üretir.
    """
    df = pd.read_csv(filepath)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    # Döngüsel mevsimsellik (31 Aralık ile 1 Ocak komşuluğunu korur)
    day_of_year = df["Date"].dt.day_of_year
    df["DayOfYear_Sin"] = np.sin(2.0 * np.pi * day_of_year / 365.25)
    df["DayOfYear_Cos"] = np.cos(2.0 * np.pi * day_of_year / 365.25)

    # Gecikmeli değerler (Lag)
    df["Lag_1"] = df[TARGET_COLUMN].shift(1)
    df["Lag_7"] = df[TARGET_COLUMN].shift(7)

    # Kayan ortalamalar: shift(1) ile bugünün gerçek talebi kesinlikle hariç tutulur
    shifted_target = df[TARGET_COLUMN].shift(1)
    df["Rolling_Mean_7"] = shifted_target.rolling(window=7).mean()
    df["Rolling_Mean_14"] = shifted_target.rolling(window=14).mean()

    # İlk 14 gün Rolling_Mean_14 nedeniyle NaN olduğu için temizlenir
    df = df.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)
    return df


def compute_regression_metrics(y_true, y_pred):
    """RMSE (ana metrik), MAE, MAPE (%) ve R2 skorlarını hesaplar."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(mean_absolute_percentage_error(y_true, y_pred) * 100.0)
    r2 = float(r2_score(y_true, y_pred))
    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "mape_pct": round(mape, 2),
        "r2": round(r2, 4),
    }


def build_demand_model(seed=RANDOM_SEED):
    """Düzenlileştirilmiş (regularized) final LightGBM regresyon modelini oluşturur."""
    return LGBMRegressor(
        random_state=seed,
        verbosity=-1,
        **FINAL_MODEL_PARAMS,
    )


def run_timeseries_cv(X_train, y_train, n_splits=CV_SPLITS, val_days=CV_VAL_DAYS, seed=RANDOM_SEED):
    """
    4-Katlı Genişleyen Pencere (Expanding Window) doğrulaması uygular.
    Hem eğitim hem doğrulama RMSE değerlerini ölçerek genelleme makasını (gap) raporlar.
    """
    tscv = TimeSeriesSplit(n_splits=n_splits, test_size=val_days)

    train_rmses, val_rmses = [], []
    val_maes, val_mapes, val_r2s = [], [], []

    for train_idx, val_idx in tscv.split(X_train):
        X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
        X_va, y_va = X_train.iloc[val_idx], y_train.iloc[val_idx]

        model = build_demand_model(seed=seed)
        model.fit(X_tr, y_tr)

        tr_metrics = compute_regression_metrics(y_tr, model.predict(X_tr))
        va_metrics = compute_regression_metrics(y_va, model.predict(X_va))

        train_rmses.append(tr_metrics["rmse"])
        val_rmses.append(va_metrics["rmse"])
        val_maes.append(va_metrics["mae"])
        val_mapes.append(va_metrics["mape_pct"])
        val_r2s.append(va_metrics["r2"])

    train_rmse_mean = float(np.mean(train_rmses))
    val_rmse_mean = float(np.mean(val_rmses))

    return {
        "train_rmse_mean": round(train_rmse_mean, 4),
        "val_rmse_mean": round(val_rmse_mean, 4),
        "val_rmse_std": round(float(np.std(val_rmses)), 4),
        "rmse_gap": round(val_rmse_mean - train_rmse_mean, 4),
        "val_mae_mean": round(float(np.mean(val_maes)), 4),
        "val_mape_mean": round(float(np.mean(val_mapes)), 2),
        "val_r2_mean": round(float(np.mean(val_r2s)), 4),
        "train_rmse_folds": [round(x, 4) for x in train_rmses],
        "val_rmse_folds": [round(x, 4) for x in val_rmses],
    }


def extract_feature_importance(model, feature_names):
    """Bilgi kazancı (gain %) ve bölünme sayısı (split) bazlı öznitelik önem tablosunu çıkarır."""
    booster = model.booster_
    gain_vals = booster.feature_importance(importance_type="gain")
    split_vals = booster.feature_importance(importance_type="split")
    gain_pct = (gain_vals / np.sum(gain_vals)) * 100.0

    return (
        pd.DataFrame(
            {
                "Feature": feature_names,
                "Gain_%": np.round(gain_pct, 2),
                "Split_Count": split_vals,
            }
        )
        .sort_values(by="Gain_%", ascending=False)
        .reset_index(drop=True)
    )


def distribute_demand_by_blood_group(predicted_total_demand):
    """Tahmin edilen toplam günlük talebi acil çağrı yüzdelik ağırlıklarıyla 8 kan grubuna dağıtır."""
    return {
        bg: round(float(predicted_total_demand) * weight, 2)
        for bg, weight in EMERGENCY_CALL_WEIGHTS.items()
    }


def save_artifacts(model, metrics_payload, model_path=DEMAND_MODEL_PATH, metrics_path=DEMAND_METRICS_PATH):
    """Final modeli (.joblib) ve değerlendirme metriklerini (.json) models/ klasörüne kaydeder."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)


def main():
    print("1/4: 4 yıllık günlük talep verisi yükleniyor ve zaman serisi öznitelikleri üretiliyor...")
    df = load_and_prepare_features()

    # Kronolojik ayrım: İlk ~3 yıl eğitim, son 365 gün (tam 1 yıl) test
    train_df = df.iloc[:-TEST_HORIZON_DAYS].copy()
    test_df = df.iloc[-TEST_HORIZON_DAYS:].copy()

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN]

    print(
        f"Eğitim seti: {len(train_df)} gün ({train_df['Date'].min().date()} -> {train_df['Date'].max().date()})"
    )
    print(
        f"Test seti  : {len(test_df)} gün ({test_df['Date'].min().date()} -> {test_df['Date'].max().date()})"
    )
    print(f"Teorik alt sınır referansı -> RMSE: ~{THEORETICAL_RMSE_FLOOR:.2f} | MAE: ~{THEORETICAL_MAE_FLOOR:.2f}")

    print("\n2/4: Expanding Window (4-Katlı TimeSeriesSplit) doğrulaması çalıştırılıyor...")
    cv_summary = run_timeseries_cv(X_train, y_train)

    print("\n--- 4-KATLI EXPANDING WINDOW CV SONUÇLARI (LightGBM) ---")
    print(
        f"  RMSE | Train: {cv_summary['train_rmse_mean']:.4f} | "
        f"Val: {cv_summary['val_rmse_mean']:.4f} (+/- {cv_summary['val_rmse_std']:.4f}) | "
        f"Gap: {cv_summary['rmse_gap']:.4f}"
    )
    print(
        f"  Val MAE: {cv_summary['val_mae_mean']:.4f} | "
        f"Val MAPE: %{cv_summary['val_mape_mean']:.2f} | "
        f"Val R2: {cv_summary['val_r2_mean']:.4f}"
    )
    print(f"  Kat bazlı Val RMSE: {cv_summary['val_rmse_folds']}")

    print("\n3/4: Final LightGBM modeli 1.081 eğitim gününün tamamıyla eğitiliyor...")
    final_model = build_demand_model()
    final_model.fit(X_train, y_train)

    print("4/4: Final model hiç görmediği son 365 günlük test setinde değerlendiriliyor...")
    train_full_metrics = compute_regression_metrics(y_train, final_model.predict(X_train))
    test_metrics = compute_regression_metrics(y_test, final_model.predict(X_test))

    print("\n--- FİNAL MODEL SONUÇLARI (LightGBM Regressor) ---")
    print(
        f"  Eğitim (1081 gün) -> RMSE: {train_full_metrics['rmse']:.4f} | "
        f"MAE: {train_full_metrics['mae']:.4f} | R2: {train_full_metrics['r2']:.4f}"
    )
    print(
        f"  Test   (365 gün)  -> RMSE: {test_metrics['rmse']:.4f} | "
        f"MAE: {test_metrics['mae']:.4f} | MAPE: %{test_metrics['mape_pct']:.2f} | R2: {test_metrics['r2']:.4f}"
    )
    print(f"  Final Test-Train RMSE Makası: {test_metrics['rmse'] - train_full_metrics['rmse']:.4f}")

    importance_df = extract_feature_importance(final_model, FEATURE_COLUMNS)
    print("\n--- ÖZNİTELİK ÖNEM SIRALAMASI (GAIN % VE SPLIT) ---")
    print(importance_df.to_string(index=False))

    # Son test gününün tahmini üzerinden örnek kan grubu dağılımı
    sample_pred = float(final_model.predict(X_test.iloc[[-1]])[0])
    sample_date = test_df["Date"].iloc[-1].strftime("%Y-%m-%d")
    sample_breakdown = distribute_demand_by_blood_group(sample_pred)
    print(f"\nÖrnek Kan Grubu Dağılımı ({sample_date} | Tahmin: {sample_pred:.1f} ünite):")
    print("  " + " | ".join(f"{bg}: {val:.1f}" for bg, val in sample_breakdown.items()))

    metrics_payload = {
        "model_type": "LightGBM Regressor",
        "hyperparameters": FINAL_MODEL_PARAMS,
        "train_days": int(len(train_df)),
        "test_days": int(len(test_df)),
        "theoretical_floor": {"rmse": THEORETICAL_RMSE_FLOOR, "mae": THEORETICAL_MAE_FLOOR},
        "cv_4_fold_expanding": cv_summary,
        "final_train_metrics": train_full_metrics,
        "final_test_metrics": test_metrics,
        "feature_importance_by_gain": importance_df.to_dict(orient="records"),
    }
    save_artifacts(final_model, metrics_payload)

    print(f"\nFinal model kaydedildi    : {DEMAND_MODEL_PATH}")
    print(f"Final metrikler kaydedildi: {DEMAND_METRICS_PATH}")


if __name__ == "__main__":
    main()