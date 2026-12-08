import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# Dosya doğrudan çalıştırıldığında config paketinin bulunabilmesi için proje kök dizinini ekle
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import DONOR_DATA_PATH, MODELS_DIR, RANDOM_SEED

# Model ve metrik kayıt yolları
DONOR_MODEL_PATH = MODELS_DIR / "donor_fatigue_model.joblib"
DONOR_METRICS_PATH = MODELS_DIR / "donor_model_metrics.json"

# ML eğitiminde kullanılacak öznitelikler
# (Donor_ID, Full_Name, Contact_Number, Email KVKK gizlilik gereği modele dahil edilmez)
NUMERIC_FEATURES = [
    "Age",
    "Distance_km",
    "Last_Donation_Days",
    "Is_Eligible",
    "Total_Donations",
    "Notifications_Last_30d",
    "Ignored_Streak",
    "Past_Response_Rate",
]
CATEGORICAL_FEATURES = ["Gender", "Blood_Group"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "Will_Respond"

# Stratified 5-Fold CV ile seçilen final hiperparametreler (düşük overfitting makası + en yüksek Val AUC)
FINAL_MODEL_PARAMS = {
    "n_estimators": 600,
    "learning_rate": 0.01,
    "num_leaves": 15,
    "max_depth": 5,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
}


def load_donor_data(filepath=DONOR_DATA_PATH):
    """Bağışçı veri setini okur; öznitelik matrisi (X) ve hedef vektörü (y) olarak ayırır."""
    df = pd.read_csv(filepath)
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    return X, y


def build_donor_pipeline(seed=RANDOM_SEED):
    """
    Kategorik kodlama (OneHotEncoder) ve düzenlileştirilmiş LightGBM sınıflandırıcısını
    veri sızıntısını (data leakage) önleyecek şekilde tek bir Pipeline içinde birleştirir.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    classifier = LGBMClassifier(
        random_state=seed,
        verbosity=-1,
        **FINAL_MODEL_PARAMS,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def run_stratified_cv(pipeline, X_train, y_train, n_splits=5, seed=RANDOM_SEED):
    """
    Eğitim verisi üzerinde Katmanlı 5-Katlı Çapraz Doğrulama uygular.
    Hem eğitim hem doğrulama skorlarını hesaplayarak genelleme makasını (gap) raporlar.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
    )

    summary = {}
    for metric in scoring:
        train_scores = cv_results[f"train_{metric}"]
        val_scores = cv_results[f"test_{metric}"]
        summary[metric] = {
            "train_mean": round(float(np.mean(train_scores)), 4),
            "val_mean": round(float(np.mean(val_scores)), 4),
            "val_std": round(float(np.std(val_scores)), 4),
            "gap": round(float(np.mean(train_scores) - np.mean(val_scores)), 4),
            "val_folds": [round(float(s), 4) for s in val_scores],
        }

    return summary


def evaluate_on_test(model, X_test, y_test):
    """Final modeli hiç görmediği %20 test seti üzerinde değerlendirir ve Gain bazlı önemi çıkarır."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)

    test_metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
    }

    # Bilgi kazancı (gain) ve bölünme sayısı (split) bazlı öznitelik önem tablosu
    preprocessor = model.named_steps["preprocessor"]
    booster = model.named_steps["classifier"].booster_
    raw_names = preprocessor.get_feature_names_out()
    clean_names = [name.replace("num__", "").replace("cat__", "") for name in raw_names]

    gain_vals = booster.feature_importance(importance_type="gain")
    split_vals = booster.feature_importance(importance_type="split")
    gain_pct = (gain_vals / gain_vals.sum()) * 100.0

    importance_df = (
        pd.DataFrame(
            {
                "Feature": clean_names,
                "Gain_%": np.round(gain_pct, 2),
                "Split_Count": split_vals,
            }
        )
        .sort_values(by="Gain_%", ascending=False)
        .reset_index(drop=True)
    )

    return test_metrics, importance_df


def save_artifacts(model, metrics_payload, model_path=DONOR_MODEL_PATH, metrics_path=DONOR_METRICS_PATH):
    """Eğitilmiş modeli (.joblib) ve değerlendirme metriklerini (.json) models/ klasörüne kaydeder."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)


def main():
    print("1/4: Bağışçı veri seti yükleniyor...")
    X, y = load_donor_data()

    # %80 Eğitim / %20 Test ayrımı (hedef sınıf oranını koruyarak)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_SEED,
    )
    print(f"Eğitim seti: {len(X_train)} satır | Test seti: {len(X_test)} satır")

    print("\n2/4: Stratified 5-Fold Cross-Validation çalıştırılıyor...")
    pipeline = build_donor_pipeline()
    cv_summary = run_stratified_cv(pipeline, X_train, y_train, n_splits=5)

    print("\n--- 5-KATLI ÇAPRAZ DOĞRULAMA SONUÇLARI (Eğitim vs. Doğrulama) ---")
    for metric, vals in cv_summary.items():
        print(
            f"  {metric.upper():<10} | Train: {vals['train_mean']:.4f} | "
            f"Val: {vals['val_mean']:.4f} (+/- {vals['val_std']:.4f}) | Gap: {vals['gap']:.4f}"
        )

    print("\n3/4: Final LightGBM modeli 8.000 eğitim satırının tamamıyla eğitiliyor...")
    pipeline.fit(X_train, y_train)

    print("4/4: Final model %20 test seti üzerinde değerlendiriliyor...")
    test_metrics, importance_df = evaluate_on_test(pipeline, X_test, y_test)

    print("\n--- TEST SETİ SONUÇLARI (2.000 Satır) ---")
    print(f"  ACCURACY  : {test_metrics['accuracy']:.4f}")
    print(f"  PRECISION : {test_metrics['precision']:.4f}")
    print(f"  RECALL    : {test_metrics['recall']:.4f}")
    print(f"  F1 SCORE  : {test_metrics['f1']:.4f}")
    print(f"  ROC-AUC   : {test_metrics['roc_auc']:.4f}")
    cm = test_metrics["confusion_matrix"]
    print(f"  Karmaşıklık Matrisi -> TN: {cm['tn']}, FP: {cm['fp']}, FN: {cm['fn']}, TP: {cm['tp']}")

    print("\n--- EN BELİRLEYİCİ 8 ÖZNİTELİK (GAIN % SIRALAMASI) ---")
    print(importance_df.head(8).to_string(index=False))

    metrics_payload = {
        "model_type": "LightGBM Classifier (Pipeline + OneHotEncoder)",
        "hyperparameters": FINAL_MODEL_PARAMS,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "cv_5_fold": cv_summary,
        "test_metrics": test_metrics,
        "top_features_by_gain": importance_df.head(10).to_dict(orient="records"),
    }
    save_artifacts(pipeline, metrics_payload)

    print(f"\nFinal model kaydedildi    : {DONOR_MODEL_PATH}")
    print(f"Final metrikler kaydedildi: {DONOR_METRICS_PATH}")


if __name__ == "__main__":
    main()