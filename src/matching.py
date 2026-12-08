import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Dosya doğrudan çalıştırıldığında src ve config paketlerinin bulunabilmesi için proje kök dizinini ekle
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.donor_model import FEATURE_COLUMNS
from src.utils import (
    classify_fatigue_level,
    get_compatible_donor_groups,
    get_match_type_label,
    load_donor_model,
    load_donor_pool,
    mask_donor_table,
)

# Aciliyet modlarına göre bileşik skor ağırlıkları ve güvenlik çarpanları
URGENCY_CONFIGS = {
    "Normal": {
        "w_prob": 0.55,          # ML yanıt olasılığı ağırlığı
        "w_dist": 0.25,          # Mesafe yakınlık ağırlığı
        "w_compat": 0.20,        # Kan grubu uyumu / 0- koruma ağırlığı
        "safety_factor": 1.25,   # Beklenen dönüş güvenlik çarpanı (alpha)
    },
    "Kritik": {
        "w_prob": 0.45,
        "w_dist": 0.40,          # Kritik vakalarda hızlı ulaşım (mesafe) öncelik kazanır
        "w_compat": 0.15,
        "safety_factor": 1.50,   # Daha yüksek güvence payı
    },
}

# Arayüz ve raporlarda gösterilecek KVKK maskeli çıktı sütunları
OUTPUT_COLUMNS = [
    "Donor_ID",
    "Full_Name",
    "Gender",
    "Blood_Group",
    "Match_Type",
    "Last_Donation_Days",
    "Distance_km",
    "Response_Prob_%",
    "Match_Score",
    "Fatigue_Level",
    "Contact_Number",
    "Email",
]


def calculate_compatibility_score(patient_blood_group, donor_blood_group):
    """
    Kan grubu koruma puanını (0.0 - 1.0) hesaplar:
    - Birebir eşleşme (ör. A+ -> A+): 1.0
    - Kritik '0-' genel vericinin farklı bir gruba atanması: 0.2 (stok koruma cezası)
    - Diğer tıbbi uyumlu alternatifler: 0.6
    """
    p_group = str(patient_blood_group).strip().upper()
    d_group = str(donor_blood_group).strip().upper()

    if p_group == d_group:
        return 1.0
    if d_group == "0-":
        return 0.2
    return 0.6


def filter_base_candidates(
    donor_df,
    patient_blood_group,
    include_compatible=True,
    exclude_high_fatigue=True,
):
    """
    Mesafe adımından önce esnetilemez yasal, tıbbi ve yorgunluk filtrelerini uygular.
    Ayrıca geleneksel toplu çağrı kıyaslaması için yasal+tıbbi uygun toplam sayıyı döndürür.
    """
    compatible_groups = get_compatible_donor_groups(
        patient_blood_group, include_compatible=include_compatible
    )

    # 1. Yasal bekleme süresi (Is_Eligible == 1 -> Erkek >= 90, Kadın >= 120 gün) ve tıbbi uyum
    legal_and_medical = donor_df[
        (donor_df["Is_Eligible"] == 1) & (donor_df["Blood_Group"].isin(compatible_groups))
    ].copy()

    pool_eligible_compatible_count = int(len(legal_and_medical))

    if legal_and_medical.empty:
        legal_and_medical["Fatigue_Level"] = pd.Series(dtype="object")
        return legal_and_medical, pool_eligible_compatible_count

    # Yorgunluk risk etiketlerini hesapla
    legal_and_medical["Fatigue_Level"] = [
        classify_fatigue_level(n, s)
        for n, s in zip(
            legal_and_medical["Notifications_Last_30d"],
            legal_and_medical["Ignored_Streak"],
        )
    ]

    # 2. İsteğe bağlı yüksek yorgunluk dinlendirme filtresi
    if exclude_high_fatigue:
        candidates = legal_and_medical[
            legal_and_medical["Fatigue_Level"] != "Yüksek Yorgunluk"
        ].copy()
    else:
        candidates = legal_and_medical

    return candidates, pool_eligible_compatible_count


def predict_response_probabilities(candidates_df, donor_model):
    """
    Eğitilmiş LightGBM Pipeline modeliyle her aday bağışçının çağrıya olumlu yanıt
    verme olasılığını (0.0 - 1.0) tahmin eder.
    """
    scored = candidates_df.copy()
    if scored.empty:
        scored["Response_Prob"] = pd.Series(dtype="float64")
        return scored

    X_candidates = scored[FEATURE_COLUMNS]
    scored["Response_Prob"] = donor_model.predict_proba(X_candidates)[:, 1]
    return scored


def expand_search_radius(
    scored_candidates,
    target_expected_responses,
    initial_radius_km=10.0,
    max_radius_km=50.0,
    expansion_mode="arithmetic",
    arithmetic_step_km=5.0,
    geometric_factor=1.5,
):
    """
    Başlangıç yarıçapından başlayarak kümülatif beklenen dönüş (sum(P_yanıt)) hedefi
    sağlanana veya max_radius_km tavanına ulaşılana kadar yarıçapı aritmetik (+km)
    ya da geometrik (*çarpan) olarak genişletir.
    """
    if initial_radius_km <= 0 or max_radius_km < initial_radius_km:
        raise ValueError("initial_radius_km pozitif ve max_radius_km >= initial_radius_km olmalıdır.")
    if expansion_mode == "arithmetic" and arithmetic_step_km <= 0:
        raise ValueError("Aritmetik artış adımı (arithmetic_step_km) pozitif olmalıdır.")
    if expansion_mode == "geometric" and geometric_factor <= 1.0:
        raise ValueError("Geometrik artış çarpanı (geometric_factor) 1.0'dan büyük olmalıdır.")
    if expansion_mode not in ("arithmetic", "geometric"):
        raise ValueError("expansion_mode yalnızca 'arithmetic' veya 'geometric' olabilir.")

    current_radius = float(initial_radius_km)
    expansion_log = []
    radius_candidates = scored_candidates.iloc[0:0].copy()
    target_met = False

    while True:
        radius_candidates = scored_candidates[
            scored_candidates["Distance_km"] <= current_radius
        ].copy()
        expected_sum = float(radius_candidates["Response_Prob"].sum())
        target_met = expected_sum >= target_expected_responses

        expansion_log.append(
            {
                "step": len(expansion_log) + 1,
                "radius_km": round(current_radius, 2),
                "candidate_count": int(len(radius_candidates)),
                "max_expected_responses": round(expected_sum, 2),
                "target_met": bool(target_met),
            }
        )

        # Hedefe ulaşıldıysa veya maksimum tavan yarıçapa gelindiyse döngüyü sonlandır
        if target_met or current_radius >= max_radius_km:
            break

        # Bir sonraki halkayı hesapla
        if expansion_mode == "arithmetic":
            next_radius = current_radius + float(arithmetic_step_km)
        else:
            next_radius = round(current_radius * float(geometric_factor), 2)
            # Çok küçük başlangıç yarıçaplarında yuvarlama takılmasını önle
            if next_radius <= current_radius:
                next_radius = current_radius + 0.5

        current_radius = min(float(max_radius_km), round(next_radius, 2))

    return radius_candidates, round(current_radius, 2), target_met, expansion_log


def compute_match_scores(radius_candidates, patient_blood_group, final_radius_km, urgency_mode="Normal"):
    """
    Ulaşılan son yarıçapa (final_radius_km) göre mesafeyi dinamik normalize eder,
    kan grubu koruma puanı ve ML yanıt olasılığı ile 0-100 arası Match_Score hesaplar.
    """
    if urgency_mode not in URGENCY_CONFIGS:
        raise ValueError(f"Geçersiz aciliyet modu: '{urgency_mode}'. Geçerli değerler: {list(URGENCY_CONFIGS.keys())}")

    ranked = radius_candidates.copy()
    if ranked.empty:
        return ranked

    cfg = URGENCY_CONFIGS[urgency_mode]
    safe_radius = max(float(final_radius_km), 1e-6)

    # Dinamik mesafe yakınlık skoru [0, 1]
    ranked["Distance_Score"] = np.clip(1.0 - (ranked["Distance_km"] / safe_radius), 0.0, 1.0)

    # Kan grubu uyumluluk ve 0- koruma skoru
    ranked["Compat_Score"] = ranked["Blood_Group"].apply(
        lambda bg: calculate_compatibility_score(patient_blood_group, bg)
    )
    ranked["Match_Type"] = ranked["Blood_Group"].apply(
        lambda bg: get_match_type_label(patient_blood_group, bg)
    )

    # Bileşik öncelik skoru (0 - 100)
    ranked["Match_Score"] = (
        100.0
        * (
            cfg["w_prob"] * ranked["Response_Prob"]
            + cfg["w_dist"] * ranked["Distance_Score"]
            + cfg["w_compat"] * ranked["Compat_Score"]
        )
    ).round(2)

    ranked["Response_Prob_%"] = (ranked["Response_Prob"] * 100.0).round(1)

    # En yüksek Match_Score -> eşitlikte yüksek yanıt olasılığı -> daha yakın mesafe
    ranked = ranked.sort_values(
        by=["Match_Score", "Response_Prob", "Distance_km"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    return ranked


def select_optimal_donors(ranked_candidates, target_expected_responses):
    """
    Sıralı listeden en üstten başlayarak kümülatif beklenen dönüş hedefi dolana kadar
    minimum sayıda bağışçı seçer (gereksiz toplu bildirim / spam önleme).
    """
    if ranked_candidates.empty:
        return ranked_candidates.copy(), 0.0

    cum_probs = ranked_candidates["Response_Prob"].cumsum().to_numpy()
    met_indices = np.where(cum_probs >= target_expected_responses)[0]

    if len(met_indices) > 0:
        cutoff = int(met_indices[0]) + 1
    else:
        cutoff = len(ranked_candidates)

    selected = ranked_candidates.iloc[:cutoff].copy()
    achieved_expected = float(selected["Response_Prob"].sum())
    return selected, round(achieved_expected, 2)


def find_matching_donors(
    patient_blood_group,
    units_needed,
    urgency_mode="Normal",
    include_compatible=True,
    exclude_high_fatigue=True,
    initial_radius_km=10.0,
    max_radius_km=50.0,
    expansion_mode="arithmetic",
    arithmetic_step_km=5.0,
    geometric_factor=1.5,
    donor_df=None,
    donor_model=None,
):
    """
    Ana eşleştirme hattı:
    1) Yasal, tıbbi ve yorgunluk filtrelemesi
    2) LightGBM yanıt olasılığı tahmini
    3) Kademeli yarıçap genişletme (aritmetik veya geometrik)
    4) Dinamik bileşik skorlama ve minimum çağrı seçimi
    5) KVKK maskelemesi ve bildirim tasarrufu raporu
    """
    if units_needed <= 0:
        raise ValueError("İhtiyaç duyulan ünite sayısı (units_needed) en az 1 olmalıdır.")
    if urgency_mode not in URGENCY_CONFIGS:
        raise ValueError(f"Geçersiz aciliyet modu: '{urgency_mode}'.")

    # Veri ve model dışarıdan verilmediyse merkezi yükleyicilerle oku
    if donor_df is None:
        donor_df = load_donor_pool()
    if donor_model is None:
        donor_model = load_donor_model()

    safety_factor = URGENCY_CONFIGS[urgency_mode]["safety_factor"]
    target_expected = round(float(units_needed) * safety_factor, 2)

    # Adım 1 & 2: Taban filtreleme ve ML olasılık tahmini
    base_candidates, pool_eligible_count = filter_base_candidates(
        donor_df=donor_df,
        patient_blood_group=patient_blood_group,
        include_compatible=include_compatible,
        exclude_high_fatigue=exclude_high_fatigue,
    )
    scored_candidates = predict_response_probabilities(base_candidates, donor_model)

    # Adım 3: Kademeli yarıçap genişletme
    radius_candidates, final_radius_km, target_met, expansion_log = expand_search_radius(
        scored_candidates=scored_candidates,
        target_expected_responses=target_expected,
        initial_radius_km=initial_radius_km,
        max_radius_km=max_radius_km,
        expansion_mode=expansion_mode,
        arithmetic_step_km=arithmetic_step_km,
        geometric_factor=geometric_factor,
    )

    # Adım 4: Dinamik bileşik skorlama ve akıllı çağrı seçimi
    ranked_candidates = compute_match_scores(
        radius_candidates=radius_candidates,
        patient_blood_group=patient_blood_group,
        final_radius_km=final_radius_km,
        urgency_mode=urgency_mode,
    )
    selected_raw, achieved_expected = select_optimal_donors(ranked_candidates, target_expected)

    # Adım 5: KVKK maskelemesi
    if selected_raw.empty:
        recommended_masked = pd.DataFrame(columns=OUTPUT_COLUMNS)
    else:
        recommended_masked = mask_donor_table(selected_raw)[OUTPUT_COLUMNS].reset_index(drop=True)

    # Bildirim tasarrufu ve özet istatistikler
    selected_count = int(len(recommended_masked))
    saved_vs_pool = max(0, pool_eligible_count - selected_count)
    saved_pct_vs_pool = (
        round((saved_vs_pool / pool_eligible_count) * 100.0, 2)
        if pool_eligible_count > 0
        else 0.0
    )

    warning_message = None
    if not target_met:
        suggestions = []
        if not include_compatible:
            suggestions.append("uyumlu alternatif kan gruplarını açın")
        if exclude_high_fatigue:
            suggestions.append("yüksek yorgunluk filtresini esnetin")
        if max_radius_km < 50.0:
            suggestions.append("maksimum yarıçapı artırın")
        hint = " / ".join(suggestions) if suggestions else "bölge kan merkezi desteği talep edin"
        warning_message = (
            f"{final_radius_km} km tavan yarıçapında beklenen dönüş ({achieved_expected}) "
            f"hedefin ({target_expected}) altında kaldı. Öneri: {hint}."
        )

    summary = {
        "patient_blood_group": str(patient_blood_group).strip().upper(),
        "units_needed": int(units_needed),
        "urgency_mode": urgency_mode,
        "safety_factor": safety_factor,
        "include_compatible": bool(include_compatible),
        "exclude_high_fatigue": bool(exclude_high_fatigue),
        "expansion_mode": expansion_mode,
        "initial_radius_km": float(initial_radius_km),
        "final_radius_km": float(final_radius_km),
        "radius_expanded": bool(final_radius_km > float(initial_radius_km)),
        "expansion_steps": len(expansion_log),
        "target_expected_responses": target_expected,
        "achieved_expected_responses": achieved_expected,
        "target_met": bool(target_met),
        "pool_eligible_compatible_count": pool_eligible_count,
        "radius_candidate_count": int(len(radius_candidates)),
        "selected_donor_count": selected_count,
        "saved_notifications_vs_pool": saved_vs_pool,
        "saved_pct_vs_pool": saved_pct_vs_pool,
        "avg_distance_km": round(float(selected_raw["Distance_km"].mean()), 2) if selected_count > 0 else 0.0,
        "avg_response_prob_pct": round(float(selected_raw["Response_Prob_%"].mean()), 1) if selected_count > 0 else 0.0,
        "exact_match_count": int((selected_raw["Match_Type"] == "Birebir Eşleşme").sum()) if selected_count > 0 else 0,
        "universal_0neg_used_count": int((selected_raw["Blood_Group"] == "0-").sum()) if selected_count > 0 else 0,
        "warning_message": warning_message,
    }

    return {
        "recommended_donors": recommended_masked,
        "summary": summary,
        "expansion_log": expansion_log,
    }


# =============================================================================
# SENARYO VE STRES TESTLERİ
# =============================================================================

def print_scenario_report(title, result, max_rows=6):
    """Eşleştirme sonucunu, yarıçap genişleme izini ve maskelenmiş tabloyu ekrana basar."""
    s = result["summary"]
    print(f"\n{'=' * 92}")
    print(f"SENARYO: {title}")
    print(f"{'=' * 92}")
    print(
        f"  Talep       : {s['patient_blood_group']} | {s['units_needed']} ünite | "
        f"Mod: {s['urgency_mode']} (alpha={s['safety_factor']})"
    )
    print(
        f"  Yarıçap     : {s['initial_radius_km']} km -> {s['final_radius_km']} km "
        f"({s['expansion_mode']}, {s['expansion_steps']} adım)"
    )
    print(
        f"  Hedef/Dönüş : Hedef >= {s['target_expected_responses']} | "
        f"Beklenen: {s['achieved_expected_responses']} | Hedef Sağlandı mı: {s['target_met']}"
    )
    print(
        f"  Spam Önleme : Toplu çağrı {s['pool_eligible_compatible_count']} kişi yerine "
        f"yalnızca {s['selected_donor_count']} kişiye bildirim "
        f"(%{s['saved_pct_vs_pool']} tasarruf / {s['saved_notifications_vs_pool']} gereksiz bildirim engellendi)"
    )
    print(
        f"  Seçim Özeti : Ort. Mesafe {s['avg_distance_km']} km | "
        f"Ort. Yanıt Olasılığı %{s['avg_response_prob_pct']} | "
        f"Birebir: {s['exact_match_count']}/{s['selected_donor_count']} | "
        f"Kullanılan 0-: {s['universal_0neg_used_count']}"
    )

    if s["warning_message"]:
        print(f"  UYARI       : {s['warning_message']}")

    print("\n  Yarıçap Genişleme İzi:")
    for step in result["expansion_log"]:
        durum = "YETERLİ" if step["target_met"] else "Yetersiz -> Genişletiliyor"
        print(
            f"    Adım {step['step']}: {step['radius_km']:>5.2f} km | "
            f"Aday: {step['candidate_count']:>4d} | "
            f"Maks. Beklenen Dönüş: {step['max_expected_responses']:>6.2f} | {durum}"
        )

    print(
        f"\n  Önerilen Bağışçılar (İlk {min(max_rows, len(result['recommended_donors']))} / "
        f"{len(result['recommended_donors'])} - KVKK Maskeli):"
    )
    if result["recommended_donors"].empty:
        print("    (Uygun bağışçı bulunamadı)")
    else:
        display_cols = [
            "Donor_ID",
            "Full_Name",
            "Gender",
            "Blood_Group",
            "Last_Donation_Days",
            "Distance_km",
            "Response_Prob_%",
            "Match_Score",
            "Fatigue_Level",
        ]
        print(result["recommended_donors"][display_cols].head(max_rows).to_string(index=False))


def run_matching_tests():
    """Standart çağrı, aritmetik/geometrik yarıçap genişleme stres testleri ve tavan uyarısı testi."""
    donor_df = load_donor_pool()
    donor_model = load_donor_model()

    # Senaryo 1: Standart yaygın grup (A+) - İlk halkada tamamlanmalı
    res1 = find_matching_donors(
        patient_blood_group="A+",
        units_needed=5,
        urgency_mode="Normal",
        include_compatible=False,
        exclude_high_fatigue=True,
        initial_radius_km=10.0,
        max_radius_km=50.0,
        expansion_mode="arithmetic",
        arithmetic_step_km=5.0,
        donor_df=donor_df,
        donor_model=donor_model,
    )
    print_scenario_report("1) Standart Çağrı (A+, 5 Ünite, Normal, 10 km)", res1)

    # Senaryo 2: Stres Testi (Aritmetik Genişleme) - AB- 20 ünite, 3 km'den +5 km büyümeli
    res2 = find_matching_donors(
        patient_blood_group="AB-",
        units_needed=20,
        urgency_mode="Kritik",
        include_compatible=False,
        exclude_high_fatigue=True,
        initial_radius_km=3.0,
        max_radius_km=50.0,
        expansion_mode="arithmetic",
        arithmetic_step_km=5.0,
        donor_df=donor_df,
        donor_model=donor_model,
    )
    print_scenario_report("2) Stres Testi - Aritmetik Genişleme (AB-, 20 Ünite, Kritik, 3 km, +5 km)", res2)

    # Senaryo 3: Stres Testi (Geometrik Genişleme) - 0- 25 ünite, 3 km'den x1.5 büyümeli
    res3 = find_matching_donors(
        patient_blood_group="0-",
        units_needed=25,
        urgency_mode="Kritik",
        include_compatible=True,   # 0- yalnızca 0- alabilir
        exclude_high_fatigue=True,
        initial_radius_km=3.0,
        max_radius_km=50.0,
        expansion_mode="geometric",
        geometric_factor=1.5,
        donor_df=donor_df,
        donor_model=donor_model,
    )
    print_scenario_report("3) Stres Testi - Geometrik Genişleme (0-, 25 Ünite, Kritik, 3 km, x1.5)", res3)

    # Senaryo 4: Tavan Yarıçap Uyarısı Testi - Aşırı kıtlıkta sonsuz döngüye girmeden öneri üretmeli
    res4 = find_matching_donors(
        patient_blood_group="AB-",
        units_needed=45,
        urgency_mode="Kritik",
        include_compatible=False,
        exclude_high_fatigue=True,
        initial_radius_km=5.0,
        max_radius_km=25.0,
        expansion_mode="arithmetic",
        arithmetic_step_km=5.0,
        donor_df=donor_df,
        donor_model=donor_model,
    )
    print_scenario_report("4) Uç Senaryo - Yetersiz Havuz ve Tavan Uyarısı (AB-, 45 Ünite, Maks 25 km)", res4, max_rows=3)


if __name__ == "__main__":
    run_matching_tests()