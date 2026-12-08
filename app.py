import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# Proje kök dizinini Python arama yoluna ekle
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import EMERGENCY_CALL_WEIGHTS
from src.demand_forecast import (
    FEATURE_COLUMNS as DEMAND_FEATURE_COLUMNS,
    distribute_demand_by_blood_group,
)
from src.matching import URGENCY_CONFIGS, find_matching_donors
from src.utils import (
    BLOOD_COMPATIBILITY_MATRIX,
    classify_fatigue_level,
    get_compatible_donor_groups,
    load_demand_history,
    load_demand_model,
    load_donor_model,
    load_donor_pool,
)

# Türkçe gün isimleri (işletim sistemi yerel ayarlarından bağımsız çalışması için)
TURKISH_DAYS = {
    0: "Pazartesi",
    1: "Salı",
    2: "Çarşamba",
    3: "Perşembe",
    4: "Cuma",
    5: "Cumartesi",
    6: "Pazar",
}

BLOOD_GROUPS_ORDER = list(EMERGENCY_CALL_WEIGHTS.keys())


# =============================================================================
# ÖNBELLEKLENMİŞ VERİ VE MODEL YÜKLEYİCİLERİ
# =============================================================================

@st.cache_data(show_spinner="Veri setleri yükleniyor...")
def get_cached_datasets():
    """CSV veri setlerini önbellekte tutar."""
    donor_df = load_donor_pool()
    demand_df = load_demand_history()
    return donor_df, demand_df


@st.cache_resource(show_spinner="Tahmin modelleri yükleniyor...")
def get_cached_models():
    """Eğitilmiş modelleri bellekte tek sefer yükler."""
    donor_model = load_donor_model()
    demand_model = load_demand_model()
    return donor_model, demand_model


# =============================================================================
# ÖZYİNELEMELİ (RECURSIVE) ÇOK ADIMLI TALEP TAHMİNİ
# =============================================================================

def forecast_future_demand(demand_df, demand_model, horizon_days=7):
    """
    Son bilinen günlük talepleri kullanarak ileriye dönük horizon_days gün boyunca
    özyinelemeli (recursive) tahmin üretir ve her günü 8 kan grubuna dağıtır.
    """
    ordered = demand_df.sort_values("Date").reset_index(drop=True)
    history_values = ordered["Total_Demand"].astype(float).tolist()
    last_date = ordered["Date"].max()

    forecast_rows = []
    for step in range(1, int(horizon_days) + 1):
        next_date = last_date + pd.Timedelta(days=step)
        day_of_week = int(next_date.dayofweek)
        is_weekend = 1 if day_of_week >= 5 else 0
        day_of_year = int(next_date.dayofyear)

        feature_row = pd.DataFrame(
            [
                {
                    "Day_of_Week": day_of_week,
                    "Is_Weekend": is_weekend,
                    "DayOfYear_Sin": float(np.sin(2.0 * np.pi * day_of_year / 365.25)),
                    "DayOfYear_Cos": float(np.cos(2.0 * np.pi * day_of_year / 365.25)),
                    "Lag_1": float(history_values[-1]),
                    "Lag_7": float(history_values[-7]),
                    "Rolling_Mean_7": float(np.mean(history_values[-7:])),
                    "Rolling_Mean_14": float(np.mean(history_values[-14:])),
                }
            ],
            columns=DEMAND_FEATURE_COLUMNS,
        )

        predicted_total = max(0.0, float(demand_model.predict(feature_row)[0]))
        history_values.append(predicted_total)

        blood_breakdown = distribute_demand_by_blood_group(predicted_total)
        row_data = {
            "Date": next_date,
            "Tarih": next_date.strftime("%Y-%m-%d"),
            "Gün": TURKISH_DAYS[day_of_week],
            "Hafta Sonu": "Evet" if is_weekend else "Hayır",
            "Tahmini_Talep": round(predicted_total, 1),
        }
        row_data.update(blood_breakdown)
        forecast_rows.append(row_data)

    return pd.DataFrame(forecast_rows)


# =============================================================================
# SEKME 1: ACİL KAN EŞLEŞTİRME VE ÇAĞRI MOTORU
# =============================================================================

def render_matching_tab(donor_df, donor_model):
    """Acil kan talebi için kullanıcı tetiklemeli akıllı bağışçı eşleştirme ekranı."""
    st.subheader("Acil Kan İhtiyacı ve Akıllı Bağışçı Eşleştirme")
    st.caption(
        "Yasal bekleme süresi (Erkek ≥ 90 gün, Kadın ≥ 120 gün) arka planda zorunlu kural olarak uygulanır. "
        "Kişisel veriler tüm tablo ve dışa aktarımlarda KVKK uyumlu olarak maskelenir."
    )

    with st.container(border=True):
        col1, col2, col3, col4 = st.columns([1.2, 1.1, 1.2, 1.5])

        with col1:
            patient_bg = st.selectbox(
                "İhtiyaç Duyulan Kan Grubu",
                options=list(BLOOD_COMPATIBILITY_MATRIX.keys()),
                index=3,  # Varsayılan: A+
            )

        with col2:
            units_needed = st.number_input(
                "Gereken Ünite Sayısı",
                min_value=1,
                max_value=50,
                value=5,
                step=1,
            )

        with col3:
            urgency_mode = st.radio(
                "Aciliyet Modu",
                options=list(URGENCY_CONFIGS.keys()),
                horizontal=True,
                help="Kritik modda mesafe önceliği ve güvenlik çarpanı yükselir.",
            )

        with col4:
            include_compatible = st.toggle(
                "Uyumlu alternatif grupları dahil et",
                value=True,
                help="Kritik 0- genel vericileri diğer gruplara atanırken otomatik koruma cezası uygulanır.",
            )
            exclude_high_fatigue = st.toggle(
                "Yüksek yorgunluklu bağışçıları dinlendir",
                value=True,
                help="Son 30 günde ≥4 bildirim alan veya ≥3 çağrıyı yanıtsız bırakanları korur.",
            )

        st.divider()

        rcol1, rcol2, rcol3, rcol4 = st.columns([1.2, 1.2, 1.3, 1.3])
        with rcol1:
            initial_radius = st.slider(
                "Başlangıç Yarıçapı (km)",
                min_value=2.0,
                max_value=30.0,
                value=10.0,
                step=1.0,
            )

        with rcol2:
            max_radius = st.slider(
                "Tavan Yarıçapı (km)",
                min_value=float(initial_radius) + 1.0 if initial_radius < 50.0 else 50.0,
                max_value=50.0,
                value=50.0,
                step=1.0,
            )

        with rcol3:
            expansion_label = st.selectbox(
                "Yarıçap Genişleme Yöntemi",
                options=["Aritmetik (+km)", "Geometrik (×çarpan)"],
            )
            expansion_mode = "arithmetic" if expansion_label.startswith("Aritmetik") else "geometric"

        with rcol4:
            if expansion_mode == "arithmetic":
                arithmetic_step = st.slider(
                    "Aritmetik Artış Adımı (km)",
                    min_value=2.0,
                    max_value=15.0,
                    value=5.0,
                    step=1.0,
                )
                geometric_factor = 1.5
            else:
                geometric_factor = st.slider(
                    "Geometrik Artış Çarpanı",
                    min_value=1.2,
                    max_value=2.5,
                    value=1.5,
                    step=0.1,
                )
                arithmetic_step = 5.0

        bcol1, bcol2, _ = st.columns([1.3, 0.8, 2.9])
        with bcol1:
            run_search = st.button("🔍 Uygun Bağışçıları Bul", type="primary", use_container_width=True)
        with bcol2:
            clear_search = st.button("Temizle", use_container_width=True)

    if clear_search:
        st.session_state.pop("matching_result", None)

    if run_search:
        st.session_state["matching_result"] = find_matching_donors(
            patient_blood_group=patient_bg,
            units_needed=int(units_needed),
            urgency_mode=urgency_mode,
            include_compatible=include_compatible,
            exclude_high_fatigue=exclude_high_fatigue,
            initial_radius_km=float(initial_radius),
            max_radius_km=float(max_radius),
            expansion_mode=expansion_mode,
            arithmetic_step_km=float(arithmetic_step),
            geometric_factor=float(geometric_factor),
            donor_df=donor_df,
            donor_model=donor_model,
        )

    result = st.session_state.get("matching_result")
    if result is None:
        st.info("Acil çağrı listesi oluşturmak için yukarıdaki kriterleri belirleyip **Uygun Bağışçıları Bul** butonuna tıklayın.")
        return

    s = result["summary"]
    donors_table = result["recommended_donors"]
    allowed_groups = get_compatible_donor_groups(
        s["patient_blood_group"], include_compatible=s["include_compatible"]
    )

    st.caption(
        f"**Aktif Sorgu:** {s['patient_blood_group']} | {s['units_needed']} ünite | "
        f"Mod: {s['urgency_mode']} | Taranan Gruplar: {', '.join(allowed_groups)}"
    )

    # Operasyonel KPI Kartları
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Önerilen Çağrı Sayısı",
        f"{s['selected_donor_count']} kişi",
        delta=f"Toplu çağrı havuzu: {s['pool_eligible_compatible_count']}",
        delta_color="off",
    )
    k2.metric(
        "Engellenen Gereksiz Bildirim",
        f"%{s['saved_pct_vs_pool']:.2f}",
        delta=f"{s['saved_notifications_vs_pool']} spam önlendi",
    )
    k3.metric(
        "Ulaşılan Son Yarıçap",
        f"{s['final_radius_km']} km",
        delta=f"{s['expansion_steps']} adımda tamamlandı" if s["radius_expanded"] else "İlk halkada yeterli",
        delta_color="off",
    )
    k4.metric(
        "Beklenen Dönüş / Hedef",
        f"{s['achieved_expected_responses']} / {s['target_expected_responses']}",
        delta=f"Ort. mesafe {s['avg_distance_km']} km",
        delta_color="off",
    )

    # Uyarı veya genişleme bildirimi
    if s["warning_message"]:
        st.warning(s["warning_message"])
    elif s["radius_expanded"]:
        st.success(
            f"Başlangıç yarıçapı ({s['initial_radius_km']} km) yetersiz kaldığı için "
            f"**{s['expansion_steps']} adımda {s['final_radius_km']} km** yarıçapına genişletildi ve hedef sağlandı."
        )

    # KVKK Maskeli Bağışçı Tablosu
    st.markdown(f"**Önerilen Bağışçı Listesi ({s['selected_donor_count']} Kişi — KVKK Maskeli)**")
    if donors_table.empty:
        st.info("Mevcut filtrelerle önerilecek bağışçı bulunamadı.")
        return

    display_df = donors_table.rename(
        columns={
            "Donor_ID": "Bağışçı ID",
            "Full_Name": "Ad Soyad",
            "Gender": "Cinsiyet",
            "Blood_Group": "Kan Grubu",
            "Match_Type": "Eşleşme Türü",
            "Last_Donation_Days": "Son Bağış (Gün)",
            "Distance_km": "Mesafe (km)",
            "Response_Prob_%": "Yanıt Olasılığı (%)",
            "Match_Score": "Öncelik Skoru",
            "Fatigue_Level": "Yorgunluk Durumu",
            "Contact_Number": "Telefon",
            "Email": "E-posta",
        }
    )
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    # Aksiyon butonları: CSV indir + Simüle edilmiş çağrı gönderimi
    act1, act2, _ = st.columns([1.2, 1.3, 2.5])
    csv_bytes = display_df.to_csv(index=False).encode("utf-8-sig")
    with act1:
        st.download_button(
            label="Maskeli Listeyi CSV İndir",
            data=csv_bytes,
            file_name=f"acil_cagri_{s['patient_blood_group']}_{s['units_needed']}unite.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with act2:
        if st.button("Akıllı Çağrı Gönder (Simülasyon)", type="primary", use_container_width=True):
            st.toast(
                f"{s['selected_donor_count']} bağışçıya hedefli çağrı iletildi "
                f"({s['saved_notifications_vs_pool']} gereksiz bildirim engellendi)."
            )
            st.success(
                f"Simülasyon tamamlandı: **{s['patient_blood_group']}** ({s['units_needed']} ünite, {s['urgency_mode']}) için "
                f"yalnızca **{s['selected_donor_count']}** yüksek olasılıklı bağışçıya bildirim gönderildi."
            )


# =============================================================================
# SEKME 2: 7-14 GÜNLÜK KAN TALEBİ TAHMİNİ
# =============================================================================

def render_demand_tab(demand_df, demand_model):
    """Geçmiş talep grafiği ile gelecek günlerin öngörülen kan grubu bazlı ihtiyaç planlaması."""
    st.subheader("Proaktif Günlük Kan Talebi Planlama")
    st.caption(
        "Geçmiş hastane tüketim verileri baz alınarak önümüzdeki günlerin toplam ve kan grubu bazlı "
        "kan ihtiyacı önceden planlanır."
    )

    c1, c2 = st.columns(2)
    with c1:
        horizon_days = st.slider("Tahmin Ufku (Gün)", min_value=7, max_value=14, value=7, step=1)
    with c2:
        history_window = st.slider("Grafikte Gösterilecek Geçmiş Pencere (Gün)", min_value=14, max_value=60, value=30, step=7)

    forecast_df = forecast_future_demand(demand_df, demand_model, horizon_days=horizon_days)

    total_period_demand = float(forecast_df["Tahmini_Talep"].sum())
    avg_daily_demand = float(forecast_df["Tahmini_Talep"].mean())
    peak_row = forecast_df.loc[forecast_df["Tahmini_Talep"].idxmax()]
    total_zero_neg = float(forecast_df["0-"].sum())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"{horizon_days} Günlük Toplam İhtiyaç", f"{total_period_demand:.1f} ünite")
    m2.metric("Günlük Ortalama Talep", f"{avg_daily_demand:.1f} ünite")
    m3.metric(
        "En Yoğun Tahmin Günü",
        f"{peak_row['Tahmini_Talep']:.1f} ünite",
        delta=f"{peak_row['Tarih']} ({peak_row['Gün']})",
        delta_color="off",
    )
    m4.metric(f"Kritik 0- Toplam İhtiyacı ({horizon_days} gün)", f"{total_zero_neg:.1f} ünite")

    # Yalnızca gerçekleşen geçmiş talep zaman serisi grafiği
    recent_actual = demand_df.sort_values("Date").tail(history_window)[["Date", "Total_Demand"]].copy()
    recent_actual["Gün"] = recent_actual["Date"].dt.dayofweek.map(TURKISH_DAYS)
    recent_actual = recent_actual.rename(columns={"Total_Demand": "Ünite"})

    st.markdown(f"**Son {history_window} Gün Gerçekleşen Günlük Kan Talebi**")
    ts_chart = (
        alt.Chart(recent_actual)
        .mark_line(point=True, strokeWidth=2.5, color="#3B82F6")
        .encode(
            x=alt.X("Date:T", title="Tarih"),
            y=alt.Y("Ünite:Q", title="Günlük Kan Talebi (Ünite)", scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("Date:T", title="Tarih", format="%Y-%m-%d"),
                alt.Tooltip("Gün:N", title="Gün"),
                alt.Tooltip("Ünite:Q", title="Gerçekleşen Ünite", format=".0f"),
            ],
        )
        .properties(height=320)
        .interactive()
    )
    st.altair_chart(ts_chart, use_container_width=True)

    # Dönem geneli kan grubu bazlı toplam ihtiyaç dağılımı + Günlük tablo
    bg_totals = pd.DataFrame(
        {
            "Kan Grubu": BLOOD_GROUPS_ORDER,
            "Toplam Tahmini Ünite": [round(float(forecast_df[bg].sum()), 1) for bg in BLOOD_GROUPS_ORDER],
            "Pay (%)": [round(EMERGENCY_CALL_WEIGHTS[bg] * 100.0, 2) for bg in BLOOD_GROUPS_ORDER],
        }
    )

    col_left, col_right = st.columns([1.0, 1.6])
    with col_left:
        st.markdown(f"**{horizon_days} Günlük Kan Grubu İhtiyaç Dağılımı**")
        bg_chart = (
            alt.Chart(bg_totals)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("Toplam Tahmini Ünite:Q", title="Toplam Ünite"),
                y=alt.Y("Kan Grubu:N", sort="-x", title="Kan Grubu"),
                color=alt.condition(
                    alt.datum["Kan Grubu"] == "0-",
                    alt.value("#DC2626"),
                    alt.value("#2563EB"),
                ),
                tooltip=["Kan Grubu", "Toplam Tahmini Ünite", "Pay (%)"],
            )
            .properties(height=300)
        )
        st.altair_chart(bg_chart, use_container_width=True)

    with col_right:
        st.markdown(f"**Günlük ve Kan Grubu Bazlı Tahmin Tablosu ({horizon_days} Gün)**")
        table_cols = ["Tarih", "Gün", "Tahmini_Talep"] + BLOOD_GROUPS_ORDER
        display_forecast = forecast_df[table_cols].rename(columns={"Tahmini_Talep": "Toplam"})
        st.dataframe(display_forecast, use_container_width=True, hide_index=True)


# =============================================================================
# SEKME 3: BAĞIŞÇI HAVUZU ANALİTİĞİ (ANONİM ÖZET)
# =============================================================================

def render_pool_analytics_tab(donor_df):
    """10.000 bağışçılık havuzun kişisel veri içermeyen anonim dağılım ve yorgunluk özetini sunar."""
    st.subheader("10.000 Bağışçılık Havuz Profili (Anonim Özet)")
    st.caption("Kişisel veriler hariç tutularak kayıtlı bağışçı havuzunun kan grubu, yasal uygunluk ve yorgunluk dağılımı.")

    pool_analysis = donor_df[
        ["Blood_Group", "Is_Eligible", "Distance_km", "Notifications_Last_30d", "Ignored_Streak"]
    ].copy()
    pool_analysis["Yasal Durum"] = pool_analysis["Is_Eligible"].map({1: "Yasal Uygun", 0: "Bekleme Süresinde"})
    pool_analysis["Yorgunluk Seviyesi"] = [
        classify_fatigue_level(n, s)
        for n, s in zip(pool_analysis["Notifications_Last_30d"], pool_analysis["Ignored_Streak"])
    ]

    p1, p2, p3, p4 = st.columns(4)
    eligible_pct = pool_analysis["Is_Eligible"].mean() * 100.0
    high_fatigue_pct = (pool_analysis["Yorgunluk Seviyesi"] == "Yüksek Yorgunluk").mean() * 100.0
    p1.metric("Toplam Kayıtlı Bağışçı", f"{len(pool_analysis):,}")
    p2.metric("Yasal Uygunluk Oranı", f"%{eligible_pct:.1f}")
    p3.metric("Yüksek Yorgunluk Oranı", f"%{high_fatigue_pct:.1f}")
    p4.metric("Ortalama Hastane Mesafesi", f"{pool_analysis['Distance_km'].mean():.1f} km")

    g1, g2 = st.columns(2)
    with g1:
        bg_elig_df = (
            pool_analysis.groupby(["Blood_Group", "Yasal Durum"])
            .size()
            .reset_index(name="Bağışçı Sayısı")
        )
        bg_stack_chart = (
            alt.Chart(bg_elig_df)
            .mark_bar()
            .encode(
                x=alt.X("Blood_Group:N", sort=BLOOD_GROUPS_ORDER, title="Kan Grubu"),
                y=alt.Y("Bağışçı Sayısı:Q", title="Bağışçı Sayısı"),
                color=alt.Color(
                    "Yasal Durum:N",
                    scale=alt.Scale(domain=["Yasal Uygun", "Bekleme Süresinde"], range=["#10B981", "#94A3B8"]),
                ),
                tooltip=["Blood_Group", "Yasal Durum", "Bağışçı Sayısı"],
            )
            .properties(height=320, title="Kan Grubu ve Yasal Uygunluk Dağılımı")
        )
        st.altair_chart(bg_stack_chart, use_container_width=True)

    with g2:
        fatigue_df = (
            pool_analysis.groupby("Yorgunluk Seviyesi")
            .size()
            .reset_index(name="Bağışçı Sayısı")
        )
        fatigue_chart = (
            alt.Chart(fatigue_df)
            .mark_bar()
            .encode(
                x=alt.X(
                    "Yorgunluk Seviyesi:N",
                    sort=["Düşük (Dinlenmiş)", "Orta Yorgunluk", "Yüksek Yorgunluk"],
                    title="Çağrı Yorgunluğu Seviyesi",
                ),
                y=alt.Y("Bağışçı Sayısı:Q", title="Bağışçı Sayısı"),
                color=alt.Color(
                    "Yorgunluk Seviyesi:N",
                    scale=alt.Scale(
                        domain=["Düşük (Dinlenmiş)", "Orta Yorgunluk", "Yüksek Yorgunluk"],
                        range=["#22C55E", "#F59E0B", "#EF4444"],
                    ),
                    legend=None,
                ),
                tooltip=["Yorgunluk Seviyesi", "Bağışçı Sayısı"],
            )
            .properties(height=320, title="Havuzdaki Bildirim Yorgunluğu Dağılımı")
        )
        st.altair_chart(fatigue_chart, use_container_width=True)


# =============================================================================
# ANA UYGULAMA GİRİŞ NOKTASI
# =============================================================================

def main():
    st.set_page_config(
        page_title="Acil Kan Bağışı ve Eşleştirme Portalı",
        page_icon="🩸",
        layout="wide",
    )

    st.title("🩸 Acil Kan Bağışı ve Kritik İhtiyaç Eşleştirme Portalı")
    st.caption(
        "Tek Merkezli Hastane Karar Destek Sistemi — Akıllı Bağışçı Eşleştirme, "
        "Proaktif Talep Planlama ve KVKK Uyumlu Havuz Yönetimi"
    )

    try:
        donor_df, demand_df = get_cached_datasets()
        donor_model, demand_model = get_cached_models()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    tab1, tab2, tab3 = st.tabs(
        [
            "🎯 Acil Kan Eşleştirme & Çağrı Motoru",
            "📈 7-14 Günlük Kan Talebi Planlama",
            "📊 Bağışçı Havuzu Analitiği",
        ]
    )

    with tab1:
        render_matching_tab(donor_df, donor_model)

    with tab2:
        render_demand_tab(demand_df, demand_model)

    with tab3:
        render_pool_analytics_tab(donor_df)


if __name__ == "__main__":
    main()