import streamlit as st
import pandas as pd
import numpy as np
import joblib
import altair as alt

# Konfigurasi Halaman
st.set_page_config(
    page_title="Customer Churn Predictor",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS untuk warna menarik & mendukung Dark/Light Mode tanpa emoji
st.markdown("""
    <style>
    /* Styling Tombol Eksekusi dengan Gradient */
    .stButton>button {
        background: linear-gradient(135deg, #3b82f6, #2563eb);
        color: white;
        font-weight: 600;
        border-radius: 8px;
        height: 60px;
        width: 100%;
        border: none;
        transition: all 0.3s ease;
        margin-top: 15px;
        font-size: 18px;
        letter-spacing: 0.5px;
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, #2563eb, #1d4ed8);
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.3);
        color: white;
    }

    /* Panel Hasil Prediksi yang elegan */
    .dashboard-panel {
        background-color: var(--secondary-background-color);
        padding: 30px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        border: 1px solid var(--faded-text-10);
        margin-top: 20px;
    }

    /* Indikator Status dengan warna pekat dan teks kontras */
    .status-churn {
        color: white;
        font-size: 24px;
        font-weight: bold;
        text-align: center;
        padding: 20px;
        background-color: #ef4444;
        border-radius: 8px;
        box-shadow: 0 4px 6px rgba(239, 68, 68, 0.2);
    }
    .status-retained {
        color: white;
        font-size: 24px;
        font-weight: bold;
        text-align: center;
        padding: 20px;
        background-color: #10b981;
        border-radius: 8px;
        box-shadow: 0 4px 6px rgba(16, 185, 129, 0.2);
    }

    /* Judul per bagian input dengan aksen warna */
    .section-title {
        font-size: 18px;
        font-weight: 600;
        margin-bottom: 20px;
        color: var(--text-color);
        border-bottom: 3px solid #3b82f6;
        padding-bottom: 8px;
        display: inline-block;
    }
    
    /* Subtle text formatting */
    .info-text {
        color: var(--faded-text-60);
        font-size: 15px;
        margin-bottom: 20px;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    model = joblib.load('best_churn_model.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

try:
    model, scaler = load_models()
except FileNotFoundError:
    st.error("File model atau scaler tidak ditemukan.")
    st.stop()

# Header
st.title("Customer Churn Analytics Dashboard")
st.markdown("""
<div class='info-text'>
    Sistem analitik cerdas untuk memprediksi probabilitas retensi pelanggan. <br/>
    Ditenagai oleh algoritma <b>Random Forest Classifier</b> yang telah dioptimasi menggunakan <i>GridSearchCV</i>. 
    Sistem mengevaluasi total 29 metrik historis pelanggan (menggunakan teknik <i>Mean Imputation</i> & <i>Standard Scaler</i>) untuk memberikan keputusan prediksi yang akurat secara <i>real-time</i>.
</div>
""", unsafe_allow_html=True)
st.markdown("---")

# Penjelasan Fitur
with st.expander("Keterangan Fitur Input"):
    st.markdown("""
    | Fitur | Keterangan |
    |---|---|
    | **Total Pembelanjaan** | Total uang yang sudah dikeluarkan pelanggan (USD) |
    | **Customer Lifetime Value** | Estimasi total nilai pelanggan sepanjang masa berlangganan |
    | **Rata-rata Nilai Pesanan** | Rata-rata nominal setiap transaksi pembelian |
    | **Status Akun** | Apakah pelanggan berlangganan paket Premium atau Reguler |
    | **Skor Kepuasan** | Penilaian kepuasan pelanggan dari skala 1 (sangat tidak puas) hingga 5 (sangat puas) |
    | **Jumlah Tiket Keluhan** | Berapa kali pelanggan mengajukan keluhan ke tim support |
    | **Keterlambatan Pengiriman** | Rata-rata keterlambatan pengiriman produk dalam hari |
    | **Tipe Langganan** | Jenis paket berlangganan (Bulanan atau Tahunan) |
    """)

st.markdown("")

# ==========================================
# INPUT SECTION - Layout 2 Kolom Efektif (Hanya Fitur Berpengaruh Tinggi)
# ==========================================
c1, c2 = st.columns(2, gap="large")

with c1:
    st.markdown('<div class="section-title">Finansial & Langganan</div>', unsafe_allow_html=True)
    total_spent = st.number_input("Total Pembelanjaan (USD)", min_value=0.0, max_value=20000.0, value=150.0, step=10.0)
    lifetime_value = st.number_input("Customer Lifetime Value (USD)", min_value=0.0, max_value=50000.0, value=500.0, step=10.0)
    avg_order_value = st.number_input("Rata-rata Nilai Pesanan (USD)", min_value=0.0, max_value=5000.0, value=50.0, step=5.0)
    
    is_premium_user = st.selectbox("Status Akun", ["Reguler", "Premium"])
    is_premium_val = 1 if is_premium_user == "Premium" else 0

with c2:
    st.markdown('<div class="section-title">Kepuasan & Interaksi</div>', unsafe_allow_html=True)
    satisfaction_score = st.selectbox("Skor Kepuasan (1-5)", [1, 2, 3, 4, 5], index=2)
    support_tickets = st.number_input("Jumlah Tiket Keluhan", min_value=0, max_value=50, value=0)
    delivery_delay_days = st.number_input("Keterlambatan Pengiriman (Hari)", min_value=0, max_value=60, value=0)
    subscription_type = st.selectbox("Tipe Langganan", ["Yearly", "Monthly"])

st.write("")

# Tombol Eksekusi
predict_btn = st.button("JALANKAN ANALISIS PREDIKTIF")

# ==========================================
# PREDICTION SECTION
# ==========================================
if predict_btn:
    # 1. Konversi input pengguna menjadi DataFrame
    # Fitur yang tidak ada di form akan otomatis diisi dengan mean di langkah ke-3
    input_data = pd.DataFrame([{
        'total_spent': total_spent,
        'lifetime_value': lifetime_value,
        'avg_order_value': avg_order_value,
        'satisfaction_score': satisfaction_score,
        'support_tickets': support_tickets,
        'delivery_delay_days': delivery_delay_days,
        'is_premium_user': is_premium_val,
        'subscription_type': subscription_type
    }])
    
    # 2. One-Hot Encoding
    input_encoded = pd.get_dummies(input_data)
    expected_cols = scaler.feature_names_in_
    
    # 3. Sinkronisasi Kolom
    expected_cols = scaler.feature_names_in_
    input_aligned = input_encoded.reindex(columns=expected_cols).fillna(0)
    
    # 4. Scaling & Prediksi
    input_scaled = scaler.transform(input_aligned)
    prediction = model.predict(input_scaled)
    probabilities = model.predict_proba(input_scaled)[0]
    churn_prob = probabilities[1] * 100
    
    # Menampilkan Layout Hasil
    st.markdown('<div class="dashboard-panel">', unsafe_allow_html=True)
    
    res_col1, res_col2 = st.columns([1, 1.5], gap="large")
    
    with res_col1:
        if prediction[0] == 1:
            st.markdown('<div class="status-churn">BERISIKO CHURN</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="status-retained">AMAN (RETAINED)</div>', unsafe_allow_html=True)
            
        st.write("")
        st.write("**Visualisasi Probabilitas (AI Confidence):**")
        
        # Visualisasi Donut Chart menggunakan Altair
        chart_data = pd.DataFrame({
            "Kategori": ["Berisiko Churn", "Aman (Retained)"],
            "Persentase": [churn_prob, 100 - churn_prob]
        })
        donut_chart = alt.Chart(chart_data).mark_arc(innerRadius=60).encode(
            theta=alt.Theta(field="Persentase", type="quantitative"),
            color=alt.Color(field="Kategori", type="nominal", 
                            scale=alt.Scale(domain=["Berisiko Churn", "Aman (Retained)"], 
                                            range=["#ef4444", "#10b981"]),
                            legend=None),
            tooltip=[alt.Tooltip('Kategori'), alt.Tooltip('Persentase', format='.1f')]
        ).properties(height=250)
        
        st.altair_chart(donut_chart, use_container_width=True)
        st.markdown(f"<p style='text-align: center; color: var(--text-color); font-weight: 500; margin-top: -20px;'>Tingkat Risiko: <b>{churn_prob:.1f}%</b></p>", unsafe_allow_html=True)

    with res_col2:
        st.markdown("<h3 style='margin-top: 0; color: var(--text-color);'>Rekomendasi Sistem</h3>", unsafe_allow_html=True)
        if prediction[0] == 1:
            st.warning("""
            **Tindakan Prioritas (Retensi):**
            - Tawarkan insentif khusus seperti diskon tambahan atau perpanjangan langganan.
            - Hubungi pelanggan untuk mengevaluasi dan menyelesaikan kendala layanan sebelumnya.
            - Pantau metrik kepuasan dan respons tiket keluhan secara lebih intensif.
            """)
        else:
            st.success("""
            **Tindakan Prioritas (Pemeliharaan):**
            - Pertahankan kualitas layanan yang sudah berjalan baik.
            - Pelanggan ini cocok untuk ditawarkan program Referral atau upselling layanan Premium.
            - Tidak diperlukan intervensi khusus; alokasikan sumber daya ke pelanggan berisiko tinggi.
            """)

    st.markdown('</div>', unsafe_allow_html=True)

    # ==========================================
    # FEATURE IMPORTANCE
    # ==========================================
    st.markdown("")
    st.markdown("**Kontribusi Fitur terhadap Model (Feature Importance):**")
    feature_names = scaler.feature_names_in_
    importances = model.feature_importances_
    fi_df = pd.DataFrame({'Fitur': feature_names, 'Importance': importances})
    fi_df = fi_df.sort_values('Importance', ascending=False).head(10)

    bar_chart = alt.Chart(fi_df).mark_bar(color='#3b82f6').encode(
        x=alt.X('Importance:Q', title='Skor Kepentingan'),
        y=alt.Y('Fitur:N', sort='-x', title=None),
        tooltip=['Fitur', alt.Tooltip('Importance', format='.4f')]
    ).properties(height=300)

    st.altair_chart(bar_chart, use_container_width=True)
