# ==============================================================================
# APLIKASI WEB INTERAKTIF (STREAMLIT) - DEMO PREDIKSI JALUR KARIR VINIX7
# Sumber : Memuat pipeline terlatih dari 'model_pipeline_vinix7.pkl'
# Cara Jalankan di Terminal:
#   1. pip install streamlit
#   2. streamlit run app_demo.py
# ==============================================================================

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

MODEL_PATH = Path("model_pipeline_vinix7.pkl")

NUMERIC_SPECS = [
    ("Skor M1 (Background)", 0.0, 10.0, 5.0),
    ("Skor M2 (Skills)", 0.0, 15.0, 9.0),
    ("Skor M3 (Industry)", 0.0, 10.0, 7.0),
    ("Skor M4 (Interest)", 0.0, 15.0, 11.0),
    ("Skor M5 (Compass)", 0.0, 10.0, 8.0),
    ("Skor M6 (Company)", 0.0, 10.0, 10.0),
    ("Skor M7 (Branding)", 0.0, 10.0, 5.0),
    ("Skor M8 (Ambisi)", 0.0, 10.0, 6.0),
    ("Skor M9 (Resiliensi)", 0.0, 10.0, 7.0),
]

CATEGORICAL_SPECS = {
    "Work Style": ["small", "flex", "solo", "big"],
    "Cognitive Style": ["analytical", "social", "strategic", "creative"],
    "Motivasi": ["money", "growth", "impact", "prestige", "freedom"],
    "Kultur Kerja": ["collab", "formal", "agile", "result"],
}

CAREER_DESCRIPTIONS = {
    "expand": "Mengembangkan kompetensi dan memperluas lingkup peran pada bidang saat ini.",
    "stay": "Mempertahankan dan memperdalam spesialisasi pada jalur karir saat ini.",
    "switch": "Berorientasi untuk berpindah jalur atau mengeksplorasi bidang karir baru.",
    "unsure": "Masih memerlukan eksplorasi dan pendampingan arah karir lebih lanjut.",
}

PRESETS = {
    "Default (Median Dataset)": {
        "Skor M1 (Background)": 5.0,
        "Skor M2 (Skills)": 9.0,
        "Skor M3 (Industry)": 7.0,
        "Skor M4 (Interest)": 11.0,
        "Skor M5 (Compass)": 8.0,
        "Skor M6 (Company)": 10.0,
        "Skor M7 (Branding)": 5.0,
        "Skor M8 (Ambisi)": 6.0,
        "Skor M9 (Resiliensi)": 7.0,
        "Work Style": "small",
        "Cognitive Style": "analytical",
        "Motivasi": "money",
        "Kultur Kerja": "collab",
    },
    "Profil Skor Tinggi (Kompetitif)": {
        "Skor M1 (Background)": 7.0,
        "Skor M2 (Skills)": 11.0,
        "Skor M3 (Industry)": 8.0,
        "Skor M4 (Interest)": 12.0,
        "Skor M5 (Compass)": 9.0,
        "Skor M6 (Company)": 10.0,
        "Skor M7 (Branding)": 7.0,
        "Skor M8 (Ambisi)": 8.0,
        "Skor M9 (Resiliensi)": 8.0,
        "Work Style": "small",
        "Cognitive Style": "analytical",
        "Motivasi": "growth",
        "Kultur Kerja": "collab",
    },
    "Profil Skor Rendah (Eksploratif)": {
        "Skor M1 (Background)": 4.0,
        "Skor M2 (Skills)": 6.0,
        "Skor M3 (Industry)": 5.0,
        "Skor M4 (Interest)": 8.0,
        "Skor M5 (Compass)": 7.0,
        "Skor M6 (Company)": 9.0,
        "Skor M7 (Branding)": 3.0,
        "Skor M8 (Ambisi)": 5.0,
        "Skor M9 (Resiliensi)": 5.0,
        "Work Style": "flex",
        "Cognitive Style": "creative",
        "Motivasi": "freedom",
        "Kultur Kerja": "agile",
    },
}


@st.cache_resource
def load_artifact(path: Path) -> dict:
    return joblib.load(path)


def main() -> None:
    st.set_page_config(
        page_title="Demo Prediksi Jalur Karir VINIX7",
        page_icon="🎓",
        layout="wide",
    )

    st.title("🎓 Sistem Klasifikasi Jalur Karir Mahasiswa — VINIX7")
    st.caption(
        "Demo Live Inferensi Model XGBoost Classifier (Metode CRISP-DM) — PT Vinix Seven Aurum"
    )

    if not MODEL_PATH.exists():
        st.error(
            f"File model `{MODEL_PATH.name}` tidak ditemukan di folder ini. "
            "Jalankan `visualisasi.py` terlebih dahulu agar file model `.pkl` terbentuk."
        )
        st.stop()

    artifact = load_artifact(MODEL_PATH)
    pipeline = artifact["pipeline"]
    le = artifact["label_encoder"]
    ordered_cols = artifact["numeric_features"] + artifact["categorical_features"]

    # --------------------------------------------------------------------------
    # SIDEBAR: INFORMASI MODEL & PRESET CEPAT
    # --------------------------------------------------------------------------
    with st.sidebar:
        st.header("Informasi Model")
        st.write(f"**File Model:** `{MODEL_PATH.name}`")
        st.write(f"**Strategi Terpilih:** {artifact.get('best_strategy', 'XGBoost Pipeline')}")

        cv_f1 = artifact.get("cv_metrics", {}).get("selected_cv_f1_macro")
        test_f1 = artifact.get("final_test_metrics", {}).get("final_test_f1_macro")
        test_acc = artifact.get("final_test_metrics", {}).get("final_test_accuracy")

        if cv_f1 is not None:
            st.metric("5-Fold CV F1-Macro", f"{cv_f1:.2f}%")
        if test_f1 is not None:
            st.metric("Hold-Out Test F1-Macro", f"{test_f1:.2f}%")
        if test_acc is not None:
            st.metric("Hold-Out Test Accuracy", f"{test_acc:.2f}%")

        st.divider()
        st.subheader("Simulasi Profil Cepat")
        selected_preset = st.selectbox(
            "Pilih preset nilai awal:",
            list(PRESETS.keys()),
        )
        preset_vals = PRESETS[selected_preset]

    # --------------------------------------------------------------------------
    # FORM INPUT MAHASISWA BARU
    # --------------------------------------------------------------------------
    col_input, col_result = st.columns([1.25, 1.0], gap="large")

    with col_input:
        st.subheader("1. Input Profil Mahasiswa Baru")

        with st.form("form_prediksi_vinix7"):
            st.markdown("**Skor Asesmen Kompetensi (Modul M1–M9)**")
            s_col1, s_col2, s_col3 = st.columns(3)
            slider_cols = [s_col1, s_col2, s_col3]

            user_input = {}
            for idx, (feat, min_v, max_v, _) in enumerate(NUMERIC_SPECS):
                target_col_ui = slider_cols[idx % 3]
                with target_col_ui:
                    user_input[feat] = st.slider(
                        feat,
                        min_value=float(min_v),
                        max_value=float(max_v),
                        value=float(preset_vals[feat]),
                        step=0.5,
                    )

            st.markdown("**Karakteristik Gaya Kerja**")
            c_col1, c_col2 = st.columns(2)
            cat_items = list(CATEGORICAL_SPECS.items())

            for idx, (feat, options) in enumerate(cat_items):
                target_col_ui = c_col1 if idx % 2 == 0 else c_col2
                default_idx = options.index(preset_vals[feat])
                with target_col_ui:
                    user_input[feat] = st.selectbox(feat, options, index=default_idx)

            submitted = st.form_submit_button(
                "🔍 Prediksi Jalur Karir",
                type="primary",
                use_container_width=True,
            )

    # --------------------------------------------------------------------------
    # HASIL PREDIKSI & PROBABILITAS
    # --------------------------------------------------------------------------
    with col_result:
        st.subheader("2. Hasil Prediksi Model")

        input_df = pd.DataFrame([user_input])[ordered_cols]
        pred_idx = int(pipeline.predict(input_df)[0])
        probabilities = pipeline.predict_proba(input_df)[0]
        pred_label = str(le.inverse_transform([pred_idx])[0])
        top_prob = float(probabilities[pred_idx] * 100)
        total_score = sum(float(user_input[f]) for f, *_ in NUMERIC_SPECS)

        m1, m2, m3 = st.columns(3)
        m1.metric("Prediksi Jalur Karir", pred_label.upper())
        m2.metric("Keyakinan Model", f"{top_prob:.2f}%")
        m3.metric("Total Skor M1–M9", f"{total_score:.1f} poin")

        st.info(f"**Interpretasi:** {CAREER_DESCRIPTIONS.get(pred_label.lower(), '-')}")

        # Grafik batang horizontal probabilitas
        prob_df = pd.DataFrame(
            {
                "Jalur Karir": [c.upper() for c in le.classes_],
                "Probabilitas (%)": [float(p * 100) for p in probabilities],
            }
        ).sort_values("Probabilitas (%)", ascending=True)

        fig, ax = plt.subplots(figsize=(6, 3.2))
        colors = [
            "#2563eb" if lbl == pred_label.upper() else "#94a3b8"
            for lbl in prob_df["Jalur Karir"]
        ]
        bars = ax.barh(prob_df["Jalur Karir"], prob_df["Probabilitas (%)"], color=colors)
        ax.set_xlim(0, 105)
        ax.set_xlabel("Probabilitas (%)")
        ax.set_title("Distribusi Probabilitas per Jalur Karir", fontsize=11, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for bar in bars:
            width = bar.get_width()
            ax.text(
                width + 1.5,
                bar.get_y() + bar.get_height() / 2,
                f"{width:.2f}%",
                va="center",
                fontsize=9,
            )

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        if submitted:
            st.toast(f"Prediksi selesai: {pred_label.upper()} ({top_prob:.2f}%)", icon="✅")

    # --------------------------------------------------------------------------
    # BAGIAN TAMBAHAN: VISUALISASI EVALUASI & SHAP (JIKA FILE PNG TERSEDIA)
    # --------------------------------------------------------------------------
    with st.expander("📊 Lihat Grafik Evaluasi & Interpretabilitas SHAP (Hasil Training)"):
        img_cm = Path("confusion_matrix_vinix7.png")
        img_shap = Path("shap_summary_bar_vinix7.png")

        g_col1, g_col2 = st.columns(2)
        with g_col1:
            if img_cm.exists():
                st.image(str(img_cm), caption="Confusion Matrix (Test Set Murni)", use_container_width=True)
            else:
                st.caption("File `confusion_matrix_vinix7.png` belum ditemukan.")
        with g_col2:
            if img_shap.exists():
                st.image(str(img_shap), caption="SHAP Feature Importance per Kelas", use_container_width=True)
            else:
                st.caption("File `shap_summary_bar_vinix7.png` belum ditemukan.")


if __name__ == "__main__":
    main()