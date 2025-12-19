import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# XGBoost opsional (aman bila belum terpasang)
try:
    from xgboost import XGBClassifier
    XGBOOST_OK = True
except Exception:
    XGBOOST_OK = False


st.set_page_config(page_title="Beasiswa ML Lab", layout="wide")

st.title("Media Pembelajaran: Sistem Seleksi Beasiswa dengan Supervised Machine Learning")
st.write("Aplikasi ini membantu praktik *end-to-end* dari data → EDA → preprocessing → training → evaluasi → perbandingan model.")

# =========================
# 1) Helper: validasi schema
# =========================
REQUIRED_COLUMNS = [
    "IPK",
    "Pendapatan_Orang_Tua",
    "Asal_Sekolah",
    "Lokasi_Domisili",
    "Keikutsertaan_Organisasi",
    "Pengalaman_Sosial",
    "Gender",
    "Status_Disabilitas",
    "Prestasi_Akademik",
    "Prestasi_Non_Akademik",
    "Diterima_Beasiswa",
]

NUM_COLS = [
    "IPK",
    "Pendapatan_Orang_Tua",
    "Keikutsertaan_Organisasi",
    "Pengalaman_Sosial",
    "Prestasi_Akademik",
    "Prestasi_Non_Akademik",
]
CAT_COLS = ["Asal_Sekolah", "Lokasi_Domisili", "Gender", "Status_Disabilitas"]
TARGET = "Diterima_Beasiswa"


def validate_dataframe(df: pd.DataFrame) -> tuple[bool, str]:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return False, f"Kolom wajib tidak ditemukan: {missing}"

    # cek null
    if df[REQUIRED_COLUMNS].isna().any().any():
        return False, "Ada nilai kosong (NaN). Silakan bersihkan dulu atau gunakan opsi generate."

    # cek label
    unique_y = sorted(df[TARGET].unique().tolist())
    if not set(unique_y).issubset({0, 1}):
        return False, f"Label {TARGET} harus 0/1. Ditemukan: {unique_y}"

    return True, "OK"


# =========================
# 2) Helper: generate data
# =========================
def generate_synthetic_data(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    ipk = np.clip(rng.normal(3.1, 0.45, n), 0.0, 4.0)
    pendapatan = np.clip(rng.normal(12, 5, n), 1, 40).round().astype(int)  # juta/bulan

    asal = rng.choice(
        ["Negeri_Kota", "Negeri_Desa", "Swasta_Kota", "Swasta_Desa"],
        size=n,
        p=[0.35, 0.25, 0.25, 0.15],
    )
    dom = rng.choice(["Kota", "Kabupaten"], size=n, p=[0.55, 0.45])
    org = np.clip(rng.poisson(2, n), 0, 8)
    sosial = np.clip(rng.normal(120, 70, n), 0, 400).round().astype(int)
    gender = rng.choice(["L", "P"], size=n, p=[0.48, 0.52])
    dis = rng.choice(["Ya", "Tidak"], size=n, p=[0.06, 0.94])
    prest_ak = np.clip(rng.poisson(2, n), 0, 10)
    prest_non = np.clip(rng.poisson(2, n), 0, 10)

    # Skor sintetis untuk label (bisa dipakai mengajar konsep decision boundary)
    # Skor naik jika IPK tinggi, prestasi tinggi, sosial aktif, pendapatan rendah
    score = (
        1.8 * (ipk - 2.8)
        + 0.25 * prest_ak
        + 0.18 * prest_non
        + 0.003 * sosial
        - 0.08 * (pendapatan - 10)
        + 0.10 * org
    )

    # efek kecil untuk disabilitas supaya ada bahan diskusi fairness (bisa Anda jelaskan sebagai hal yang harus diuji)
    score += np.where(dis == "Ya", 0.05, 0.0)

    prob = 1 / (1 + np.exp(-score))
    y = (rng.random(n) < prob).astype(int)

    df = pd.DataFrame(
        {
            "IPK": np.round(ipk, 2),
            "Pendapatan_Orang_Tua": pendapatan,
            "Asal_Sekolah": asal,
            "Lokasi_Domisili": dom,
            "Keikutsertaan_Organisasi": org,
            "Pengalaman_Sosial": sosial,
            "Gender": gender,
            "Status_Disabilitas": dis,
            "Prestasi_Akademik": prest_ak,
            "Prestasi_Non_Akademik": prest_non,
            "Diterima_Beasiswa": y,
        }
    )
    return df


# =========================
# 3) Sidebar controls
# =========================
st.sidebar.header("Pengaturan")

data_mode = st.sidebar.radio("Sumber data", ["Upload CSV", "Generate data"], index=0)

seed = st.sidebar.number_input("Random seed", min_value=0, max_value=999999, value=42, step=1)

test_size = st.sidebar.slider("Proporsi data uji", min_value=0.1, max_value=0.5, value=0.2, step=0.05)

default_models = ["Logistic Regression", "Random Forest"]
model_choices = ["Logistic Regression", "Random Forest"] + (["XGBoost"] if XGBOOST_OK else ["XGBoost (belum tersedia)"])

selected_models = st.sidebar.multiselect(
    "Pilih model (boleh 1–3)",
    options=model_choices,
    default=default_models,
)

if not XGBOOST_OK and "XGBoost (belum tersedia)" in selected_models:
    st.sidebar.warning("XGBoost belum terpasang. Hapus pilihan itu atau pasang paket xgboost.")


df = None

if data_mode == "Upload CSV":
    uploaded = st.sidebar.file_uploader("Upload beasiswa.csv", type=["csv"])
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Gagal membaca CSV: {e}")
else:
    n = st.sidebar.number_input("Jumlah data sintetis", min_value=50, max_value=5000, value=500, step=50)
    df = generate_synthetic_data(int(n), int(seed))

# =========================
# 4) Data view + validation
# =========================
if df is None:
    st.info("Silakan upload CSV atau gunakan opsi generate data.")
    st.stop()

ok, msg = validate_dataframe(df)
if not ok:
    st.error(msg)
    st.stop()

tab1, tab2, tab3 = st.tabs(["Data", "EDA", "Training & Evaluasi"])

with tab1:
    c1, c2, c3 = st.columns([1.2, 1, 1])
    with c1:
        st.subheader("Preview data")
        st.dataframe(df.head(20), use_container_width=True)

    with c2:
        st.subheader("Ringkasan")
        st.write(f"Jumlah baris: {df.shape[0]}")
        st.write(f"Jumlah kolom: {df.shape[1]}")
        st.write("Distribusi label:")
        st.dataframe(df[TARGET].value_counts().rename_axis("Label").to_frame("Jumlah"), use_container_width=True)

    with c3:
        st.subheader("Pemeriksaan cepat")
        st.write("Tipe data:")
        st.dataframe(df.dtypes.astype(str).rename("dtype").to_frame(), use_container_width=True)

        st.write("Nilai kosong:")
        st.dataframe(df.isna().sum().rename("null_count").to_frame(), use_container_width=True)

with tab2:
    st.subheader("EDA sederhana")

    # Distribusi label
    fig1 = plt.figure()
    df[TARGET].value_counts().plot(kind="bar")
    plt.title("Distribusi Diterima_Beasiswa")
    plt.xlabel("Label")
    plt.ylabel("Jumlah")
    st.pyplot(fig1)

    # Boxplot IPK vs label
    fig2, ax2 = plt.subplots()
    df.boxplot(column="IPK", by=TARGET, ax=ax2)

    ax2.set_title("Distribusi IPK berdasarkan Status Diterima Beasiswa")
    ax2.set_xlabel(TARGET)
    ax2.set_ylabel("IPK")
    plt.suptitle("")   # hilangkan judul otomatis "by ..."

    st.pyplot(fig2)
    plt.close(fig2)

with tab3:
    st.subheader("Training dan Evaluasi")

    # Guard: minimal 1 model
    cleaned_models = [m for m in selected_models if "belum tersedia" not in m]
    if len(cleaned_models) == 0:
        st.warning("Pilih minimal 1 model.")
        st.stop()

    # Split
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=float(test_size),
        random_state=int(seed),
        stratify=y
    )

    # Preprocess
    numeric_transformer = Pipeline(steps=[("scaler", StandardScaler())])
    categorical_transformer = Pipeline(steps=[("encoder", OneHotEncoder(handle_unknown="ignore"))])

    preprocess = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUM_COLS),
            ("cat", categorical_transformer, CAT_COLS),
        ]
    )

    # Model factory
    def build_model(name: str):
        if name == "Logistic Regression":
            return Pipeline(steps=[
                ("preprocess", preprocess),
                ("model", LogisticRegression(max_iter=2000, random_state=int(seed)))
            ])
        if name == "Random Forest":
            return Pipeline(steps=[
                ("preprocess", preprocess),
                ("model", RandomForestClassifier(
                    n_estimators=300,
                    random_state=int(seed)
                ))
            ])
        if name == "XGBoost":
            return Pipeline(steps=[
                ("preprocess", preprocess),
                ("model", XGBClassifier(
                    n_estimators=300,
                    learning_rate=0.1,
                    max_depth=5,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    eval_metric="logloss",
                    random_state=int(seed)
                ))
            ])
        raise ValueError("Model tidak dikenali")

    def evaluate(y_true, y_pred):
        return {
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, zero_division=0),
            "Recall": recall_score(y_true, y_pred, zero_division=0),
            "F1-score": f1_score(y_true, y_pred, zero_division=0),
        }

    run = st.button("Jalankan training dan evaluasi", type="primary")

    if run:
        rows = []
        preds = {}
        cms = {}

        for name in cleaned_models:
            model = build_model(name)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            metrics = evaluate(y_test, y_pred)
            rows.append({"Model": name, **metrics})
            preds[name] = y_pred
            cms[name] = confusion_matrix(y_test, y_pred)

        results_df = pd.DataFrame(rows).sort_values("F1-score", ascending=False).reset_index(drop=True)

        st.subheader("Tabel perbandingan metrik")
        st.dataframe(results_df, use_container_width=True)

        # grafik perbandingan F1
        st.subheader("Grafik perbandingan F1-score")
        fig3 = plt.figure()
        plt.bar(results_df["Model"], results_df["F1-score"])
        plt.title("Perbandingan F1-score antar model")
        plt.xlabel("Model")
        plt.ylabel("F1-score")
        st.pyplot(fig3)

        best_model = results_df.loc[0, "Model"]
        st.success(f"Model terbaik berdasarkan F1-score: {best_model}")

        st.subheader("Confusion Matrix per model")
        cols = st.columns(len(cleaned_models))
        for i, name in enumerate(cleaned_models):
            with cols[i]:
                cm = cms[name]
                fig_cm = plt.figure()
                plt.imshow(cm)
                plt.title(name)
                plt.xlabel("Prediksi")
                plt.ylabel("Aktual")
                plt.xticks([0, 1], ["0", "1"])
                plt.yticks([0, 1], ["0", "1"])
                for (r, c), v in np.ndenumerate(cm):
                    plt.text(c, r, str(v), ha="center", va="center")
                st.pyplot(fig_cm)

        # Unduh hasil
        csv_bytes = results_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Unduh tabel metrik (CSV)",
            data=csv_bytes,
            file_name="hasil_evaluasi_model.csv",
            mime="text/csv"
        )

        st.subheader("Catatan pencegahan human error")
        st.write(
            "1. Validasi kolom wajib dan label 0/1 dilakukan sebelum training.\n"
            "2. Preprocessing dijalankan lewat pipeline agar konsisten di semua model.\n"
            "3. Stratify dipakai saat split agar proporsi kelas stabil.\n"
            "4. Random seed dipusatkan untuk replikasi hasil.\n"
            "5. OneHotEncoder menangani kategori baru dengan aman (handle_unknown='ignore')."
        )