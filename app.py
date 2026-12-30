import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(
    page_title="UAS ML - Kelompok B4",
    page_icon="🤖",
    layout="wide"
)

FITUR_CLUSTERING = ['Fresh', 'Milk', 'Grocery', 'Frozen', 'Detergents_Paper', 'Delicassen']

# --- FUNGSI LOAD & CACHE ---
@st.cache_data
def load_wholesale():
    return pd.read_csv('WholesaleCustomers.csv')

@st.cache_data
def load_drybean():
    xls = pd.ExcelFile('DryBean.xlsx')
    df = pd.read_excel('DryBean.xlsx', sheet_name=xls.sheet_names[0])
    return df.drop_duplicates().reset_index(drop=True)

@st.cache_resource
def train_random_forest():
    df = load_drybean()
    X = df.drop(columns=['Class'])
    y = df['Class']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=21, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=30,
        min_samples_split=10,
        min_samples_leaf=4,
        max_features=None,
        class_weight=None,
        random_state=21,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'macro_f1': f1_score(y_test, y_pred, average='macro'),
        'weighted_f1': f1_score(y_test, y_pred, average='weighted'),
        'report': classification_report(y_test, y_pred, output_dict=True),
        'cm': confusion_matrix(y_test, y_pred, labels=sorted(y.unique())),
        'labels': sorted(y.unique()),
        'features': list(X.columns),
        'defaults': X.median().to_dict(),
        'mins': X.min().to_dict(),
        'maxs': X.max().to_dict()
    }
    return model, metrics

# --- SIDEBAR NAVIGASI ---
st.sidebar.title("Navigasi")
menu = st.sidebar.radio(
    "Pilih Modul:",
    ["🏠 Beranda", "📊 Clustering (DBSCAN)", "🌱 Classification (Random Forest)"]
)
st.sidebar.markdown("---")
st.sidebar.caption("Proyek UAS Machine Learning\nKelompok B4 — Teknik Informatika")

# --- HALAMAN 1: BERANDA ---
if menu == "🏠 Beranda":
    st.title("Proyek UAS Machine Learning — Kelompok B4")
    st.markdown(
        """
        Aplikasi ini mengintegrasikan dua pemodelan Machine Learning sesuai penugasan **Kelompok B4**:
        1. **Clustering — DBSCAN** pada dataset *Wholesale Customers* (`WholesaleCustomers.csv`).
        2. **Classification — Random Forest** pada dataset *Dry Bean* (`DryBean.xlsx`).

        ### Ringkasan Alur Pemodelan
        - **DBSCAN:** Menggunakan 6 fitur pengeluaran produk (`Fresh`, `Milk`, `Grocery`, `Frozen`, `Detergents_Paper`, `Delicassen`) dengan transformasi `log1p` + `StandardScaler`. Atribut `Channel` dan `Region` hanya digunakan untuk interpretasi.
        - **Random Forest:** Menghapus 68 data duplikat, menggunakan rasio *stratified split* **80:20** (`random_state=21`), dan parameter hasil *RandomizedSearchCV*.
        """
    )

# --- HALAMAN 2: CLUSTERING (DBSCAN) ---
elif menu == "📊 Clustering (DBSCAN)":
    st.title("Clustering Pelanggan Grosir — DBSCAN")
    st.info(
        "Catatan teknis: DBSCAN memproses data secara **batch** (clustering ulang terhadap sekumpulan data) "
        "dan tidak melakukan prediksi langsung untuk satu data baru tanpa mekanisme tambahan."
    )

    col_src, col_p1, col_p2 = st.columns([2, 1, 1])
    with col_src:
        sumber = st.radio(
            "Sumber Data Batch:",
            ["Gunakan WholesaleCustomers.csv (Bawaan)", "Unggah CSV Baru"],
            horizontal=True
        )
    with col_p1:
        eps = st.slider("eps", min_value=0.5, max_value=2.0, value=1.1, step=0.1)
    with col_p2:
        min_samples = st.slider("min_samples", min_value=3, max_value=15, value=10, step=1)

    if sumber == "Unggah CSV Baru":
        uploaded = st.file_uploader("Unggah file CSV (wajib memiliki 6 kolom pengeluaran produk)", type=["csv"])
        if uploaded is None:
            st.warning("Silakan unggah file CSV terlebih dahulu.")
            st.stop()
        df_cl = pd.read_csv(uploaded)
    else:
        df_cl = load_wholesale()

    # Validasi kolom
    missing_cols = [c for c in FITUR_CLUSTERING if c not in df_cl.columns]
    if missing_cols:
        st.error(f"Kolom wajib berikut tidak ditemukan pada data: {missing_cols}")
        st.stop()

    # Preprocessing & Clustering
    X_cl = df_cl[FITUR_CLUSTERING].copy()
    X_scaled = StandardScaler().fit_transform(np.log1p(X_cl))

    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X_scaled)

    df_res = df_cl.copy()
    df_res['Cluster'] = labels

    unique_labels = set(labels)
    n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
    n_noise = int((labels == -1).sum())
    noise_pct = n_noise / len(labels) * 100

    # Metrik Ringkas
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Data", len(df_res))
    m2.metric("Jumlah Cluster", n_clusters)
    m3.metric("Data Noise (-1)", f"{n_noise} ({noise_pct:.2f}%)")

    mask = labels != -1
    if n_clusters >= 2 and mask.sum() > n_clusters:
        sil = silhouette_score(X_scaled[mask], labels[mask])
        dbi = davies_bouldin_score(X_scaled[mask], labels[mask])
        ch = calinski_harabasz_score(X_scaled[mask], labels[mask])
        m4.metric("Silhouette (Non-Noise)", f"{sil:.4f}")
        st.caption(f"Davies-Bouldin Index: **{dbi:.4f}** | Calinski-Harabasz Index: **{ch:.4f}**")
    else:
        m4.metric("Silhouette (Non-Noise)", "N/A")
        st.caption("Silhouette Score membutuhkan minimal 2 cluster selain noise.")

    st.markdown("---")
    c_left, c_right = st.columns(2)

    with c_left:
        st.subheader("Visualisasi PCA 2D")
        pca = PCA(n_components=2, random_state=21)
        coords = pca.fit_transform(X_scaled)
        var = pca.explained_variance_ratio_ * 100

        fig, ax = plt.subplots(figsize=(7, 5))
        for lbl in sorted(df_res['Cluster'].unique()):
            sub = coords[labels == lbl]
            ax.scatter(
                sub[:, 0], sub[:, 1],
                label=f"Noise (-1) (n={len(sub)})" if lbl == -1 else f"Cluster {lbl} (n={len(sub)})",
                alpha=0.55 if lbl == -1 else 0.85,
                marker='x' if lbl == -1 else 'o',
                s=40 if lbl == -1 else 55
            )
        ax.set_xlabel(f"PC1 ({var[0]:.2f}% varians)")
        ax.set_ylabel(f"PC2 ({var[1]:.2f}% varians)")
        ax.set_title(f"DBSCAN (eps={eps}, min_samples={min_samples})")
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.5)
        st.pyplot(fig)

    with c_right:
        st.subheader("Rata-rata Pengeluaran per Cluster")
        st.dataframe(df_res.groupby('Cluster')[FITUR_CLUSTERING].mean().round(2), use_container_width=True)

        if 'Channel' in df_res.columns:
            st.subheader("Tabulasi Silang Cluster vs Channel")
            st.dataframe(pd.crosstab(df_res['Cluster'], df_res['Channel'], margins=True), use_container_width=True)

    with st.expander("Lihat Tabel Hasil Clustering Lengkap"):
        st.dataframe(df_res, use_container_width=True)
        st.download_button(
            "Unduh Hasil Clustering (CSV)",
            df_res.to_csv(index=False).encode('utf-8'),
            "hasil_clustering_dbscan.csv",
            "text/csv"
        )

# --- HALAMAN 3: CLASSIFICATION (RANDOM FOREST) ---
elif menu == "🌱 Classification (Random Forest)":
    st.title("Klasifikasi Varietas Kacang Kering — Random Forest")

    rf_model, metrics = train_random_forest()

    tab_pred, tab_eval = st.tabs(["Prediksi Data Baru", "Ringkasan Evaluasi Model"])

    with tab_pred:
        st.subheader("Input 16 Fitur Morfologi")
        input_data = {}
        cols = st.columns(4)
        for idx, feat in enumerate(metrics['features']):
            with cols[idx % 4]:
                input_data[feat] = st.number_input(
                    feat,
                    value=float(metrics['defaults'][feat]),
                    format="%.6f"
                )

        if st.button("Prediksi Varietas", type="primary"):
            df_in = pd.DataFrame([input_data])
            pred = rf_model.predict(df_in)[0]
            proba = rf_model.predict_proba(df_in)[0]

            st.success(f"Hasil Prediksi Varietas: **{pred}**")

            proba_df = pd.DataFrame({
                'Varietas': rf_model.classes_,
                'Probabilitas (%)': (proba * 100).round(2)
            }).sort_values(by='Probabilitas (%)', ascending=False)

            st.dataframe(proba_df, use_container_width=True, hide_index=True)

    with tab_eval:
        k1, k2, k3 = st.columns(3)
        k1.metric("Accuracy (Test Set)", f"{metrics['accuracy']:.4f}")
        k2.metric("Macro F1-Score", f"{metrics['macro_f1']:.4f}")
        k3.metric("Weighted F1-Score", f"{metrics['weighted_f1']:.4f}")

        st.markdown("---")
        e_left, e_right = st.columns([1.1, 1])

        with e_left:
            st.subheader("Confusion Matrix (Rasio 80:20)")
            fig_cm, ax_cm = plt.subplots(figsize=(7, 5.5))
            sns.heatmap(
                metrics['cm'], annot=True, fmt='d', cmap='Blues',
                xticklabels=metrics['labels'], yticklabels=metrics['labels'],
                linewidths=0.5, linecolor='gray', ax=ax_cm
            )
            ax_cm.set_xlabel("Prediksi")
            ax_cm.set_ylabel("Aktual")
            st.pyplot(fig_cm)

        with e_right:
            st.subheader("Classification Report")
            rep_df = pd.DataFrame(metrics['report']).T.round(4)
            st.dataframe(rep_df, use_container_width=True)
