import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from streamlit_option_menu import option_menu

import features  # noqa: F401  (dibutuhkan agar model.pkl bisa dimuat)

BASE = Path(__file__).parent
st.set_page_config(page_title="Prediksi Karier Rookie NBA", page_icon="🏀", layout="wide")
sns.set_theme(style="whitegrid")

LABELS = {
    "GP": "Game dimainkan (GP)", "MIN": "Menit per game (MIN)", "PTS": "Poin (PTS)",
    "FGS": "Field goal masuk (FGS)", "FGA": "Field goal percobaan (FGA)",
    "3PM": "Tiga angka masuk (3PM)", "3PA": "Tiga angka percobaan (3PA)",
    "FTM": "Lemparan bebas masuk (FTM)", "FTA": "Lemparan bebas percobaan (FTA)",
    "OREB": "Rebound ofensif (OREB)", "DREB": "Rebound defensif (DREB)",
    "AST": "Assist (AST)", "STL": "Steal (STL)", "BLK": "Blok (BLK)", "TOV": "Turnover (TOV)",
}


@st.cache_data
def load_data():
    return pd.read_csv(BASE / "nba_data.csv")


@st.cache_resource
def load_model():
    return joblib.load(BASE / "model.pkl")


@st.cache_data
def load_metrics():
    with open(BASE / "metrics.json") as f:
        return json.load(f)


df = load_data()
try:
    bundle = load_model()
except Exception as e:  # versi scikit-learn berbeda, file hilang, dll.
    st.error(
        "Model tidak dapat dimuat. Kemungkinan versi scikit-learn berbeda dari saat model dibuat. "
        "Jalankan ulang notebook untuk membuat model.pkl baru.\n\n"
        f"Detail: {type(e).__name__}: {e}"
    )
    st.stop()

model, FEATS = bundle["model"], bundle["features"]
M = load_metrics()
TOL_PTS = M.get("pts_tolerance", 0.25)
BEST = M["best_model"]
res_df = pd.DataFrame(M["results"]).set_index("Model")
best = res_df.loc[BEST]


def check_rows(d: pd.DataFrame):
    """Validasi domain NBA. Mengembalikan (galat_keras, peringatan) sebagai Series teks per baris."""
    hard = pd.Series([[] for _ in range(len(d))], index=d.index, dtype=object)
    soft = pd.Series([[] for _ in range(len(d))], index=d.index, dtype=object)
    rules = {
        "FGS > FGA": d["FGS"] > d["FGA"], "3PM > 3PA": d["3PM"] > d["3PA"],
        "FTM > FTA": d["FTM"] > d["FTA"], "3PM > FGS": d["3PM"] > d["FGS"],
        "3PA > FGA": d["3PA"] > d["FGA"],
        "GP di luar 1-82": (d["GP"] < 1) | (d["GP"] > 82),
        "MIN <= 0": d["MIN"] <= 0,
        "ada nilai negatif": (d[FEATS] < 0).any(axis=1),
    }
    for name, mask in rules.items():
        for i in d.index[mask.values]:
            hard[i] = hard[i] + [name]
    gap = (d["PTS"] - (2 * d["FGS"] + d["3PM"] + d["FTM"])).abs()
    for i in d.index[(gap > TOL_PTS + 1e-9).values]:
        soft[i] = soft[i] + [f"PTS tidak konsisten dengan 2*FGS+3PM+FTM (selisih {gap[i]:.2f})"]
    return hard, soft


def clean_numeric(d: pd.DataFrame):
    """Pastikan kolom fitur ada, numerik, dan tidak kosong. Mengembalikan (df, pesan_galat)."""
    miss = [c for c in FEATS if c not in d.columns]
    if miss:
        return None, f"Kolom tidak ditemukan: {miss}"
    out = d[FEATS].apply(pd.to_numeric, errors="coerce")
    if out.isna().any().any():
        return None, "Ada nilai kosong atau non-numerik pada kolom fitur."
    if not np.isfinite(out.values).all():
        return None, "Ada nilai tak hingga pada kolom fitur."
    return out, None


# ------------------------------------------------------------------ menu
with st.sidebar:
    selected = option_menu(
        "Menu",
        ["Beranda", "Dataset", "Eksplorasi Data", "Evaluasi Model", "Prediksi"],
        icons=["house", "table", "bar-chart", "clipboard-data", "magic"],
        menu_icon="list",
        default_index=0,
    )
    st.caption(f"Model aktif: **{BEST}**")
    st.caption(f"Set fitur: {M['feature_set']}")

# ------------------------------------------------------------------ Beranda
if selected == "Beranda":
    st.title("🏀 Prediksi Umur Karier Rookie NBA")
    st.write(
        "Aplikasi ini memprediksi apakah seorang pemain rookie NBA akan bertahan "
        "**minimal 5 tahun** di liga, berdasarkan statistik musim rookie-nya. "
        "Ini adalah masalah **klasifikasi biner** yang dikerjakan dengan tahapan KDD."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah pemain", f"{len(df):,}")
    c2.metric("Akurasi (uji)", f"{best['Accuracy']:.1%}",
              delta=f"{(best['Accuracy'] - M['baseline_accuracy']) * 100:+.1f} poin vs baseline")
    c3.metric("Balanced accuracy", f"{best['Balanced Acc']:.3f}")
    c4.metric("ROC-AUC (uji)", f"{best['ROC-AUC']:.3f}")
    lo, hi = M["ci"]["roc_auc"]
    st.caption(f"ROC-AUC 95% CI: {lo:.3f} – {hi:.3f}. Baseline (selalu menebak kelas mayoritas): "
               f"akurasi {M['baseline_accuracy']:.1%}, balanced accuracy 0.500.")

    st.subheader("Alur KDD")
    st.markdown(
        "1. **Selection**: 15 statistik pemain, target `5Yrs`, `Name` tidak dipakai sebagai fitur\n"
        "2. **Preprocessing**: validasi logis dan konsistensi PTS (dengan toleransi pembulatan), "
        "pemeriksaan identitas pemain, outlier dipertahankan\n"
        "3. **Transformation**: fitur turunan, rasio penyebut nol → `NaN` + imputasi median di dalam pipeline, `RobustScaler`\n"
        "4. **Data Mining**: 6 algoritma × 3 eksperimen fitur dengan *hyperparameter tuning*\n"
        f"5. **Evaluation**: model dipilih dengan aturan 1-SE → **{BEST}** ({M['feature_set']})"
    )
    st.info("Gunakan menu **Prediksi** di sebelah kiri untuk mencoba model.")
    with st.expander("Batasan model"):
        st.markdown(
            "- Dataset tidak memuat ID pemain atau musim, sehingga keunikan pemain tidak dapat diverifikasi.\n"
            "- Model bersifat **prediktif, bukan kausal**.\n"
            "- Skor sedang karena umur karier juga dipengaruhi cedera, peran tim, dan keputusan manajemen.\n"
            "- Gunakan hasil sebagai alat bantu, bukan penentu tunggal."
        )

# ------------------------------------------------------------------ Dataset
elif selected == "Dataset":
    st.title("📋 Dataset")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baris", f"{df.shape[0]:,}")
    c2.metric("Kolom", df.shape[1])
    c3.metric("Nilai kosong", int(df.isna().sum().sum()))
    c4.metric("Baris nama berulang", int(df["Name"].duplicated(keep=False).sum()))

    q = st.text_input("Cari nama pemain")
    view = df[df["Name"].str.contains(q, case=False, na=False, regex=False)] if q else df
    st.dataframe(view, width="stretch", height=380)

    st.subheader("Statistik deskriptif")
    st.dataframe(df.drop(columns="Name").describe().T.round(2), width="stretch")
    st.caption(
        "Catatan kualitas: semua pemeriksaan logis lolos. Selisih PTS terhadap 2·FGS+3PM+FTM maksimal 0,2, "
        f"masih di bawah batas pembulatan teoretis {TOL_PTS}. Nama berulang dipertahankan karena tidak ada ID pemain."
    )
    st.download_button("Unduh dataset (CSV)", df.to_csv(index=False), "nba_data.csv", "text/csv")

# ------------------------------------------------------------------ Eksplorasi
elif selected == "Eksplorasi Data":
    st.title("📊 Eksplorasi Data")
    tab1, tab2, tab3 = st.tabs(["Distribusi target", "Fitur vs target", "Korelasi"])

    with tab1:
        counts = df["5Yrs"].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        sns.barplot(x=["0 (< 5 tahun)", "1 (≥ 5 tahun)"], y=counts.values, ax=ax,
                    hue=["a", "b"], palette=["#fc9272", "#74c476"], legend=False)
        for i, v in enumerate(counts.values):
            ax.text(i, v + 8, f"{v} ({v / len(df):.0%})", ha="center")
        ax.set_ylabel("Jumlah pemain")
        st.pyplot(fig)
        st.caption("Kelas cukup seimbang (sekitar 62:38), sehingga tidak dilakukan oversampling.")

    with tab2:
        feat = st.selectbox("Pilih fitur", FEATS, format_func=lambda c: LABELS[c])
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        sns.boxplot(data=df, x="5Yrs", y=feat, ax=axes[0], hue="5Yrs",
                    palette=["#fc9272", "#74c476"], legend=False)
        sns.histplot(data=df, x=feat, hue="5Yrs", kde=True, ax=axes[1],
                     palette=["#fc9272", "#74c476"])
        st.pyplot(fig)

    with tab3:
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(df[FEATS].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                    ax=ax, annot_kws={"size": 7})
        st.pyplot(fig)
        st.caption("Beberapa fitur (PTS, FGS, FGA) sangat berkorelasi, jadi pengaruh tiap fitur tidak bisa dibaca sendiri-sendiri.")

# ------------------------------------------------------------------ Evaluasi
elif selected == "Evaluasi Model":
    st.title("🧪 Evaluasi Model")
    sr = M["selection_rule"]
    st.success(
        f"Model terpilih: **{BEST}** dengan set fitur **{M['feature_set']}**. "
        f"Dipilih dengan aturan 1-SE: {sr['n_in_pool']} konfigurasi berada dalam satu galat baku "
        f"({sr['cutoff']:.3f} – {sr['best_score']:.3f}), lalu dipilih yang paling sederhana. "
        f"Parameter: `{M['best_params']}`"
    )
    t1, t2, t3, t4, t5 = st.tabs(["Perbandingan model", "Eksperimen fitur", "ROC & confusion matrix",
                                  "Ambang keputusan", "Fitur penting & sensitivitas"])

    with t1:
        show = ["Accuracy", "Balanced Acc", "Precision (1)", "Recall (1)", "F1 (1)", "Recall (0)", "F1 (0)",
                "MCC", "ROC-AUC", "Avg Precision", "CV ROC-AUC", "CV std", "Gap (train-CV)"]
        st.dataframe(res_df[show].style.format("{:.3f}", na_rep="–"), width="stretch")
        st.caption("Metrik pada data uji (ambang 0,5). Gap (train-CV) besar menandakan overfitting. "
                   "Baris Dummy adalah baseline yang selalu menebak kelas mayoritas.")
        lo, hi = M["ci"]["roc_auc"]
        blo, bhi = M["ci"]["balanced_acc"]
        st.write(f"Model terpilih: ROC-AUC 95% CI **{lo:.3f} – {hi:.3f}**, "
                 f"balanced accuracy 95% CI **{blo:.3f} – {bhi:.3f}**.")

    with t2:
        ab = pd.DataFrame(M["ablation"])
        order = list(dict.fromkeys(ab["Model"]))
        pv = ab.pivot(index="Model", columns="Fitur", values="CV ROC-AUC").loc[order]
        sd = ab.pivot(index="Model", columns="Fitur", values="CV std").loc[order]
        st.write("**CV ROC-AUC** (5-fold × 3 ulangan, data latih)")
        st.dataframe(pv.style.format("{:.4f}").highlight_max(axis=None, color="#c7e9c0"), width="stretch")
        st.write("**Simpangan baku** antar-lipatan")
        st.dataframe(sd.style.format("{:.4f}"), width="stretch")
        st.caption("A = baseline, B = rasio penyebut nol jadi NaN + indikator NO_3PA, C = B + fitur efisiensi tambahan. "
                   "Selisih antar konfigurasi teratas sangat kecil dibanding simpangan bakunya.")

    with t3:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Kurva ROC")
            fig, ax = plt.subplots(figsize=(5.5, 4.8))
            for name, v in M["roc_curves"].items():
                ax.plot(v["fpr"], v["tpr"], label=name, lw=2.2 if name == BEST else 1,
                        alpha=1 if name == BEST else .6)
            ax.plot([0, 1], [0, 1], "k--", alpha=.4)
            ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
            ax.legend(fontsize=7)
            st.pyplot(fig)
        with c2:
            st.subheader("Confusion matrix")
            which = st.radio("Ambang", ["0,5", f"{M['threshold']:.2f} (terpilih)"], horizontal=True)
            cm = M["confusion_matrix_default"] if which == "0,5" else M["confusion_matrix_tuned"]
            fig, ax = plt.subplots(figsize=(4.5, 4))
            sns.heatmap(np.array(cm), annot=True, fmt="d", cmap="Blues", cbar=False,
                        xticklabels=["Pred 0", "Pred 1"], yticklabels=["Aktual 0", "Aktual 1"], ax=ax)
            st.pyplot(fig)

    with t4:
        st.write(
            f"Ambang dipilih dari prediksi *out-of-fold* pada data latih dengan kriteria **balanced accuracy**: "
            f"**{M['threshold']:.2f}**. Ambang yang lebih rendah menangkap lebih banyak pemain yang bertahan "
            "tetapi lebih banyak salah menebak pemain yang tidak bertahan, dan sebaliknya."
        )
        th = pd.DataFrame(M["threshold_table"])
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(th.threshold, th.BalAcc, label="Balanced accuracy")
        ax.plot(th.threshold, th.Recall0, label="Recall kelas 0")
        ax.plot(th.threshold, th.Recall1, label="Recall kelas 1")
        ax.axvline(M["threshold"], color="k", ls="--"); ax.axvline(0.5, color="gray", ls=":")
        ax.set_xlabel("Ambang"); ax.legend(fontsize=8)
        st.pyplot(fig)

    with t5:
        st.subheader("Permutation importance")
        mode = st.radio("Tampilkan", ["Per kelompok fitur berkorelasi", "Per fitur"], horizontal=True)
        src = M["importance_group"] if mode.startswith("Per kelompok") else M["importance_single"]
        imp = pd.DataFrame(src).T.sort_values("mean")
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.barh(imp.index, imp["mean"], xerr=imp["std"], color="#6baed6")
        ax.set_xlabel("Penurunan ROC-AUC saat diacak")
        st.pyplot(fig)
        st.caption("Menunjukkan fitur yang dipakai model, bukan penyebab pemain bertahan. "
                   "Fitur yang berkorelasi tinggi saling menutupi, jadi nilai kelompok lebih dapat dipercaya.")
        st.subheader("Uji sensitivitas identitas pemain")
        st.dataframe(pd.DataFrame(M["sensitivity"]).style.format({"ROC-AUC rata-rata": "{:.4f}", "Std": "{:.4f}"}),
                     width="stretch")

# ------------------------------------------------------------------ Prediksi
elif selected == "Prediksi":
    st.title("🔮 Prediksi Umur Karier")
    thr = st.slider("Ambang keputusan (peluang minimal untuk diprediksi bertahan)", 0.30, 0.80,
                    float(M["threshold"]), 0.01,
                    help="Default adalah ambang yang dipilih dari validasi. Naikkan untuk lebih berhati-hati "
                         "memprediksi 'bertahan', turunkan untuk lebih longgar.")
    mode = st.radio("Mode input", ["Satu pemain (manual)", "Banyak pemain (unggah CSV)"], horizontal=True)

    if mode.startswith("Satu"):
        names = ["(isi manual)"] + sorted(df["Name"].unique().tolist())
        pick = st.selectbox("Isi otomatis dari pemain di dataset (opsional)", names)
        defaults = {c: M["feature_ranges"][c][2] for c in FEATS}
        if pick != names[0]:
            defaults = df[df["Name"] == pick].iloc[0][FEATS].astype(float).to_dict()

        with st.form("form"):
            cols = st.columns(3)
            vals = {}
            for i, c in enumerate(FEATS):
                hi = M["feature_ranges"][c][1]
                vals[c] = cols[i % 3].number_input(
                    LABELS[c], min_value=0.0, max_value=float(hi) * 2,
                    value=float(defaults[c]), step=1.0 if c == "GP" else 0.1,
                    key=f"{c}-{pick}",
                )
            go = st.form_submit_button("Prediksi", type="primary")

        if go:
            row, err = clean_numeric(pd.DataFrame([vals]))
            if err:
                st.error(err)
            else:
                hard, soft = check_rows(row)
                if hard.iloc[0]:
                    for e in hard.iloc[0]:
                        st.error(f"Input tidak valid: {e}")
                else:
                    for w in soft.iloc[0]:
                        st.warning(w + ". Periksa kembali angka input (toleransi pembulatan " + f"{TOL_PTS}).")
                    p = float(model.predict_proba(row[FEATS])[:, 1][0])
                    c1, c2 = st.columns([1, 2])
                    c1.metric("Peluang bertahan ≥ 5 tahun", f"{p:.1%}")
                    c2.progress(min(max(p, 0.0), 1.0))
                    if p >= thr:
                        st.success(f"Prediksi: **bertahan ≥ 5 tahun** di NBA (ambang {thr:.2f})")
                    else:
                        st.warning(f"Prediksi: **kurang dari 5 tahun** di NBA (ambang {thr:.2f})")
                    st.caption(
                        f"Akurasi model sekitar {best['Accuracy']:.0%} pada data uji "
                        f"(baseline {M['baseline_accuracy']:.0%}). Hasil ini alat bantu, bukan kepastian."
                    )
    else:
        st.write("Unggah CSV dengan kolom: " + ", ".join(FEATS))
        up = st.file_uploader("File CSV", type="csv")
        if up:
            new = pd.read_csv(up)
            clean, err = clean_numeric(new)
            if err:
                st.error(err)
            else:
                hard, soft = check_rows(clean)
                bad = hard.map(bool)
                if bad.any():
                    st.error(f"{int(bad.sum())} baris tidak valid dan dilewati.")
                ok = ~bad
                out = new.copy()
                out["P(>=5 tahun)"] = np.nan
                out["Prediksi"] = ""
                if ok.any():
                    prob = model.predict_proba(clean.loc[ok, FEATS])[:, 1]
                    out.loc[ok, "P(>=5 tahun)"] = prob.round(3)
                    out.loc[ok, "Prediksi"] = np.where(prob >= thr, "≥ 5 tahun", "< 5 tahun")
                out["Catatan"] = [
                    "; ".join(h) if h else ("; ".join(s) if s else "")
                    for h, s in zip(hard, soft)
                ]
                st.dataframe(out, width="stretch")
                st.download_button("Unduh hasil", out.to_csv(index=False), "hasil_prediksi.csv", "text/csv")
