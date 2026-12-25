"""
Aplikasi Streamlit: Prediksi Keinginan Peserta Pelatihan Pindah Kerja
-------------------------------------------------------------------
Aplikasi ini memuat pipeline model terbaik (`model_terbaik.joblib`) yang
dilatih pada notebook `UASBENGKOD_14860_Ailsa (2).ipynb` untuk memprediksi
apakah seorang peserta pelatihan berpotensi ingin pindah kerja atau tidak.
"""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ==============================================================================
# 1. KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# 2. KONSTANTA URUTAN KOLOM & PILIHAN DROPDOWN (HASIL PEMBERSIHAN NOTEBOOK)
# ==============================================================================
# Urutan dan nama 21 fitur HARUS persis sama dengan X_clean saat model dilatih
KOLOM_FITUR = [
    "kode_kota",
    "indeks_pembangunan_kota",
    "jenis_kelamin",
    "pengalaman_relevan",
    "status_kuliah",
    "pendidikan",
    "jurusan",
    "lama_pengalaman_thn",
    "ukuran_perusahaan",
    "tipe_perusahaan",
    "jeda_pindah_kerja_thn",
    "jam_pelatihan",
    "sumber_info",
    "skor_tes_awal",
    "jumlah_modul_selesai",
    "skor_kepuasan_kerja",
    "persentase_kenaikan_gaji",
    "jarak_rumah_ke_kantor_km",
    "kegiatan_ekstrakurikuler",
    "akses_lamaran_linkedin",
    "sertifikasi_it",
]

# Daftar kode kota unik yang sudah dibersihkan (diurutkan secara natural: k1, k2, ..., k180)
PILIHAN_KODE_KOTA = sorted(
    [
        "k1", "k10", "k100", "k101", "k102", "k103", "k104", "k105", "k106", "k107",
        "k109", "k11", "k111", "k114", "k115", "k116", "k117", "k118", "k12", "k120",
        "k121", "k123", "k126", "k127", "k128", "k129", "k13", "k131", "k133", "k134",
        "k136", "k138", "k139", "k14", "k140", "k141", "k142", "k143", "k144", "k145",
        "k146", "k149", "k150", "k152", "k155", "k157", "k158", "k159", "k16", "k160",
        "k162", "k165", "k166", "k167", "k171", "k173", "k175", "k176", "k179", "k18",
        "k180", "k19", "k2", "k20", "k21", "k23", "k24", "k25", "k26", "k27",
        "k28", "k30", "k31", "k33", "k36", "k37", "k39", "k40", "k41", "k42",
        "k43", "k44", "k45", "k46", "k48", "k50", "k53", "k54", "k55", "k57",
        "k59", "k61", "k62", "k64", "k65", "k67", "k69", "k7", "k70", "k71",
        "k72", "k73", "k74", "k75", "k76", "k77", "k78", "k79", "k8", "k80",
        "k81", "k82", "k83", "k84", "k89", "k9", "k90", "k91", "k93", "k94",
        "k97", "k98", "k99",
    ],
    key=lambda x: int(x[1:]),
)

PILIHAN_JENIS_KELAMIN = ["laki-laki", "perempuan", "lainnya"]
PILIHAN_PENGALAMAN_RELEVAN = ["ada", "tidak ada"]
PILIHAN_STATUS_KULIAH = ["tidak kuliah", "kuliah penuh waktu", "kuliah paruh waktu"]
PILIHAN_PENDIDIKAN = ["sd", "sma", "s1", "s2", "s3"]
PILIHAN_JURUSAN = ["stem", "bisnis", "humaniora", "seni", "lainnya", "tanpa jurusan"]
PILIHAN_LAMA_PENGALAMAN = ["<1"] + [str(i) for i in range(1, 21)] + [">20"]
PILIHAN_UKURAN_PERUSAHAAN = [
    "<10", "10-49", "50-99", "100-500", "500-999", "1000-4999", "5000-9999", "10000+"
]
PILIHAN_TIPE_PERUSAHAAN = [
    "swasta (pt)",
    "startup tahap awal",
    "startup berpendanaan",
    "sektor publik",
    "lsm",
    "lainnya",
]
PILIHAN_JEDA_PINDAH = ["belum pernah", "1", "2", "3", "4", ">4"]
PILIHAN_SUMBER_INFO = ["linkedin", "instagram", "iklan", "teman", "website kampus"]
PILIHAN_EKSTRAKURIKULER = ["tidak ada", "olahraga", "relawan", "seni"]
PILIHAN_LINKEDIN = ["tidak pernah", "kadang", "sering"]
PILIHAN_SERTIFIKASI_IT = [
    "tidak ada",
    "analytics translator",
    "applied statistics pr",
    "automl practitioner",
    "bi dashboard master",
    "big data architect li",
    "certified data wrangl",
    "cloud etl associate",
    "computer vision start",
    "data ethics officer",
    "data governance basic",
    "data science bootcamp",
    "deep learning practit",
    "experiment design pro",
    "feature store admin",
    "graph analytics cert",
    "ml ops foundations",
    "nlp engineer basic",
    "python automation cer",
    "sql performance speci",
    "streaming data engine",
    "time series specialis",
]

# Placeholder teks yang diperlakukan sebagai nilai kosong (NaN) di notebook
PLACEHOLDERS = ["?", "-", "tidak diisi", "tidak diketahui", "null", "nan", ""]

# Kolom kategorikal/teks yang perlu dinormalisasi sebelum masuk ke Pipeline
KOLOM_TEKS = [
    "kode_kota",
    "jenis_kelamin",
    "pengalaman_relevan",
    "status_kuliah",
    "pendidikan",
    "jurusan",
    "ukuran_perusahaan",
    "tipe_perusahaan",
    "jeda_pindah_kerja_thn",
    "sumber_info",
    "kegiatan_ekstrakurikuler",
    "akses_lamaran_linkedin",
    "sertifikasi_it",
]

# Deskripsi 21 fitur untuk ditampilkan sebagai panduan pengguna
PENJELASAN_FITUR = [
    ("kode_kota", "Kategorikal", "Kode wilayah/kota asal peserta pelatihan (contoh: k1, k21, k103)."),
    ("indeks_pembangunan_kota", "Numerik (0 - 1)", "Indeks pembangunan kota tempat tinggal peserta."),
    ("jenis_kelamin", "Kategorikal", "Jenis kelamin peserta (laki-laki, perempuan, lainnya)."),
    ("pengalaman_relevan", "Kategorikal", "Apakah peserta memiliki pengalaman kerja yang relevan dengan bidang pelatihan."),
    ("status_kuliah", "Kategorikal", "Status perkuliahan saat ini (tidak kuliah, penuh waktu, paruh waktu)."),
    ("pendidikan", "Kategorikal", "Jenjang pendidikan terakhir peserta (sd, sma, s1, s2, s3)."),
    ("jurusan", "Kategorikal", "Bidang jurusan pendidikan terakhir (stem, bisnis, humaniora, dll.)."),
    ("lama_pengalaman_thn", "Numerik (<1 s.d. >20)", "Total lama pengalaman kerja dalam tahun (dikonversi ke angka 0-21)."),
    ("ukuran_perusahaan", "Kategorikal", "Skala jumlah karyawan di perusahaan tempat peserta bekerja saat ini."),
    ("tipe_perusahaan", "Kategorikal", "Jenis institusi/perusahaan tempat bekerja (swasta, startup, publik, lsm, dll.)."),
    ("jeda_pindah_kerja_thn", "Kategorikal", "Jarak tahun sejak terakhir kali peserta berpindah pekerjaan."),
    ("jam_pelatihan", "Numerik (0 - 500)", "Total jam pelatihan yang telah diikuti oleh peserta."),
    ("sumber_info", "Kategorikal", "Saluran informasi tempat peserta mengetahui program pelatihan."),
    ("skor_tes_awal", "Numerik (0 - 100)", "Nilai tes kemampuan awal sebelum memulai pelatihan."),
    ("jumlah_modul_selesai", "Numerik (0 - 44)", "Banyaknya modul pelatihan yang berhasil diselesaikan peserta."),
    ("skor_kepuasan_kerja", "Numerik (30 - 90)", "Tingkat kepuasan peserta terhadap pekerjaannya saat ini."),
    ("persentase_kenaikan_gaji", "Numerik (0 - 20%)", "Persentase kenaikan gaji terakhir yang diterima peserta."),
    ("jarak_rumah_ke_kantor_km", "Numerik (1 - 60 km)", "Jarak tempuh antara rumah peserta dan lokasi kantor."),
    ("kegiatan_ekstrakurikuler", "Kategorikal", "Aktivitas di luar pekerjaan/kuliah (olahraga, relawan, seni, tidak ada)."),
    ("akses_lamaran_linkedin", "Kategorikal", "Seberapa sering peserta mengakses atau melamar kerja melalui LinkedIn."),
    ("sertifikasi_it", "Kategorikal", "Sertifikasi bidang IT/data yang dimiliki peserta."),
]


# ==============================================================================
# 3. FUNGSI PEMUATAN MODEL & PEMBERSIHAN INPUT
# ==============================================================================
@st.cache_resource
def muat_model():
    """Memuat pipeline model terbaik dari file joblib."""
    lokasi_model = Path(__file__).parent / "model_terbaik.joblib"
    return joblib.load(lokasi_model)


def bersihkan_input(df_mentah: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Melakukan langkah pembersihan di luar Pipeline agar sama persis dengan notebook:
    1. Perbaikan anomali format Excel ('Oct-49' -> '10-49').
    2. Normalisasi teks: huruf kecil & hapus spasi berlebih, placeholder -> NaN.
    3. Konversi `lama_pengalaman_thn` ('<1' -> 0, '>20' -> 21) menjadi numerik.
    4. Batas nilai tidak wajar diubah ke NaN agar diisi median oleh Pipeline.
    5. Urutan & nama kolom disamakan dengan data latih (`KOLOM_FITUR`).
    """
    df = df_mentah.copy()
    catatan_pembersihan = []

    # 1. Perbaikan anomali format Excel pada ukuran_perusahaan
    if "ukuran_perusahaan" in df.columns:
        df["ukuran_perusahaan"] = df["ukuran_perusahaan"].replace(
            {"Oct-49": "10-49", "oct-49": "10-49"}
        )

    # 2. Normalisasi teks (huruf kecil, hapus spasi berlebih, placeholder -> NaN)
    for col in KOLOM_TEKS:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.lower()
            df[col] = df[col].replace(PLACEHOLDERS, np.nan)

    # 3. Konversi lama_pengalaman_thn ke angka ('<1' -> 0, '>20' -> 21)
    if "lama_pengalaman_thn" in df.columns:
        df["lama_pengalaman_thn"] = (
            df["lama_pengalaman_thn"]
            .astype(str)
            .str.strip()
            .replace({">20": 21, "<1": 0})
            .pipe(pd.to_numeric, errors="coerce")
        )

    # 4. Batas nilai tidak wajar (diubah ke NaN agar diimputasi median di Pipeline)
    if "indeks_pembangunan_kota" in df.columns:
        di_luar_batas = (df["indeks_pembangunan_kota"] < 0) | (df["indeks_pembangunan_kota"] > 1)
        if di_luar_batas.any():
            df.loc[di_luar_batas, "indeks_pembangunan_kota"] = np.nan
            catatan_pembersihan.append(
                "`indeks_pembangunan_kota` di luar rentang 0–1 diubah ke NaN (diisi median)."
            )

    if "jam_pelatihan" in df.columns:
        di_luar_batas = (df["jam_pelatihan"] < 0) | (df["jam_pelatihan"] > 500)
        if di_luar_batas.any():
            df.loc[di_luar_batas, "jam_pelatihan"] = np.nan
            catatan_pembersihan.append(
                "`jam_pelatihan` di luar rentang 0–500 diubah ke NaN (diisi median)."
            )

    if "skor_tes_awal" in df.columns:
        di_luar_batas = (df["skor_tes_awal"] < 0) | (df["skor_tes_awal"] > 100)
        if di_luar_batas.any():
            df.loc[di_luar_batas, "skor_tes_awal"] = np.nan
            catatan_pembersihan.append(
                "`skor_tes_awal` di luar rentang 0–100 diubah ke NaN (diisi median)."
            )

    # 5. Pastikan urutan dan nama kolom persis sama dengan data latih
    df = df[KOLOM_FITUR]
    return df, catatan_pembersihan


def ambil_feature_importance(model_pipe, top_n: int = 12) -> pd.DataFrame:
    """Mengambil fitur paling berpengaruh dari Random Forest di dalam Pipeline."""
    preprocessor = model_pipe.named_steps["preprocess"]
    estimator = model_pipe.named_steps["model"]

    nama_fitur = preprocessor.get_feature_names_out()
    nama_bersih = [f.replace("num__", "").replace("cat__", "") for f in nama_fitur]

    df_imp = (
        pd.DataFrame({"Fitur": nama_bersih, "Importance": estimator.feature_importances_})
        .sort_values(by="Importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return df_imp


# ==============================================================================
# 4. ANTARMUKA UTAMA APLIKASI
# ==============================================================================
st.title("💼 Prediksi Keinginan Peserta Pelatihan Pindah Kerja")
st.markdown(
    "Aplikasi ini memprediksi kecenderungan peserta pelatihan untuk **pindah kerja** "
    "berdasarkan profil demografi, latar belakang pekerjaan, dan aktivitas pelatihan "
    "menggunakan model **Tuned Random Forest**."
)

# Muat model
try:
    model_pipe = muat_model()
except Exception as err:
    st.error(
        f"Gagal memuat `model_terbaik.joblib`. Pastikan file model tersedia di direktori "
        f"yang sama dengan `app.py` dan versi library sesuai `requirements.txt`.\n\nDetail: {err}"
    )
    st.stop()

# Sidebar informasi ringkas & catatan
with st.sidebar:
    st.header("ℹ️ Tentang Model")
    st.markdown(
        """
        - **Algoritma:** Tuned Random Forest (`Pipeline` dengan `RobustScaler`, `OneHotEncoder`, `SimpleImputer`, dan `SMOTE`).
        - **Jumlah Fitur:** 21 fitur input.
        - **Target:** `ingin_pindah_kerja` (0 = Tidak ingin pindah kerja, 1 = Ingin pindah kerja).
        """
    )
    st.warning(
        "**Catatan Penting:** Hasil yang ditampilkan hanyalah **prediksi** berdasarkan "
        "pola data historis pelatihan, bukan kepastian mutlak ataupun hubungan sebab-akibat. "
        "Gunakan hasil ini sebagai bahan pertimbangan pendukung."
    )

# Tab navigasi agar tampilan rapi dan terstruktur
tab_prediksi, tab_grafik, tab_fitur = st.tabs(
    ["🔮 Prediksi Peserta", "📊 Fitur Paling Berpengaruh", "📖 Penjelasan 21 Fitur"]
)

# ------------------------------------------------------------------------------
# TAB 1: FORM INPUT & HASIL PREDIKSI
# ------------------------------------------------------------------------------
with tab_prediksi:
    st.subheader("Masukkan Data Peserta Pelatihan")

    with st.form("form_prediksi_peserta"):
        # Bagian A: Profil & Pendidikan
        st.markdown("##### 1. Profil & Pendidikan")
        col1, col2, col3 = st.columns(3)
        with col1:
            kode_kota = st.selectbox(
                "Kode Kota",
                PILIHAN_KODE_KOTA,
                index=PILIHAN_KODE_KOTA.index("k103") if "k103" in PILIHAN_KODE_KOTA else 0,
            )
            indeks_pembangunan_kota = st.number_input(
                "Indeks Pembangunan Kota (0–1)",
                value=0.903,
                step=0.01,
                format="%.3f",
                help="Rentang logis 0 sampai 1. Nilai di luar rentang akan diimputasi median.",
            )
            jenis_kelamin = st.selectbox("Jenis Kelamin", PILIHAN_JENIS_KELAMIN)
        with col2:
            status_kuliah = st.selectbox("Status Kuliah", PILIHAN_STATUS_KULIAH)
            pendidikan = st.selectbox("Pendidikan Terakhir", PILIHAN_PENDIDIKAN, index=2)
            jurusan = st.selectbox("Jurusan", PILIHAN_JURUSAN)
        with col3:
            pengalaman_relevan = st.selectbox("Pengalaman Relevan", PILIHAN_PENGALAMAN_RELEVAN)
            lama_pengalaman_thn = st.selectbox(
                "Lama Pengalaman Kerja (Tahun)",
                PILIHAN_LAMA_PENGALAMAN,
                index=9,  # default '9' (median)
            )
            sertifikasi_it = st.selectbox("Sertifikasi IT", PILIHAN_SERTIFIKASI_IT)

        st.divider()

        # Bagian B: Pekerjaan & Perusahaan
        st.markdown("##### 2. Pekerjaan & Perusahaan")
        col4, col5, col6 = st.columns(3)
        with col4:
            ukuran_perusahaan = st.selectbox(
                "Ukuran Perusahaan (Karyawan)", PILIHAN_UKURAN_PERUSAHAAN, index=2
            )
            tipe_perusahaan = st.selectbox("Tipe Perusahaan", PILIHAN_TIPE_PERUSAHAAN)
        with col5:
            jeda_pindah_kerja_thn = st.selectbox(
                "Jeda Pindah Kerja (Tahun)", PILIHAN_JEDA_PINDAH, index=1
            )
            skor_kepuasan_kerja = st.number_input(
                "Skor Kepuasan Kerja (30–90)",
                min_value=0.0,
                max_value=100.0,
                value=69.3,
                step=0.5,
            )
        with col6:
            persentase_kenaikan_gaji = st.number_input(
                "Persentase Kenaikan Gaji (%)",
                min_value=0.0,
                max_value=100.0,
                value=11.38,
                step=0.5,
            )
            jarak_rumah_ke_kantor_km = st.number_input(
                "Jarak Rumah ke Kantor (km)",
                min_value=0.0,
                max_value=200.0,
                value=30.0,
                step=1.0,
            )

        st.divider()

        # Bagian C: Pelatihan & Aktivitas
        st.markdown("##### 3. Pelatihan & Aktivitas")
        col7, col8, col9 = st.columns(3)
        with col7:
            jam_pelatihan = st.number_input(
                "Jam Pelatihan (0–500)",
                value=47.0,
                step=1.0,
                help="Rentang logis 0 sampai 500 jam. Nilai di luar rentang akan diimputasi median.",
            )
            skor_tes_awal = st.number_input(
                "Skor Tes Awal (0–100)",
                value=62.1,
                step=0.5,
                help="Rentang logis 0 sampai 100. Nilai di luar rentang akan diimputasi median.",
            )
        with col8:
            jumlah_modul_selesai = st.number_input(
                "Jumlah Modul Selesai",
                min_value=0,
                max_value=100,
                value=6,
                step=1,
            )
            sumber_info = st.selectbox("Sumber Info Pelatihan", PILIHAN_SUMBER_INFO)
        with col9:
            kegiatan_ekstrakurikuler = st.selectbox(
                "Kegiatan Ekstrakurikuler", PILIHAN_EKSTRAKURIKULER
            )
            akses_lamaran_linkedin = st.selectbox(
                "Frekuensi Akses Lamaran LinkedIn", PILIHAN_LINKEDIN
            )

        tombol_prediksi = st.form_submit_button(
            "🔍 Prediksi Keinginan Pindah Kerja", type="primary", width="stretch"
        )

    if tombol_prediksi:
        # Susun data input ke DataFrame sesuai 21 fitur
        data_mentah = pd.DataFrame(
            [
                {
                    "kode_kota": kode_kota,
                    "indeks_pembangunan_kota": indeks_pembangunan_kota,
                    "jenis_kelamin": jenis_kelamin,
                    "pengalaman_relevan": pengalaman_relevan,
                    "status_kuliah": status_kuliah,
                    "pendidikan": pendidikan,
                    "jurusan": jurusan,
                    "lama_pengalaman_thn": lama_pengalaman_thn,
                    "ukuran_perusahaan": ukuran_perusahaan,
                    "tipe_perusahaan": tipe_perusahaan,
                    "jeda_pindah_kerja_thn": jeda_pindah_kerja_thn,
                    "jam_pelatihan": jam_pelatihan,
                    "sumber_info": sumber_info,
                    "skor_tes_awal": skor_tes_awal,
                    "jumlah_modul_selesai": jumlah_modul_selesai,
                    "skor_kepuasan_kerja": skor_kepuasan_kerja,
                    "persentase_kenaikan_gaji": persentase_kenaikan_gaji,
                    "jarak_rumah_ke_kantor_km": jarak_rumah_ke_kantor_km,
                    "kegiatan_ekstrakurikuler": kegiatan_ekstrakurikuler,
                    "akses_lamaran_linkedin": akses_lamaran_linkedin,
                    "sertifikasi_it": sertifikasi_it,
                }
            ]
        )

        # Jalankan pembersihan di luar Pipeline (sama dengan notebook)
        data_bersih, catatan_pembersihan = bersihkan_input(data_mentah)

        if catatan_pembersihan:
            st.info("**Penyesuaian nilai otomatis:** " + " ".join(catatan_pembersihan))

        # Prediksi kelas dan probabilitas
        prediksi = int(model_pipe.predict(data_bersih)[0])
        probabilitas = model_pipe.predict_proba(data_bersih)[0]
        prob_tidak_pindah = float(probabilitas[0]) * 100
        prob_ingin_pindah = float(probabilitas[1]) * 100

        st.subheader("Hasil Prediksi")
        if prediksi == 1:
            st.warning(
                f"### ⚠️ Ingin pindah kerja\n"
                f"Peserta diprediksi **ingin pindah kerja** dengan probabilitas "
                f"**{prob_ingin_pindah:.1f}%**."
            )
        else:
            st.success(
                f"### ✅ Tidak ingin pindah kerja\n"
                f"Peserta diprediksi **tidak ingin pindah kerja** dengan probabilitas "
                f"**{prob_tidak_pindah:.1f}%**."
            )

        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.metric("Probabilitas Tidak Ingin Pindah Kerja (0)", f"{prob_tidak_pindah:.2f}%")
            st.progress(min(max(prob_tidak_pindah / 100.0, 0.0), 1.0))
        with m_col2:
            st.metric("Probabilitas Ingin Pindah Kerja (1)", f"{prob_ingin_pindah:.2f}%")
            st.progress(min(max(prob_ingin_pindah / 100.0, 0.0), 1.0))

        st.caption(
            "⚠️ **Catatan:** Hasil di atas hanyalah **prediksi** dari model machine learning "
            "berdasarkan pola data historis, bukan jaminan atau keputusan mutlak."
        )

# ------------------------------------------------------------------------------
# TAB 2: GRAFIK FITUR PALING BERPENGARUH
# ------------------------------------------------------------------------------
with tab_grafik:
    st.subheader("Fitur Paling Berpengaruh (Feature Importance)")
    st.markdown(
        "Grafik berikut menunjukkan tingkat kontribusi tiap fitur (setelah encoding) "
        "pada model **Tuned Random Forest** dalam memprediksi keinginan pindah kerja."
    )

    df_imp = ambil_feature_importance(model_pipe, top_n=12)

    fig, ax = plt.subplots(figsize=(9, 5))
    df_plot = df_imp.sort_values(by="Importance", ascending=True)
    bars = ax.barh(df_plot["Fitur"], df_plot["Importance"], color="#2b6cb0")
    ax.set_xlabel("Tingkat Kepentingan (Feature Importance)")
    ax.set_title("Top 12 Fitur Paling Berpengaruh dalam Model")
    ax.set_xlim(0, df_plot["Importance"].max() * 1.18)
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    for bar in bars:
        lebar = bar.get_width()
        ax.text(
            lebar + 0.002,
            bar.get_y() + bar.get_height() / 2,
            f"{lebar:.3f}",
            va="center",
            fontsize=9,
        )

    plt.tight_layout()
    st.pyplot(fig)

    st.info(
        "**Catatan Interpretasi:** Nilai *feature importance* menunjukkan seberapa sering "
        "fitur membantu pemisahan keputusan di Random Forest, **bukan** bukti hubungan sebab-akibat."
    )

# ------------------------------------------------------------------------------
# TAB 3: PENJELASAN 21 FITUR
# ------------------------------------------------------------------------------
with tab_fitur:
    st.subheader("Daftar dan Penjelasan 21 Fitur Input")
    st.markdown(
        "Berikut adalah rincian 21 fitur yang digunakan oleh model, sesuai urutan pada data latih:"
    )
    df_penjelasan = pd.DataFrame(
        PENJELASAN_FITUR, columns=["Nama Fitur", "Tipe / Rentang", "Penjelasan"]
    )
    st.dataframe(df_penjelasan, width="stretch", hide_index=True)
