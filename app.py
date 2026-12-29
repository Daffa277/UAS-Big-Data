"""
Dashboard Streamlit - Prediksi Kecepatan Angin Permukaan Laut
di Perairan Kijing, Kalimantan Barat.

Aplikasi hanya menampilkan hasil pengolahan dan evaluasi dari notebook.
Aplikasi tidak melatih model dan tidak mengambil data real-time.

Jalankan:
    pip install streamlit pandas numpy matplotlib
    streamlit run app.py

Letakkan enam file CSV hasil notebook dalam folder yang sama dengan app.py:
    hasil_uji.csv
    tabel_model.csv
    rmse_per_bulan.csv
    error_per_kategori.csv
    area_olah.csv
    metrik_lima_seed_validasi.csv
"""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


# ==============================================================
# 1. KONFIGURASI APLIKASI
# ==============================================================

st.set_page_config(
    page_title="Prediksi Angin Perairan Kijing",
    page_icon="🌬️",
    layout="wide"
)

FOLDER = Path(__file__).resolve().parent

NAMA_MODEL = {
    "persistence": "Persistence",
    "regresi_linear": "Regresi Linear",
    "random_forest": "Random Forest",
    "lstm": "LSTM",
}

NAMA_BULAN = [
    "Jan", "Feb", "Mar", "Apr",
    "Mei", "Jun", "Jul", "Agu",
    "Sep", "Okt", "Nov", "Des"
]

URUTAN_KATEGORI = [
    "<3",
    "3 - <6",
    "6 - <9",
    ">=9"
]

NAMA_KATEGORI = {
    "<3": "Rendah (<3 m/s)",
    "3 - <6": "Sedang (3–<6 m/s)",
    "6 - <9": "Tinggi (6–<9 m/s)",
    ">=9": "Sangat tinggi (≥9 m/s)"
}

NAMA_FILE = {
    "hasil_uji": "hasil_uji.csv",
    "tabel_model": "tabel_model.csv",
    "rmse_bulan": "rmse_per_bulan.csv",
    "kategori": "error_per_kategori.csv",
    "area": "area_olah.csv",
    "seed": "metrik_lima_seed_validasi.csv"
}


# ==============================================================
# 2. MEMUAT DATA CSV
# ==============================================================

@st.cache_data(show_spinner=False)
def muat_data(folder_str):

    folder = Path(folder_str)

    hasil_uji = pd.read_csv(
        folder / NAMA_FILE["hasil_uji"],
        index_col=0,
        parse_dates=True
    )

    area = pd.read_csv(
        folder / NAMA_FILE["area"],
        index_col=0,
        parse_dates=True
    )

    tabel_model = pd.read_csv(
        folder / NAMA_FILE["tabel_model"],
        index_col=0
    )

    rmse_bulan = pd.read_csv(
        folder / NAMA_FILE["rmse_bulan"],
        index_col=0
    )

    kategori = pd.read_csv(
        folder / NAMA_FILE["kategori"]
    )

    seed = pd.read_csv(
        folder / NAMA_FILE["seed"],
        index_col=0
    )

    # Memastikan format waktu
    hasil_uji.index = pd.to_datetime(
        hasil_uji.index,
        errors="coerce"
    )

    area.index = pd.to_datetime(
        area.index,
        errors="coerce"
    )

    hasil_uji = hasil_uji.loc[
        hasil_uji.index.notna()
    ].sort_index()

    area = area.loc[
        area.index.notna()
    ].sort_index()

    # Memastikan nomor bulan berbentuk angka
    rmse_bulan.index = pd.to_numeric(
        rmse_bulan.index,
        errors="coerce"
    )

    rmse_bulan = rmse_bulan.loc[
        rmse_bulan.index.notna()
    ].copy()

    rmse_bulan.index = rmse_bulan.index.astype(int)

    # Memastikan kolom metrik berbentuk numerik
    for kolom in ["n", "RMSE", "MAE", "Bias"]:

        if kolom in kategori.columns:

            kategori[kolom] = pd.to_numeric(
                kategori[kolom],
                errors="coerce"
            )

    for kolom in ["RMSE_validasi", "MAE_validasi"]:

        if kolom in seed.columns:

            seed[kolom] = pd.to_numeric(
                seed[kolom],
                errors="coerce"
            )

    return (
        hasil_uji,
        area,
        tabel_model,
        rmse_bulan,
        kategori,
        seed
    )


# ==============================================================
# 3. FUNGSI EVALUASI MODEL
# ==============================================================

def hitung_metrik(aktual, prediksi):

    aktual = np.asarray(aktual, dtype=float)
    prediksi = np.asarray(prediksi, dtype=float)

    valid = (
        np.isfinite(aktual)
        & np.isfinite(prediksi)
    )

    aktual = aktual[valid]
    prediksi = prediksi[valid]

    if len(aktual) == 0:

        return np.nan, np.nan, np.nan

    galat = prediksi - aktual

    rmse = float(
        np.sqrt(np.mean(galat ** 2))
    )

    mae = float(
        np.mean(np.abs(galat))
    )

    sst = float(
        np.sum((aktual - np.mean(aktual)) ** 2)
    )

    r2 = (
        float(1 - np.sum(galat ** 2) / sst)
        if sst > 0
        else np.nan
    )

    return rmse, mae, r2


# ==============================================================
# 4. PEMERIKSAAN FILE CSV
# ==============================================================

file_hilang = [
    nama
    for nama in NAMA_FILE.values()
    if not (FOLDER / nama).is_file()
]

if file_hilang:

    st.error(
        "Ada file CSV hasil notebook yang belum ditemukan:"
    )

    for nama in file_hilang:

        st.write(f"- `{nama}`")

    st.info(
        "Salin keenam file CSV dari folder hasil notebook "
        "ke folder yang sama dengan app.py, "
        "lalu jalankan kembali aplikasi."
    )

    st.stop()


try:

    (
        hasil_uji,
        area,
        tabel_model,
        rmse_bulan,
        kategori,
        seed
    ) = muat_data(str(FOLDER))

except Exception as exc:

    st.error(
        f"Gagal membaca file hasil notebook: {exc}"
    )

    st.info(
        "Periksa apakah keenam CSV berasal dari "
        "Cell 21 notebook terbaru."
    )

    st.stop()


# Pemeriksaan kolom penting

kolom_hasil_wajib = [
    "aktual",
    *NAMA_MODEL.keys()
]

kolom_hasil_hilang = [
    c for c in kolom_hasil_wajib
    if c not in hasil_uji.columns
]

kolom_area_hilang = [
    c for c in ["ws"]
    if c not in area.columns
]

kolom_seed_hilang = [
    c for c in ["RMSE_validasi", "MAE_validasi"]
    if c not in seed.columns
]

if (
    kolom_hasil_hilang
    or kolom_area_hilang
    or kolom_seed_hilang
):

    st.error(
        "Struktur kolom CSV belum sesuai dengan "
        "hasil notebook terbaru."
    )

    if kolom_hasil_hilang:

        st.write(
            "Kolom yang tidak ada di hasil_uji.csv:",
            kolom_hasil_hilang
        )

    if kolom_area_hilang:

        st.write(
            "Kolom yang tidak ada di area_olah.csv:",
            kolom_area_hilang
        )

    if kolom_seed_hilang:

        st.write(
            "Kolom yang tidak ada di metrik_lima_seed_validasi.csv:",
            kolom_seed_hilang
        )

    st.stop()


# ==============================================================
# 5. JUDUL DASHBOARD
# ==============================================================

st.title(
    "Prediksi Kecepatan Angin Permukaan Laut "
    "di Perairan Kijing"
)

st.caption(
    "Dashboard hasil penelitian berbasis data historis ERA5 "
    "periode 2020–2025. Aplikasi ini menampilkan hasil "
    "eksperimen notebook dan bukan prakiraan real-time."
)

st.divider()


# ==============================================================
# 6. MEMBUAT TAB DASHBOARD
# ==============================================================

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Eksplorasi Data",
        "Prediksi vs Referensi",
        "Perbandingan Model",
        "Tentang Penelitian"
    ]
)


# ==============================================================
# TAB 1 - EKSPLORASI DATA
# ==============================================================

with tab1:

    st.subheader(
        "Karakteristik Kecepatan Angin"
    )

    ws = pd.to_numeric(
        area["ws"],
        errors="coerce"
    ).dropna()

    if ws.empty:

        st.warning(
            "Kolom kecepatan angin tidak memiliki data numerik."
        )

    else:

        # ------------------------------------------------------
        # Ringkasan statistik
        # ------------------------------------------------------

        k1, k2, k3, k4 = st.columns(4)

        k1.metric(
            "Rata-rata",
            f"{ws.mean():.2f} m/s"
        )

        k2.metric(
            "Median",
            f"{ws.median():.2f} m/s"
        )

        k3.metric(
            "Persentil 95",
            f"{ws.quantile(0.95):.2f} m/s"
        )

        k4.metric(
            "Maksimum",
            f"{ws.max():.2f} m/s"
        )

        st.caption(
            f"Jumlah data: {len(ws):,} jam | "
            f"Periode: {ws.index.min():%d %b %Y %H:%M} "
            f"sampai {ws.index.max():%d %b %Y %H:%M} WIB"
        )

        # ------------------------------------------------------
        # Grafik bulanan dan per jam
        # ------------------------------------------------------

        kiri, kanan = st.columns(2)

        with kiri:

            bulanan = (
                ws.groupby(ws.index.month)
                .mean()
                .reindex(range(1, 13))
            )

            fig, ax = plt.subplots(
                figsize=(7, 3.8)
            )

            ax.bar(
                NAMA_BULAN,
                bulanan.values,
                color="steelblue",
                edgecolor="white"
            )

            ax.set_title(
                "Rata-rata Kecepatan Angin per Bulan"
            )

            ax.set_ylabel(
                "Kecepatan angin (m/s)"
            )

            ax.grid(
                axis="y",
                alpha=0.25
            )

            st.pyplot(
                fig,
                use_container_width=True
            )

            plt.close(fig)

        with kanan:

            per_jam = (
                ws.groupby(ws.index.hour)
                .mean()
                .reindex(range(24))
            )

            fig, ax = plt.subplots(
                figsize=(7, 3.8)
            )

            ax.plot(
                per_jam.index,
                per_jam.values,
                marker="o",
                color="darkgreen"
            )

            ax.set_title(
                "Rata-rata Kecepatan Angin per Jam (WIB)"
            )

            ax.set_xlabel("Jam")
            ax.set_ylabel("Kecepatan angin (m/s)")

            ax.set_xticks(
                range(0, 24, 2)
            )

            ax.grid(alpha=0.3)

            st.pyplot(
                fig,
                use_container_width=True
            )

            plt.close(fig)

        # ------------------------------------------------------
        # Grafik distribusi dan harian
        # ------------------------------------------------------

        kiri2, kanan2 = st.columns(2)

        with kiri2:

            fig, ax = plt.subplots(
                figsize=(7, 3.8)
            )

            ax.hist(
                ws,
                bins=40,
                color="darkorange",
                edgecolor="white"
            )

            ax.axvline(
                ws.mean(),
                color="red",
                linestyle="--",
                label=f"Rata-rata {ws.mean():.2f}"
            )

            ax.axvline(
                ws.median(),
                color="blue",
                linestyle="--",
                label=f"Median {ws.median():.2f}"
            )

            ax.set_title(
                "Distribusi Kecepatan Angin"
            )

            ax.set_xlabel(
                "Kecepatan angin (m/s)"
            )

            ax.set_ylabel(
                "Jumlah jam"
            )

            ax.legend()
            ax.grid(axis="y", alpha=0.2)

            st.pyplot(
                fig,
                use_container_width=True
            )

            plt.close(fig)

        with kanan2:

            harian = ws.resample("D").mean()

            fig, ax = plt.subplots(
                figsize=(7, 3.8)
            )

            ax.plot(
                harian.index,
                harian.values,
                lw=0.7
            )

            ax.set_title(
                "Rata-rata Harian (2020–2025)"
            )

            ax.set_xlabel("Tanggal")

            ax.set_ylabel(
                "Kecepatan angin (m/s)"
            )

            ax.grid(alpha=0.25)

            fig.autofmt_xdate()

            st.pyplot(
                fig,
                use_container_width=True
            )

            plt.close(fig)


# ==============================================================
# TAB 2 - PREDIKSI VS DATA REFERENSI
# ==============================================================

with tab2:

    st.subheader(
        "Prediksi 24 Jam ke Depan "
        "Dibandingkan Data Referensi ERA5"
    )

    st.write(
        "Grafik menggunakan data uji tahun 2025. "
        "Sumbu waktu menunjukkan waktu target yang diprediksi, "
        "yaitu 24 jam setelah waktu input. ERA5 merupakan "
        "data reanalisis, sehingga istilah data referensi "
        "digunakan sebagai pengganti pengukuran aktual lapangan."
    )

    # ----------------------------------------------------------
    # Pilihan rentang tanggal
    # ----------------------------------------------------------

    tgl_min = hasil_uji.index.min().date()
    tgl_max = hasil_uji.index.max().date()

    awal_default = max(
        tgl_min,
        pd.Timestamp("2025-02-01").date()
    )

    akhir_default = min(
        tgl_max,
        pd.Timestamp("2025-02-14").date()
    )

    pilih_tgl = st.date_input(
        "Pilih rentang tanggal target",
        value=(awal_default, akhir_default),
        min_value=tgl_min,
        max_value=tgl_max
    )

    # ----------------------------------------------------------
    # Pilihan model
    # ----------------------------------------------------------

    pilih_model = st.multiselect(
        "Pilih model yang ingin ditampilkan",
        options=list(NAMA_MODEL.keys()),
        default=[
            "random_forest",
            "lstm"
        ],
        format_func=lambda key: NAMA_MODEL[key]
    )

    if isinstance(pilih_tgl, (tuple, list)) and len(pilih_tgl) == 2:

        awal, akhir = pilih_tgl

        if awal > akhir:

            st.warning(
                "Tanggal awal tidak boleh melewati tanggal akhir."
            )

        else:

            potongan = hasil_uji.loc[
                str(awal):str(akhir)
            ]

            if potongan.empty:

                st.warning(
                    "Tidak ada data pada rentang tanggal tersebut."
                )

            else:

                # ------------------------------------------------
                # Grafik prediksi
                # ------------------------------------------------

                fig, ax = plt.subplots(
                    figsize=(13, 4.8)
                )

                ax.plot(
                    potongan.index,
                    potongan["aktual"],
                    color="black",
                    lw=2,
                    label="Referensi ERA5"
                )

                for model in pilih_model:

                    ax.plot(
                        potongan.index,
                        potongan[model],
                        lw=1.3,
                        label=NAMA_MODEL[model]
                    )

                # Sumbu x berupa tanggal (format menyesuaikan panjang rentang)
                ax.set_xlabel("Tanggal")

                lokator = mdates.AutoDateLocator()

                ax.xaxis.set_major_locator(lokator)

                ax.xaxis.set_major_formatter(
                    mdates.ConciseDateFormatter(lokator)
                )

                ax.set_ylabel(
                    "Kecepatan angin (m/s)"
                )

                ax.set_title(
                    "Perbandingan Prediksi dan Referensi ERA5"
                )

                ax.legend(ncol=3)
                ax.grid(alpha=0.3)

                st.pyplot(
                    fig,
                    use_container_width=True
                )

                plt.close(fig)

                # ------------------------------------------------
                # Metrik berdasarkan tanggal
                # ------------------------------------------------

                st.markdown(
                    "**Metrik pada Rentang Tanggal Terpilih**"
                )

                baris = []

                for model in pilih_model:

                    rmse, mae, r2 = hitung_metrik(
                        potongan["aktual"],
                        potongan[model]
                    )

                    baris.append({

                        "Model": NAMA_MODEL[model],

                        "RMSE (m/s)": round(rmse, 3),

                        "MAE (m/s)": round(mae, 3),

                        "R²": round(r2, 3)
                        if np.isfinite(r2)
                        else np.nan

                    })

                if baris:

                    tabel_rentang = pd.DataFrame(baris).set_index("Model")

                    # R² pada rentang pendek menyesatkan karena variasi angin kecil
                    if len(potongan) < 24 * 30:

                        tabel_rentang = tabel_rentang.drop(columns="R²")

                        st.caption(
                            "R² tidak ditampilkan untuk rentang kurang dari "
                            "30 hari karena variasi angin pada rentang pendek "
                            "kecil sehingga R² menjadi sangat negatif dan "
                            "menyesatkan. Gunakan RMSE dan MAE, atau lihat R² "
                            "seluruh data uji di tab Perbandingan Model."
                        )

                    st.dataframe(
                        tabel_rentang,
                        use_container_width=True
                    )

                else:

                    st.info(
                        "Pilih minimal satu model untuk menampilkan "
                        "garis prediksi dan metriknya."
                    )

                st.caption(
                    f"Jumlah data pada rentang ini: {len(potongan):,} jam. "
                    "Metrik untuk rentang pendek dapat berubah-ubah; "
                    "evaluasi seluruh tahun 2025 tetap menjadi "
                    "acuan utama perbandingan model."
                )

    else:

        st.info(
            "Pilih tanggal awal dan tanggal akhir "
            "untuk menampilkan grafik."
        )


# ==============================================================
# TAB 3 - PERBANDINGAN MODEL
# ==============================================================

with tab3:

    st.subheader(
        "Kinerja Model pada Data Uji 2025 — Horizon 24 Jam"
    )

    # ----------------------------------------------------------
    # Tabel evaluasi model
    # ----------------------------------------------------------

    st.dataframe(
        tabel_model,
        use_container_width=True
    )

    # ----------------------------------------------------------
    # Model terbaik berdasarkan metrik
    # ----------------------------------------------------------

    kolom_rmse = "RMSE"
    kolom_mae = "MAE"

    kolom_r2 = (
        "R2"
        if "R2" in tabel_model.columns
        else "R²"
    )

    if all(
        c in tabel_model.columns
        for c in [kolom_rmse, kolom_mae, kolom_r2]
    ):

        valid_rmse = pd.to_numeric(
            tabel_model[kolom_rmse],
            errors="coerce"
        )

        valid_mae = pd.to_numeric(
            tabel_model[kolom_mae],
            errors="coerce"
        )

        valid_r2 = pd.to_numeric(
            tabel_model[kolom_r2],
            errors="coerce"
        )

        nama_rmse_terbaik = valid_rmse.idxmin()
        nama_mae_terbaik = valid_mae.idxmin()
        nama_r2_terbaik = valid_r2.idxmax()

        c1, c2, c3 = st.columns(3)

        c1.metric(
            f"RMSE Terendah — {nama_rmse_terbaik}",
            f"{valid_rmse.loc[nama_rmse_terbaik]:.3f} m/s"
        )

        c2.metric(
            f"MAE Terendah — {nama_mae_terbaik}",
            f"{valid_mae.loc[nama_mae_terbaik]:.3f} m/s"
        )

        c3.metric(
            f"R² Tertinggi — {nama_r2_terbaik}",
            f"{valid_r2.loc[nama_r2_terbaik]:.3f}"
        )

        # Penjelasan agar kartu di atas tidak terbaca sebagai "pemenang"
        model_ml = [
            nama for nama in valid_rmse.index
            if str(nama).startswith(
                ("Regresi Linear", "Random Forest", "LSTM")
            )
        ]

        if len(model_ml) >= 2:

            rmse_ml = valid_rmse.loc[model_ml].dropna()

            st.caption(
                "Selisih antarmodel pembelajaran mesin sangat kecil "
                f"(RMSE uji {rmse_ml.min():.3f} sampai "
                f"{rmse_ml.max():.3f} m/s), sehingga ketiganya "
                "dianggap setara."
            )

    st.divider()

    # ==========================================================
    # EKSPERIMEN LSTM LIMA SEED
    # ==========================================================

    st.markdown(
        "### Eksperimen Kestabilan LSTM — Lima Seed"
    )

    st.caption(
        "Lima seed (1–5) dievaluasi pada data validasi tahun 2024, "
        "bukan pada data uji 2025. Hasil ini tidak boleh disebut "
        "sebagai rata-rata performa testing."
    )

    seed_tampil = seed.copy()

    seed_tampil.index.name = "Percobaan"

    st.dataframe(
        seed_tampil.round(3),
        use_container_width=True
    )

    rmse_mean = seed["RMSE_validasi"].mean()
    rmse_std = seed["RMSE_validasi"].std(ddof=0)

    mae_mean = seed["MAE_validasi"].mean()
    mae_std = seed["MAE_validasi"].std(ddof=0)

    s1, s2 = st.columns(2)

    s1.metric(
        "Rata-rata RMSE Validasi",
        f"{rmse_mean:.3f} ± {rmse_std:.3f} m/s"
    )

    s2.metric(
        "Rata-rata MAE Validasi",
        f"{mae_mean:.3f} ± {mae_std:.3f} m/s"
    )

    st.divider()

    # ==========================================================
    # RMSE BERDASARKAN BULAN
    # ==========================================================

    st.markdown(
        "### RMSE per Bulan — Data Uji 2025"
    )

    kolom_bulan = [
        model
        for model in NAMA_MODEL
        if model in rmse_bulan.columns
    ]

    if kolom_bulan:

        rmse_plot = (
            rmse_bulan[kolom_bulan]
            .apply(pd.to_numeric, errors="coerce")
        )

        rmse_plot = rmse_plot.reindex(
            range(1, 13)
        )

        fig, ax = plt.subplots(
            figsize=(13, 4.8)
        )

        lebar = 0.18

        jumlah_model = len(kolom_bulan)

        posisi = np.arange(12)

        for i, model in enumerate(kolom_bulan):

            offset = (
                i - (jumlah_model - 1) / 2
            ) * lebar

            ax.bar(
                posisi + offset,
                rmse_plot[model].values,
                lebar,
                label=NAMA_MODEL[model]
            )

        ax.set_xticks(posisi)

        ax.set_xticklabels(
            NAMA_BULAN
        )

        ax.set_ylabel(
            "RMSE (m/s)"
        )

        ax.set_title(
            "Perbandingan RMSE Setiap Bulan"
        )

        ax.legend(ncol=4)
        ax.grid(axis="y", alpha=0.3)

        st.pyplot(
            fig,
            use_container_width=True
        )

        plt.close(fig)

        # Model terbaik setiap bulan

        tersedia = rmse_plot.dropna(
            how="all"
        )

        if not tersedia.empty:

            ringkasan_bulan = pd.DataFrame({

                "Model terbaik": (
                    tersedia.idxmin(axis=1)
                    .map(NAMA_MODEL)
                ),

                "RMSE terendah (m/s)": (
                    tersedia.min(axis=1).round(3)
                )

            })

            ringkasan_bulan.index.name = "Bulan"

            ringkasan_bulan.index = [
                NAMA_BULAN[int(b) - 1]
                for b in ringkasan_bulan.index
            ]

            st.markdown(
                "**Model dengan RMSE Terendah Setiap Bulan**"
            )

            st.dataframe(
                ringkasan_bulan,
                use_container_width=True
            )

    else:

        st.warning(
            "Kolom model tidak ditemukan pada rmse_per_bulan.csv."
        )

    st.divider()

    # ==========================================================
    # EVALUASI KATEGORI KECEPATAN ANGIN
    # ==========================================================

    st.markdown(
        "### Evaluasi Berdasarkan Kategori Kecepatan Angin Aktual"
    )

    kolom_wajib_kategori = {
        "kategori",
        "model",
        "n",
        "RMSE",
        "MAE",
        "Bias"
    }

    if kolom_wajib_kategori.issubset(kategori.columns):

        pilih_ukuran = st.radio(
            "Pilih ukuran evaluasi",
            ["RMSE", "MAE", "Bias"],
            horizontal=True
        )

        tabel_kat = (
            kategori.pivot(
                index="kategori",
                columns="model",
                values=pilih_ukuran
            )
            .reindex(URUTAN_KATEGORI)
        )

        kolom_kategori_model = [
            model
            for model in NAMA_MODEL
            if model in tabel_kat.columns
        ]

        tabel_kat = (
            tabel_kat[kolom_kategori_model]
            .rename(columns=NAMA_MODEL)
        )

        jumlah = (
            kategori.groupby(
                "kategori",
                observed=False
            )["n"]
            .first()
            .reindex(URUTAN_KATEGORI)
        )

        jumlah.index = [
            NAMA_KATEGORI.get(k, k)
            for k in jumlah.index
        ]

        tabel_kat.index = [
            NAMA_KATEGORI.get(k, k)
            for k in tabel_kat.index
        ]

        tabel_kat.insert(
            0,
            "Jumlah jam",
            jumlah.values
        )

        st.dataframe(
            tabel_kat.round(3),
            use_container_width=True
        )

        st.caption(
            "Bias negatif berarti prediksi cenderung lebih rendah "
            "daripada referensi; bias positif berarti prediksi "
            "cenderung lebih tinggi. Kategori ≥9 m/s hanya memiliki "
            "38 data pada tahun uji 2025, sehingga metriknya "
            "perlu ditafsirkan hati-hati."
        )

    else:

        st.warning(
            "Kolom kategori belum lengkap. Pastikan "
            "error_per_kategori.csv berasal dari Cell 21 terbaru."
        )


# ==============================================================
# TAB 4 - TENTANG PENELITIAN
# ==============================================================

with tab4:

    st.subheader(
        "Tentang Penelitian"
    )

    st.markdown(
        """
**Judul Penelitian**

Prediksi Kecepatan Angin Permukaan Laut di Perairan Kijing,
Kalimantan Barat Menggunakan Random Forest dan LSTM.

**Lokasi Data**

Penelitian menggunakan satu titik grid ERA5 yang dipilih pada
wilayah perairan sekitar Kijing, yaitu 0,5° LU dan 108,75° BT.
Titik grid ini merepresentasikan data reanalisis pada area
sekitarnya, bukan pengukuran tepat di dermaga atau terminal.

**Sumber dan Periode Data**

Data berasal dari ERA5 *hourly time-series data on single levels*
untuk periode 1 Januari 2020 sampai 31 Desember 2025
dengan interval waktu per jam. Waktu sumber dikonversi
dari UTC ke WIB.

**Variabel Penelitian**

Komponen angin 10 meter (u10 dan v10), suhu udara 2 meter,
tekanan permukaan laut, dan suhu permukaan laut.
Kecepatan angin dihitung dari komponen u10 dan v10.

**Metode Penelitian**

Prediksi dilakukan untuk 24 jam ke depan. Model yang dibandingkan
adalah Regresi Linear, Random Forest, dan LSTM, dengan
Persistence dan klimatologi sebagai metode pembanding.

Pembagian data dilakukan secara kronologis:
- 2020–2023 untuk training.
- 2024 untuk validasi.
- 2025 untuk testing.

**Batasan Penelitian**

- Dashboard hanya menampilkan hasil historis dari notebook
  dan tidak terhubung ke data real-time.
- Target prediksi merupakan data reanalisis ERA5,
  bukan pengukuran langsung di lapangan.
- Evaluasi dilakukan pada satu titik grid dan satu tahun data uji (2025).
- Kategori kecepatan angin ≥9 m/s hanya memiliki 38 sampel
  pada data uji, sehingga evaluasinya belum kuat.
- Hasil dashboard bukan pengganti prakiraan cuaca operasional
  atau sistem peringatan dini.
        """
    )

    st.caption(
        "Data, model, dan seluruh metrik pada dashboard berasal "
        "dari file CSV hasil ekspor notebook."
    )


# ==============================================================
# FOOTER
# ==============================================================

st.divider()

st.caption(
    "Dashboard Penelitian | Data Historis ERA5 2020–2025 "
    "| Horizon Prediksi 24 Jam"
)