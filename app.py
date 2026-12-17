import json
import os
import pickle
import sys
from datetime import datetime
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import pandas as pd

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.pdfgen import canvas
    from reportlab.lib.utils import simpleSplit
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False


# ==============================================================================
# 0. RESOLUSI PATH AMAN UNTUK SKRIP PYTHON & EXECUTABLE PYINSTALLER
# ==============================================================================
APP_FOLDER_NAME = "CardioCare"


def get_resource_dir():
    """Folder aset read-only (mis. file .pkl). Aman untuk mode --onedir dan --onefile."""
    if getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(sys.executable)))
    return os.path.dirname(os.path.abspath(__file__))


def get_app_dir():
    """Folder lokasi skrip atau file .exe berada."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def _is_dir_writable(path):
    probe_file = os.path.join(path, ".write_test.tmp")
    try:
        os.makedirs(path, exist_ok=True)
        with open(probe_file, "w", encoding="utf-8") as f:
            f.write("ok")
        os.remove(probe_file)
        return True
    except OSError:
        return False


def get_data_dir():
    """Folder penyimpanan permanen riwayat JSON.
    Menggunakan folder aplikasi jika dapat ditulis (portabel).
    Jika terkunci (mis. di Program Files), beralih ke AppData lokal / home user.
    """
    app_dir = get_app_dir()
    if _is_dir_writable(app_dir):
        return app_dir

    local_appdata = os.environ.get("LOCALAPPDATA")
    if local_appdata:
        fallback = os.path.join(local_appdata, APP_FOLDER_NAME)
    else:
        fallback = os.path.join(os.path.expanduser("~"), f".{APP_FOLDER_NAME.lower()}")
    os.makedirs(fallback, exist_ok=True)
    return fallback


def resolve_pkl_path():
    """Cari file model di folder bundle PyInstaller dulu, lalu di samping .exe/skrip."""
    candidates = [
        os.path.join(RESOURCE_DIR, "random_forest_heart.pkl"),
        os.path.join(APP_DIR, "random_forest_heart.pkl"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return candidates[0]


def tampilkan_error_fatal(judul, pesan):
    """Tampilkan dialog error Tkinter agar tetap terlihat saat di-build dengan --noconsole."""
    try:
        err_root = tk.Tk()
        err_root.withdraw()
        messagebox.showerror(judul, pesan)
        err_root.destroy()
    except Exception:
        pass
    sys.exit(1)


RESOURCE_DIR = get_resource_dir()
APP_DIR = get_app_dir()
DATA_DIR = get_data_dir()
HISTORY_FILE = os.path.join(DATA_DIR, "riwayat_skrining.json")

# Pastikan direktori sumber terdaftar agar modul model terbaca otomatis
for _dir in (RESOURCE_DIR, APP_DIR):
    if _dir not in sys.path:
        sys.path.insert(0, _dir)

import random_forest_model  # noqa: E402, F401


# ==============================================================================
# 1. INISIALISASI MESIN ANALISIS KESEHATAN (DI BALIK LAYAR)
# ==============================================================================
PKL_PATH = resolve_pkl_path()

try:
    with open(PKL_PATH, "rb") as f:
        loaded_bundle = pickle.load(f)
    health_engine = loaded_bundle["model"]
    prep_metadata = loaded_bundle["prep_metadata"]
except FileNotFoundError:
    tampilkan_error_fatal(
        "Berkas Model Tidak Ditemukan",
        f"Berkas sistem tidak ditemukan di:\n{PKL_PATH}\n\n"
        "Pastikan file 'random_forest_heart.pkl' berada satu folder dengan aplikasi "
        "atau ikut disertakan saat build PyInstaller.",
    )
except Exception as e:
    tampilkan_error_fatal(
        "Gagal Memuat Sistem Analisis",
        f"Terjadi kesalahan saat membaca model:\n{e}",
    )


# ==============================================================================
# 1B. PENYIMPANAN RIWAYAT PERMANEN (JSON LOKAL, PENULISAN ATOMIK)
# ==============================================================================
_REQUIRED_HISTORY_KEYS = {"timestamp", "waktu", "nama", "skor", "record"}


def _is_valid_history_entry(entry):
    return (
        isinstance(entry, dict)
        and _REQUIRED_HISTORY_KEYS.issubset(entry.keys())
        and isinstance(entry["record"], dict)
        and isinstance(entry["skor"], (int, float))
    )


def muat_riwayat():
    """Muat riwayat pemeriksaan dari file JSON lokal. Aman jika file belum ada atau rusak."""
    if not os.path.isfile(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            return []
        return [item for item in data if _is_valid_history_entry(item)]
    except (json.JSONDecodeError, OSError):
        # Cadangkan file rusak agar data lama tidak tertimpa diam-diam
        try:
            backup_path = HISTORY_FILE + ".bak"
            if not os.path.exists(backup_path):
                os.replace(HISTORY_FILE, backup_path)
        except OSError:
            pass
        return []


def simpan_riwayat(records):
    """Simpan seluruh riwayat secara atomik ke file JSON lokal."""
    tmp_path = HISTORY_FILE + ".tmp"
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, HISTORY_FILE)
        return True
    except OSError as e:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        messagebox.showwarning(
            "Penyimpanan Riwayat",
            f"Data tampil pada sesi ini, tetapi gagal disimpan permanen ke:\n{HISTORY_FILE}\n\n{e}",
        )
        return False


def format_waktu_tabel(item):
    """Tampilkan tanggal ringkas + jam agar riwayat lintas hari mudah dibaca."""
    ts = item.get("timestamp", "")
    try:
        dt = datetime.strptime(ts, "%d-%m-%Y %H:%M:%S")
        return dt.strftime("%d/%m/%y %H:%M")
    except (ValueError, TypeError):
        return item.get("waktu", "-")


# ==============================================================================
# 2. KAMUS DWIBAHASA (INDONESIA & ENGLISH) & PEMETAAN DATA
# ==============================================================================
MAPS = {
    "id": {
        "sex": {"Laki-laki": "M", "Perempuan": "F"},
        "cp": {
            "Tidak Ada Nyeri Dada": "ASY",
            "Nyeri Dada Tidak Khas": "ATA",
            "Nyeri Dada Non-Jantung (Otot/Lambung)": "NAP",
            "Nyeri Dada Khas Jantung (Tertekan)": "TA",
        },
        "fbs": {"Normal (≤ 120 mg/dL)": 0, "Tinggi (> 120 mg/dL)": 1},
        "ecg": {
            "Normal": "Normal",
            "Kelainan Gelombang ST-T": "ST",
            "Penebalan Otot Bilik Kiri": "LVH",
        },
        "exang": {"Tidak": "N", "Ya, Terasa Nyeri": "Y"},
        "slope": {
            "Menanjak (Optimal)": "Up",
            "Mendatar (Perlu Perhatian)": "Flat",
            "Menurun (Indikasi Gangguan)": "Down",
        },
    },
    "en": {
        "sex": {"Male": "M", "Female": "F"},
        "cp": {
            "No Chest Pain": "ASY",
            "Atypical Chest Pain": "ATA",
            "Non-Cardiac Chest Pain (Muscle/Stomach)": "NAP",
            "Typical Cardiac Chest Pain (Pressure)": "TA",
        },
        "fbs": {"Normal (≤ 120 mg/dL)": 0, "High (> 120 mg/dL)": 1},
        "ecg": {
            "Normal": "Normal",
            "ST-T Wave Abnormality": "ST",
            "Left Ventricular Hypertrophy": "LVH",
        },
        "exang": {"No": "N", "Yes, Pain Occurs": "Y"},
        "slope": {
            "Upsloping (Optimal)": "Up",
            "Flat (Needs Attention)": "Flat",
            "Downsloping (Sign of Strain)": "Down",
        },
    },
}

UI_TEXT = {
    "id": {
        "app_title": "CardioCare — Asisten Skrining & Pemantauan Kesehatan Jantung",
        "brand_sub": "Skrining Kesehatan Jantung",
        "lang_label": "BAHASA / LANGUAGE",
        "menu_screening": "Skrining Kesehatan",
        "menu_history": "Riwayat & Panduan",
        "disc_title": "Catatan Medis",
        "disc_body": "Hasil skrining ini bersifat edukatif sebagai deteksi dini dan tidak menggantikan diagnosis langsung dokter.",
        "p1_title": "Pemeriksaan & Evaluasi Risiko Jantung",
        "p1_sub": "Lengkapi data tanda vital dan hasil pemeriksaan klinis di bawah ini.",
        "btn_reset": "Bersihkan Formulir",
        "sec1": "1. DATA DIRI & KELUHAN GEJALA",
        "sec2": "2. TANDA VITAL & HASIL LABORATORIUM",
        "sec3": "3. REKAM JANTUNG (EKG) & UJI KEBUGARAN",
        "lbl_name": "Nama Lengkap",
        "lbl_age": "Usia (Tahun)",
        "lbl_sex": "Jenis Kelamin",
        "lbl_cp": "Keluhan Nyeri Dada",
        "lbl_exang": "Nyeri Dada Saat Olahraga",
        "lbl_rbp": "Tekanan Darah Istirahat (mmHg)",
        "lbl_chol": "Kolesterol Total (mg/dL)",
        "lbl_fbs": "Kadar Gula Darah Puasa",
        "lbl_ecg": "Hasil EKG Saat Istirahat",
        "lbl_maxhr": "Detak Jantung Maksimal (bpm)",
        "lbl_oldpeak": "Penurunan Segmen ST (mm)",
        "lbl_slope": "Pola Segmen ST Puncak Latihan",
        "btn_check": "Periksa Risiko Jantung",
        "btn_pdf": "Unduh Hasil (PDF)",
        "card_gauge_title": "Indeks Risiko Kardiovaskular",
        "badge_ready": "SIAP MELAKUKAN PEMERIKSAAN",
        "gauge_sub": "Tingkat Estimasi Risiko",
        "gauge_low": "Aman",
        "gauge_mid": "Waspada",
        "gauge_high": "Tinggi",
        "summary_wait": "Isi data kesehatan di samping lalu klik Periksa Risiko Jantung.",
        "v_bp": "TEKANAN DARAH",
        "v_chol": "KOLESTEROL TOTAL",
        "v_fbs": "GULA DARAH PUASA",
        "v_hr": "DETAK JANTUNG MAKS.",
        "v_wait": "Menunggu",
        "note_title": "Catatan Indikator Kesehatan",
        "note_wait": "• Belum ada pemeriksaan yang dijalankan.",
        "advice_title": "Saran Tindak Lanjut",
        "advice_wait": "Saran perawatan dan gaya hidup sehat akan ditampilkan setelah pemeriksaan.",
        # Halaman Riwayat & Panduan
        "p2_title": "Riwayat Pemeriksaan & Panduan Kesehatan",
        "p2_sub": "Catatan hasil pemeriksaan yang tersimpan secara lokal beserta acuan nilai normal indikator jantung.",
        "hist_title": "Daftar Orang Terperiksa",
        "hist_hint": "Pilih baris lalu klik 'Unduh PDF Terpilih' untuk menyimpan ulang laporan 1 lembar.",
        "btn_pdf_hist": "Unduh PDF Terpilih",
        "btn_clear_hist": "Hapus Riwayat",
        "col_time": "Tanggal / Waktu",
        "col_name": "Nama Orang",
        "col_age_sex": "Usia / Gender",
        "col_bp": "Tekanan Darah",
        "col_chol": "Kolesterol",
        "col_score": "Skor Risiko",
        "col_status": "Kategori Risiko",
        "guide_title": "Acuan Nilai Normal Pemeriksaan Kardiovaskular",
        "g1_title": "Tekanan Darah Istirahat",
        "g1_body": "• Optimal: < 120 mmHg\n• Normal Tinggi: 120–139 mmHg\n• Hipertensi: ≥ 140 mmHg",
        "g2_title": "Kolesterol Total",
        "g2_body": "• Optimal: < 200 mg/dL\n• Batas Tinggi: 200–239 mg/dL\n• Tinggi: ≥ 240 mg/dL",
        "g3_title": "Gula Darah Puasa",
        "g3_body": "• Normal: ≤ 120 mg/dL\n• Perlu Evaluasi: > 120 mg/dL\n• Cek HbA1c jika berulang",
        # Dialog & Validasi
        "default_person": "Tanpa Nama",
        "val_title": "Periksa Data Input",
        "val_empty": "Harap isi seluruh kolom angka (Usia, Tekanan Darah, Kolesterol, Detak Jantung Maksimal, dan Penurunan Segmen ST).",
        "val_age": "Usia harus berada di antara 1 hingga 120 tahun.",
        "val_bp": "Tekanan darah harus berada di rentang 40 hingga 260 mmHg.",
        "val_chol": "Kadar kolesterol harus berada di rentang 0 hingga 700 mg/dL.",
        "val_hr": "Detak jantung maksimal harus berada di rentang 50 hingga 230 bpm.",
        "val_format": "Pastikan kolom angka diisi dengan format angka yang benar (gunakan titik untuk desimal).",
        "confirm_clear_title": "Hapus Semua Riwayat",
        "confirm_clear_body": "Seluruh data riwayat pemeriksaan yang tersimpan akan dihapus permanen. Lanjutkan?",
        "hist_select_title": "Pilih Data Riwayat",
        "hist_select_body": "Silakan klik salah satu baris pada tabel riwayat terlebih dahulu.",
        "pdf_no_data_title": "Belum Ada Hasil",
        "pdf_no_data_body": "Silakan lakukan pemeriksaan terlebih dahulu sebelum mengunduh PDF.",
        "pdf_saved_title": "PDF Berhasil Disimpan",
        "pdf_saved_body": "Ringkasan 1 lembar PDF berhasil disimpan ke:\n",
    },
    "en": {
        "app_title": "CardioCare — Heart Health Screening & Monitoring Assistant",
        "brand_sub": "Heart Health Screening",
        "lang_label": "LANGUAGE / BAHASA",
        "menu_screening": "Health Screening",
        "menu_history": "History & Guide",
        "disc_title": "Medical Notice",
        "disc_body": "This screening result is educational for early detection and does not replace a formal medical diagnosis.",
        "p1_title": "Heart Risk Screening & Evaluation",
        "p1_sub": "Complete the vital signs and clinical examination details below.",
        "btn_reset": "Clear Form",
        "sec1": "1. PERSONAL DETAILS & SYMPTOMS",
        "sec2": "2. VITAL SIGNS & LAB RESULTS",
        "sec3": "3. ELECTROCARDIOGRAM (ECG) & EXERCISE TEST",
        "lbl_name": "Full Name",
        "lbl_age": "Age (Years)",
        "lbl_sex": "Sex",
        "lbl_cp": "Chest Pain Complaint",
        "lbl_exang": "Chest Pain During Exercise",
        "lbl_rbp": "Resting Blood Pressure (mmHg)",
        "lbl_chol": "Total Cholesterol (mg/dL)",
        "lbl_fbs": "Fasting Blood Sugar",
        "lbl_ecg": "Resting ECG Result",
        "lbl_maxhr": "Maximum Heart Rate (bpm)",
        "lbl_oldpeak": "ST Segment Depression (mm)",
        "lbl_slope": "Peak Exercise ST Segment Pattern",
        "btn_check": "Check Heart Risk",
        "btn_pdf": "Download Result (PDF)",
        "card_gauge_title": "Cardiovascular Risk Index",
        "badge_ready": "READY FOR SCREENING",
        "gauge_sub": "Estimated Risk Level",
        "gauge_low": "Low",
        "gauge_mid": "Moderate",
        "gauge_high": "High",
        "summary_wait": "Fill in the health details on the left and click Check Heart Risk.",
        "v_bp": "BLOOD PRESSURE",
        "v_chol": "TOTAL CHOLESTEROL",
        "v_fbs": "FASTING SUGAR",
        "v_hr": "MAX HEART RATE",
        "v_wait": "Pending",
        "note_title": "Health Indicator Notes",
        "note_wait": "• No screening has been performed yet.",
        "advice_title": "Recommended Next Steps",
        "advice_wait": "Health care and lifestyle recommendations will appear after screening.",
        # History & Guide Page
        "p2_title": "Examination History & Health Guide",
        "p2_sub": "Locally saved screening records along with normal cardiovascular reference values.",
        "hist_title": "Examined Individuals List",
        "hist_hint": "Select a row and click 'Download Selected PDF' to re-export the 1-page report.",
        "btn_pdf_hist": "Download Selected PDF",
        "btn_clear_hist": "Clear History",
        "col_time": "Date / Time",
        "col_name": "Person Name",
        "col_age_sex": "Age / Sex",
        "col_bp": "Blood Pressure",
        "col_chol": "Cholesterol",
        "col_score": "Risk Score",
        "col_status": "Risk Category",
        "guide_title": "Cardiovascular Normal Reference Values",
        "g1_title": "Resting Blood Pressure",
        "g1_body": "• Optimal: < 120 mmHg\n• Elevated: 120–139 mmHg\n• Hypertension: ≥ 140 mmHg",
        "g2_title": "Total Cholesterol",
        "g2_body": "• Optimal: < 200 mg/dL\n• Borderline High: 200–239 mg/dL\n• High: ≥ 240 mg/dL",
        "g3_title": "Fasting Blood Sugar",
        "g3_body": "• Normal: ≤ 120 mg/dL\n• Needs Evaluation: > 120 mg/dL\n• Check HbA1c if recurring",
        # Dialogs & Validation
        "default_person": "Anonymous",
        "val_title": "Check Input Data",
        "val_empty": "Please fill in all numeric fields (Age, Blood Pressure, Cholesterol, Max Heart Rate, and ST Depression).",
        "val_age": "Age must be between 1 and 120 years.",
        "val_bp": "Blood pressure must be between 40 and 260 mmHg.",
        "val_chol": "Cholesterol must be between 0 and 700 mg/dL.",
        "val_hr": "Maximum heart rate must be between 50 and 230 bpm.",
        "val_format": "Please ensure numeric fields contain valid numbers (use a dot for decimals).",
        "confirm_clear_title": "Clear All History",
        "confirm_clear_body": "All saved screening records will be permanently deleted. Continue?",
        "hist_select_title": "Select History Record",
        "hist_select_body": "Please select a row in the history table first.",
        "pdf_no_data_title": "No Result Yet",
        "pdf_no_data_body": "Please run a screening check first before downloading the PDF.",
        "pdf_saved_title": "PDF Saved Successfully",
        "pdf_saved_body": "Your 1-page PDF summary has been saved to:\n",
    },
}


def get_label_by_code(lang, category, code_value):
    for label, val in MAPS[lang][category].items():
        if val == code_value:
            return label
    return next(iter(MAPS[lang][category].keys()))


def siapkan_data_medis(record_dict):
    df_raw = pd.DataFrame([record_dict])[prep_metadata["raw_feature_names"]].copy()
    for col in prep_metadata["num_cols"]:
        df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce").fillna(prep_metadata["default_values"][col])
    for col in prep_metadata["cat_cols"]:
        df_raw[col] = df_raw[col].fillna(prep_metadata["default_values"][col]).astype(str)
    df_encoded = pd.get_dummies(df_raw, columns=prep_metadata["cat_cols"], dtype=float)
    df_aligned = df_encoded.reindex(columns=prep_metadata["encoded_columns"], fill_value=0.0)
    return df_aligned.values.astype(float)


def hitung_skor_risiko(record_dict):
    X_mat = siapkan_data_medis(record_dict)
    prob = float(health_engine.predict_proba(X_mat)[0][1])
    return prob * 100.0


def evaluasi_kategori_risiko(skor_persen, lang):
    if skor_persen < 35.0:
        return {
            "label": "RISIKO RENDAH" if lang == "id" else "LOW RISK",
            "color": "#059669",
            "bg_soft": "#ECFDF5",
            "ringkasan": (
                "Kondisi kesehatan jantung tergolong baik dan berada pada zona aman."
                if lang == "id"
                else "Heart health profile appears favorable and falls within the low-risk zone."
            ),
            "saran": (
                "Pertahankan pola makan rendah lemak jenuh, olahraga aerobik minimal 150 menit/minggu, "
                "serta lakukan pemeriksaan tekanan darah dan kolesterol secara berkala."
                if lang == "id"
                else "Maintain a diet low in saturated fats, get at least 150 minutes of aerobic exercise weekly, "
                "and schedule routine blood pressure and cholesterol checkups."
            ),
        }
    elif skor_persen < 65.0:
        return {
            "label": "RISIKO SEDANG" if lang == "id" else "MODERATE RISK",
            "color": "#D97706",
            "bg_soft": "#FFFBEB",
            "ringkasan": (
                "Ditemukan beberapa indikator kesehatan jantung yang perlu mendapat perhatian."
                if lang == "id"
                else "Several cardiovascular indicators require attention and preventive care."
            ),
            "saran": (
                "Disarankan memperbaiki pola istirahat, mengurangi asupan garam dan gula, serta "
                "menjadwalkan konsultasi dengan dokter untuk evaluasi kardiovaskular lebih lanjut."
                if lang == "id"
                else "Consider improving sleep quality, reducing salt and sugar intake, and scheduling "
                "a consultation with a physician for further cardiovascular evaluation."
            ),
        }
    else:
        return {
            "label": "RISIKO TINGGI" if lang == "id" else "HIGH RISK",
            "color": "#DC2626",
            "bg_soft": "#FEF2F2",
            "ringkasan": (
                "Profil pemeriksaan menunjukkan indikasi risiko kardiovaskular yang tinggi."
                if lang == "id"
                else "Screening profile indicates an elevated cardiovascular risk pattern."
            ),
            "saran": (
                "Segera lakukan pemeriksaan medis menyeluruh ke dokter spesialis jantung (kardiolog) "
                "untuk mendapatkan penanganan dan evaluasi diagnostik yang tepat."
                if lang == "id"
                else "Seek a comprehensive medical evaluation from a cardiologist promptly "
                "to receive proper diagnostic testing and guidance."
            ),
        }


def evaluasi_biometrik_individu(rec, lang):
    bp = rec["RestingBP"]
    if bp < 120:
        bp_stat = ("Optimal", "#059669", "#ECFDF5")
    elif bp < 140:
        bp_stat = ("Normal Tinggi" if lang == "id" else "Elevated", "#D97706", "#FFFBEB")
    else:
        bp_stat = ("Hipertensi" if lang == "id" else "Hypertension", "#DC2626", "#FEF2F2")

    chol = rec["Cholesterol"]
    if chol == 0:
        chol_stat = ("Belum Diukur" if lang == "id" else "Not Measured", "#475569", "#F1F5F9")
    elif chol < 200:
        chol_stat = ("Optimal", "#059669", "#ECFDF5")
    elif chol < 240:
        chol_stat = ("Batas Tinggi" if lang == "id" else "Borderline High", "#D97706", "#FFFBEB")
    else:
        chol_stat = ("Tinggi" if lang == "id" else "High", "#DC2626", "#FEF2F2")

    if rec["FastingBS"] == 0:
        fbs_stat = ("Normal", "#059669", "#ECFDF5")
    else:
        fbs_stat = ("Tinggi (>120)" if lang == "id" else "High (>120)", "#DC2626", "#FEF2F2")

    target_hr = max(100, 220 - rec["Age"])
    rasio_hr = rec["MaxHR"] / target_hr
    if rasio_hr >= 0.75:
        hr_stat = ("Respons Baik" if lang == "id" else "Good Response", "#059669", "#ECFDF5")
    else:
        hr_stat = ("Cenderung Rendah" if lang == "id" else "Relatively Low", "#D97706", "#FFFBEB")

    no_data_str = "Tidak Ada Data" if lang == "id" else "No Data"
    return {
        "bp": (f"{int(bp)} mmHg", *bp_stat),
        "chol": (no_data_str if chol == 0 else f"{int(chol)} mg/dL", *chol_stat),
        "fbs": ("≤ 120 mg/dL" if rec["FastingBS"] == 0 else "> 120 mg/dL", *fbs_stat),
        "hr": (f"{int(rec['MaxHR'])} bpm", *hr_stat),
    }


def daftar_faktor_perhatian(rec, lang):
    slope_lbl = get_label_by_code(lang, "slope", rec["ST_Slope"])
    catatan = []
    if lang == "id":
        if rec["ST_Slope"] in ("Flat", "Down"):
            catatan.append(f"• Pola segmen ST pada EKG saat latihan terdeteksi {slope_lbl.lower()}.")
        if rec["ChestPainType"] == "ASY":
            catatan.append("• Tidak merasakan keluhan nyeri dada (perlu kewaspadaan terhadap gejala tersembunyi).")
        elif rec["ChestPainType"] == "TA":
            catatan.append("• Mengalami keluhan nyeri dada khas jantung saat beraktivitas atau beristirahat.")
        if rec["ExerciseAngina"] == "Y":
            catatan.append("• Timbul rasa nyeri atau tertekan di dada ketika melakukan aktivitas fisik.")
        if rec["Oldpeak"] >= 1.5:
            catatan.append(f"• Penurunan segmen ST ({rec['Oldpeak']} mm) menunjukkan beban kerja jantung cukup tinggi.")
        if rec["RestingBP"] >= 140:
            catatan.append(f"• Tekanan darah istirahat berada di kategori hipertensi ({int(rec['RestingBP'])} mmHg).")
        if rec["Cholesterol"] >= 240:
            catatan.append(f"• Kadar kolesterol total melebihi batas aman ({int(rec['Cholesterol'])} mg/dL).")
        if rec["FastingBS"] == 1:
            catatan.append("• Kadar gula darah puasa di atas 120 mg/dL.")
        if not catatan:
            catatan.append("• Seluruh indikator klinis utama berada dalam batas wajar dan terkendali.")
    else:
        if rec["ST_Slope"] in ("Flat", "Down"):
            catatan.append(f"• Peak exercise ECG ST segment pattern detected as {slope_lbl.lower()}.")
        if rec["ChestPainType"] == "ASY":
            catatan.append("• No chest pain reported (watch out for silent cardiovascular symptoms).")
        elif rec["ChestPainType"] == "TA":
            catatan.append("• Experiencing typical cardiac chest pain during exertion or rest.")
        if rec["ExerciseAngina"] == "Y":
            catatan.append("• Chest discomfort or pressure triggered during physical exercise.")
        if rec["Oldpeak"] >= 1.5:
            catatan.append(f"• ST segment depression ({rec['Oldpeak']} mm) indicates elevated cardiac strain.")
        if rec["RestingBP"] >= 140:
            catatan.append(f"• Resting blood pressure falls in the hypertension range ({int(rec['RestingBP'])} mmHg).")
        if rec["Cholesterol"] >= 240:
            catatan.append(f"• Total cholesterol exceeds recommended healthy limits ({int(rec['Cholesterol'])} mg/dL).")
        if rec["FastingBS"] == 1:
            catatan.append("• Fasting blood sugar level is above 120 mg/dL.")
        if not catatan:
            catatan.append("• All primary clinical indicators are within normal and well-controlled ranges.")
    return "\n".join(catatan[:4])


# ==============================================================================
# 3. GENERATOR PDF 1 LEMBAR A4 (DWIBAHASA ID / EN)
# ==============================================================================
def buat_pdf_satu_halaman(file_path, payload, lang):
    c = canvas.Canvas(file_path, pagesize=A4)
    page_w, page_h = A4
    margin = 38
    content_w = page_w - 2 * margin

    rec = payload["record"]
    skor = payload["skor"]
    info = evaluasi_kategori_risiko(skor, lang)
    vitals = evaluasi_biometrik_individu(rec, lang)
    catatan = daftar_faktor_perhatian(rec, lang)

    sex_txt = get_label_by_code(lang, "sex", rec["Sex"])
    cp_txt = get_label_by_code(lang, "cp", rec["ChestPainType"])
    fbs_txt = get_label_by_code(lang, "fbs", rec["FastingBS"])
    ecg_txt = get_label_by_code(lang, "ecg", rec["RestingECG"])
    exang_txt = get_label_by_code(lang, "exang", rec["ExerciseAngina"])
    slope_txt = get_label_by_code(lang, "slope", rec["ST_Slope"])

    # --- 1. HEADER BANNER ATAS ---
    header_h = 74
    c.setFillColor(colors.HexColor("#0F172A"))
    c.rect(0, page_h - header_h, page_w, header_h, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 14.5)
    title_pdf = (
        "CardioCare  |  Ringkasan Hasil Skrining Kesehatan Jantung"
        if lang == "id"
        else "CardioCare  |  Heart Health Screening Summary Report"
    )
    c.drawString(margin, page_h - 32, title_pdf)
    c.setFillColor(colors.HexColor("#94A3B8"))
    c.setFont("Helvetica", 9)
    sub_pdf = (
        f"Laporan Evaluasi Dini Kesehatan Kardiovaskular   •   Waktu Pemeriksaan: {payload['timestamp']}"
        if lang == "id"
        else f"Early Cardiovascular Risk Screening Report   •   Examination Time: {payload['timestamp']}"
    )
    c.drawString(margin, page_h - 50, sub_pdf)

    # --- 2. KARTU DATA ORANG & KARTU SKOR RISIKO ---
    top_cards_y = page_h - header_h - 104
    card_h = 90
    gap = 12
    left_w = content_w * 0.48
    right_w = content_w * 0.52 - gap

    c.setFillColor(colors.HexColor("#F8FAFC"))
    c.setStrokeColor(colors.HexColor("#CBD5E1"))
    c.setLineWidth(0.8)
    c.roundRect(margin, top_cards_y, left_w, card_h, 6, fill=1, stroke=1)
    c.setFillColor(colors.HexColor("#64748B"))
    c.setFont("Helvetica-Bold", 8)
    c.drawString(
        margin + 12,
        top_cards_y + card_h - 16,
        "IDENTITAS ORANG YANG DIPERIKSA" if lang == "id" else "EXAMINED INDIVIDUAL DETAILS",
    )
    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont("Helvetica-Bold", 11)
    c.drawString(margin + 12, top_cards_y + card_h - 34, payload["nama"][:30])
    c.setFont("Helvetica", 9)
    c.setFillColor(colors.HexColor("#334155"))
    if lang == "id":
        c.drawString(margin + 12, top_cards_y + card_h - 51, f"Usia                   : {int(rec['Age'])} tahun")
        c.drawString(margin + 12, top_cards_y + card_h - 66, f"Jenis Kelamin    : {sex_txt}")
        c.drawString(margin + 12, top_cards_y + card_h - 81, f"Target Detak Maks : ± {max(100, 220 - int(rec['Age']))} bpm (estimasi usia)")
    else:
        c.drawString(margin + 12, top_cards_y + card_h - 51, f"Age                     : {int(rec['Age'])} years")
        c.drawString(margin + 12, top_cards_y + card_h - 66, f"Sex                     : {sex_txt}")
        c.drawString(margin + 12, top_cards_y + card_h - 81, f"Est. Max Heart Rate : ± {max(100, 220 - int(rec['Age']))} bpm (by age)")

    rx = margin + left_w + gap
    c.setFillColor(colors.HexColor(info["bg_soft"]))
    c.setStrokeColor(colors.HexColor(info["color"]))
    c.setLineWidth(1.2)
    c.roundRect(rx, top_cards_y, right_w, card_h, 6, fill=1, stroke=1)
    c.setFillColor(colors.HexColor("#475569"))
    c.setFont("Helvetica-Bold", 8)
    c.drawString(
        rx + 12,
        top_cards_y + card_h - 16,
        "ESTIMASI INDEKS RISIKO JANTUNG" if lang == "id" else "ESTIMATED HEART RISK INDEX",
    )
    c.setFillColor(colors.HexColor(info["color"]))
    c.setFont("Helvetica-Bold", 21)
    c.drawString(rx + 12, top_cards_y + card_h - 42, f"{skor:.1f}%")
    c.setFont("Helvetica-Bold", 10)
    c.drawString(rx + 88, top_cards_y + card_h - 39, f"•  {info['label']}")
    c.setFillColor(colors.HexColor("#1E293B"))
    c.setFont("Helvetica", 8.5)
    ringkasan_lines = simpleSplit(info["ringkasan"], "Helvetica", 8.5, right_w - 24)
    for idx_l, line in enumerate(ringkasan_lines[:2]):
        c.drawString(rx + 12, top_cards_y + card_h - 59 - (idx_l * 12), line)

    # --- 3. TABEL RINGKASAN PEMERIKSAAN ---
    sec1_y = top_cards_y - 22
    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont("Helvetica-Bold", 10)
    c.drawString(
        margin,
        sec1_y,
        "1. RINGKASAN HASIL PEMERIKSAAN & STATUS INDIKATOR"
        if lang == "id"
        else "1. EXAMINATION SUMMARY & INDICATOR STATUS",
    )
    table_top = sec1_y - 10
    row_h = 20
    col_w1 = content_w * 0.42
    col_w2 = content_w * 0.36
    c.setFillColor(colors.HexColor("#1E293B"))
    c.rect(margin, table_top - row_h, content_w, row_h, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 8.5)
    if lang == "id":
        c.drawString(margin + 10, table_top - 14, "Parameter Pemeriksaan")
        c.drawString(margin + col_w1 + 10, table_top - 14, "Hasil Pemeriksaan")
        c.drawString(margin + col_w1 + col_w2 + 10, table_top - 14, "Status / Acuan")
        baris_tabel = [
            ("Keluhan Nyeri Dada", cp_txt, "Gejala Klinis"),
            ("Nyeri Dada Saat Olahraga", exang_txt, "Respons Aktivitas"),
            ("Tekanan Darah Istirahat", f"{int(rec['RestingBP'])} mmHg", vitals["bp"][1]),
            ("Kolesterol Total", "Tidak Ada Data" if rec["Cholesterol"] == 0 else f"{int(rec['Cholesterol'])} mg/dL", vitals["chol"][1]),
            ("Kadar Gula Darah Puasa", fbs_txt, vitals["fbs"][1]),
            ("Hasil EKG Saat Istirahat", ecg_txt, "Rekam Listrik Jantung"),
            ("Detak Jantung Maksimal", f"{int(rec['MaxHR'])} bpm", vitals["hr"][1]),
            ("Penurunan Segmen ST", f"{rec['Oldpeak']} mm", "Tinggi" if rec["Oldpeak"] >= 1.5 else "Terkendali"),
            ("Pola Segmen ST Puncak Latihan", slope_txt, "Pola Grafik EKG"),
        ]
    else:
        c.drawString(margin + 10, table_top - 14, "Examination Parameter")
        c.drawString(margin + col_w1 + 10, table_top - 14, "Recorded Result")
        c.drawString(margin + col_w1 + col_w2 + 10, table_top - 14, "Status / Reference")
        baris_tabel = [
            ("Chest Pain Complaint", cp_txt, "Clinical Symptom"),
            ("Chest Pain During Exercise", exang_txt, "Exercise Response"),
            ("Resting Blood Pressure", f"{int(rec['RestingBP'])} mmHg", vitals["bp"][1]),
            ("Total Cholesterol", "No Data" if rec["Cholesterol"] == 0 else f"{int(rec['Cholesterol'])} mg/dL", vitals["chol"][1]),
            ("Fasting Blood Sugar", fbs_txt, vitals["fbs"][1]),
            ("Resting ECG Result", ecg_txt, "Heart Electrical Trace"),
            ("Maximum Heart Rate", f"{int(rec['MaxHR'])} bpm", vitals["hr"][1]),
            ("ST Segment Depression", f"{rec['Oldpeak']} mm", "High" if rec["Oldpeak"] >= 1.5 else "Controlled"),
            ("Peak Exercise ST Pattern", slope_txt, "ECG Waveform Pattern"),
        ]

    curr_y = table_top - row_h
    for idx, (param, hasil, status_txt) in enumerate(baris_tabel):
        curr_y -= row_h
        bg_row = "#FFFFFF" if idx % 2 == 0 else "#F8FAFC"
        c.setFillColor(colors.HexColor(bg_row))
        c.setStrokeColor(colors.HexColor("#E2E8F0"))
        c.setLineWidth(0.5)
        c.rect(margin, curr_y, content_w, row_h, fill=1, stroke=1)
        c.setFillColor(colors.HexColor("#334155"))
        c.setFont("Helvetica", 8.5)
        c.drawString(margin + 10, curr_y + 6, param)
        c.setFillColor(colors.HexColor("#0F172A"))
        c.setFont("Helvetica-Bold", 8.5)
        c.drawString(margin + col_w1 + 10, curr_y + 6, hasil)
        if status_txt in ("Hipertensi", "Tinggi", "Tinggi (>120)", "Hypertension", "High", "High (>120)"):
            st_col = "#DC2626"
        elif status_txt in ("Normal Tinggi", "Batas Tinggi", "Cenderung Rendah", "Elevated", "Borderline High", "Relatively Low"):
            st_col = "#D97706"
        elif status_txt in ("Optimal", "Normal", "Respons Baik", "Terkendali", "Good Response", "Controlled"):
            st_col = "#059669"
        else:
            st_col = "#475569"
        c.setFillColor(colors.HexColor(st_col))
        c.setFont("Helvetica-Bold", 8.5)
        c.drawString(margin + col_w1 + col_w2 + 10, curr_y + 6, status_txt)

    # --- 4. CATATAN INDIKATOR KESEHATAN ---
    sec2_y = curr_y - 24
    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont("Helvetica-Bold", 10)
    c.drawString(
        margin,
        sec2_y,
        "2. CATATAN INDIKATOR KESEHATAN YANG PERLU DIPERHATIKAN"
        if lang == "id"
        else "2. KEY HEALTH INDICATOR NOTES",
    )
    note_box_h = 78
    note_box_y = sec2_y - 8 - note_box_h
    c.setFillColor(colors.HexColor("#F8FAFC"))
    c.setStrokeColor(colors.HexColor("#CBD5E1"))
    c.setLineWidth(0.8)
    c.roundRect(margin, note_box_y, content_w, note_box_h, 6, fill=1, stroke=1)
    c.setFillColor(colors.HexColor("#1E293B"))
    c.setFont("Helvetica", 8.5)
    raw_notes = catatan.split("\n")
    text_y = note_box_y + note_box_h - 16
    for item in raw_notes:
        wrapped = simpleSplit(item, "Helvetica", 8.5, content_w - 24)
        for w_line in wrapped:
            if text_y >= note_box_y + 8:
                c.drawString(margin + 12, text_y, w_line)
                text_y -= 13

    # --- 5. SARAN TINDAK LANJUT & ACUAN NILAI NORMAL ---
    sec3_y = note_box_y - 24
    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont("Helvetica-Bold", 10)
    c.drawString(
        margin,
        sec3_y,
        "3. SARAN TINDAK LANJUT & PANDUAN KESEHATAN"
        if lang == "id"
        else "3. RECOMMENDED NEXT STEPS & HEALTH GUIDELINES",
    )
    adv_box_h = 92
    adv_box_y = sec3_y - 8 - adv_box_h
    c.setFillColor(colors.HexColor(info["bg_soft"]))
    c.setStrokeColor(colors.HexColor(info["color"]))
    c.setLineWidth(0.8)
    c.roundRect(margin, adv_box_y, content_w, adv_box_h, 6, fill=1, stroke=1)
    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont("Helvetica-Bold", 8.5)
    c.drawString(
        margin + 12,
        adv_box_y + adv_box_h - 16,
        "Rekomendasi Perawatan:" if lang == "id" else "Care Recommendation:",
    )
    c.setFont("Helvetica", 8.5)
    c.setFillColor(colors.HexColor("#1E293B"))
    saran_lines = simpleSplit(info["saran"], "Helvetica", 8.5, content_w - 24)
    sy = adv_box_y + adv_box_h - 30
    for sl in saran_lines[:3]:
        c.drawString(margin + 12, sy, sl)
        sy -= 13
    c.setFillColor(colors.HexColor("#475569"))
    c.setFont("Helvetica-Bold", 8)
    ref_line = (
        "Acuan Normal:  Tekanan Darah < 120 mmHg   |   Kolesterol Total < 200 mg/dL   |   Gula Darah Puasa ≤ 120 mg/dL"
        if lang == "id"
        else "Normal Reference:  Blood Pressure < 120 mmHg   |   Total Cholesterol < 200 mg/dL   |   Fasting Sugar ≤ 120 mg/dL"
    )
    c.drawString(margin + 12, adv_box_y + 12, ref_line)

    # --- 6. FOOTER & DISCLAIMER MEDIS ---
    footer_line_y = 66
    c.setStrokeColor(colors.HexColor("#CBD5E1"))
    c.setLineWidth(0.6)
    c.line(margin, footer_line_y, page_w - margin, footer_line_y)
    c.setFillColor(colors.HexColor("#64748B"))
    c.setFont("Helvetica", 7.5)
    disc_text = (
        "Catatan Medis: Dokumen ini merupakan ringkasan skrining edukatif untuk deteksi dini dan tidak menggantikan "
        "diagnosis medis resmi. Konsultasikan hasil pemeriksaan ini dengan dokter atau tenaga medis profesional."
        if lang == "id"
        else "Medical Notice: This document is an educational early-detection screening summary and does not replace "
        "a formal medical diagnosis. Please consult a qualified physician regarding these results."
    )
    disc_lines = simpleSplit(disc_text, "Helvetica", 7.5, content_w)
    dy = footer_line_y - 13
    for dl in disc_lines:
        c.drawString(margin, dy, dl)
        dy -= 11
    c.setFont("Helvetica-Bold", 7.5)
    c.drawRightString(
        page_w - margin,
        26,
        "Halaman 1 dari 1  •  CardioCare" if lang == "id" else "Page 1 of 1  •  CardioCare",
    )
    c.showPage()
    c.save()


# ==============================================================================
# 4. KONFIGURASI TEMA MODERN WEB-APP & STATE APLIKASI
# ==============================================================================
BG_MAIN = "#F8FAFC"
BG_SIDEBAR = "#0F172A"
BG_CARD = "#FFFFFF"
BORDER_SOFT = "#E2E8F0"
TEXT_DARK = "#0F172A"
TEXT_SUB = "#64748B"
PRIMARY = "#2563EB"
PRIMARY_HOVER = "#1D4ED8"

root = tk.Tk()
root.geometry("1260x780")
root.minsize(1160, 730)
root.configure(bg=BG_MAIN)
root.update_idletasks()
pos_x = (root.winfo_screenwidth() // 2) - (1260 // 2)
pos_y = max(10, (root.winfo_screenheight() // 2) - (780 // 2))
root.geometry(f"1260x780+{pos_x}+{pos_y}")

style = ttk.Style()
style.theme_use("clam")
style.configure("TCombobox", fieldbackground="#FFFFFF", background="#F1F5F9", padding=6, font=("Segoe UI", 9))
style.configure("TEntry", fieldbackground="#FFFFFF", padding=6, font=("Segoe UI", 9))
style.configure("Treeview", font=("Segoe UI", 9), rowheight=28, background="#FFFFFF", fieldbackground="#FFFFFF")
style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"), background="#F1F5F9", foreground=TEXT_DARK)

# State global aplikasi (riwayat otomatis dimuat dari JSON lokal)
current_lang = "id"
last_report_payload = None
history_records = muat_riwayat()


# ==============================================================================
# 5. STRUKTUR SHELL APLIKASI (SIDEBAR KIRI + WORKSPACE HALAMAN KANAN)
# ==============================================================================
app_shell = tk.Frame(root, bg=BG_MAIN)
app_shell.pack(fill="both", expand=True)

# --- SIDEBAR NAVIGASI ---
sidebar = tk.Frame(app_shell, bg=BG_SIDEBAR, width=245)
sidebar.pack(side="left", fill="y")
sidebar.pack_propagate(False)

brand_box = tk.Frame(sidebar, bg=BG_SIDEBAR, padx=20, pady=22)
brand_box.pack(fill="x")
tk.Label(
    brand_box,
    text="♥  CardioCare",
    font=("Segoe UI", 16, "bold"),
    bg=BG_SIDEBAR,
    fg="#FFFFFF",
).pack(anchor="w")
lbl_brand_sub = tk.Label(
    brand_box,
    text="",
    font=("Segoe UI", 9),
    bg=BG_SIDEBAR,
    fg="#94A3B8",
)
lbl_brand_sub.pack(anchor="w", pady=(2, 0))
tk.Frame(sidebar, bg="#1E293B", height=1).pack(fill="x", padx=16, pady=(0, 14))

nav_buttons = {}


def ganti_halaman(nama_halaman):
    for key, btn in nav_buttons.items():
        if key == nama_halaman:
            btn.config(bg="#2563EB", fg="#FFFFFF")
        else:
            btn.config(bg=BG_SIDEBAR, fg="#CBD5E1")
    for page_key, frame in pages.items():
        if page_key == nama_halaman:
            frame.tkraise()


def buat_menu_sidebar(key):
    btn = tk.Button(
        sidebar,
        text="",
        font=("Segoe UI", 10, "bold"),
        bg=BG_SIDEBAR,
        fg="#CBD5E1",
        activebackground="#1E293B",
        activeforeground="#FFFFFF",
        relief="flat",
        anchor="w",
        padx=18,
        pady=12,
        cursor="hand2",
        command=lambda: ganti_halaman(key),
    )
    btn.pack(fill="x", padx=10, pady=3)
    nav_buttons[key] = btn


buat_menu_sidebar("skrining")
buat_menu_sidebar("riwayat")

# Pengalih Bahasa (ID / EN) di Sidebar
lang_section = tk.Frame(sidebar, bg=BG_SIDEBAR, padx=16, pady=16)
lang_section.pack(fill="x", pady=(14, 0))
lbl_lang_title = tk.Label(lang_section, text="", font=("Segoe UI", 7, "bold"), bg=BG_SIDEBAR, fg="#64748B")
lbl_lang_title.pack(anchor="w", pady=(0, 6))
lang_pill_box = tk.Frame(lang_section, bg="#1E293B", padx=3, pady=3)
lang_pill_box.pack(fill="x")
lang_pill_box.columnconfigure(0, weight=1)
lang_pill_box.columnconfigure(1, weight=1)

btn_lang_id = tk.Button(
    lang_pill_box,
    text="🇮🇩  Indonesia",
    font=("Segoe UI", 8, "bold"),
    relief="flat",
    cursor="hand2",
    pady=6,
    command=lambda: ubah_bahasa("id"),
)
btn_lang_id.grid(row=0, column=0, sticky="ew", padx=(0, 2))
btn_lang_en = tk.Button(
    lang_pill_box,
    text="🇬🇧  English",
    font=("Segoe UI", 8, "bold"),
    relief="flat",
    cursor="hand2",
    pady=6,
    command=lambda: ubah_bahasa("en"),
)
btn_lang_en.grid(row=0, column=1, sticky="ew", padx=(2, 0))

# Disclaimer Medis di Bagian Bawah Sidebar
disc_box = tk.Frame(sidebar, bg="#1E293B", padx=14, pady=12)
disc_box.pack(side="bottom", fill="x", padx=14, pady=16)
lbl_disc_title = tk.Label(disc_box, text="", font=("Segoe UI", 8, "bold"), bg="#1E293B", fg="#F8FAFC")
lbl_disc_title.pack(anchor="w")
lbl_disc_body = tk.Label(
    disc_box,
    text="",
    font=("Segoe UI", 8),
    bg="#1E293B",
    fg="#94A3B8",
    wraplength=188,
    justify="left",
)
lbl_disc_body.pack(anchor="w", pady=(4, 0))

# --- WORKSPACE UTAMA ---
workspace = tk.Frame(app_shell, bg=BG_MAIN)
workspace.pack(side="right", fill="both", expand=True)
workspace.rowconfigure(0, weight=1)
workspace.columnconfigure(0, weight=1)

pages = {}
for p_name in ("skrining", "riwayat"):
    f = tk.Frame(workspace, bg=BG_MAIN, padx=24, pady=18)
    f.grid(row=0, column=0, sticky="nsew")
    pages[p_name] = f


# ==============================================================================
# HALAMAN 1: SKRINING KESEHATAN JANTUNG
# ==============================================================================
page_skrining = pages["skrining"]
top1 = tk.Frame(page_skrining, bg=BG_MAIN)
top1.pack(fill="x", pady=(0, 14))
title_box1 = tk.Frame(top1, bg=BG_MAIN)
title_box1.pack(side="left")
lbl_p1_title = tk.Label(title_box1, text="", font=("Segoe UI", 16, "bold"), bg=BG_MAIN, fg=TEXT_DARK)
lbl_p1_title.pack(anchor="w")
lbl_p1_sub = tk.Label(title_box1, text="", font=("Segoe UI", 9), bg=BG_MAIN, fg=TEXT_SUB)
lbl_p1_sub.pack(anchor="w")

btn_reset_form = tk.Button(
    top1,
    text="",
    font=("Segoe UI", 9, "bold"),
    bg="#E2E8F0",
    fg=TEXT_DARK,
    relief="flat",
    cursor="hand2",
    padx=14,
    pady=6,
)
btn_reset_form.pack(side="right", pady=4)

content1 = tk.Frame(page_skrining, bg=BG_MAIN)
content1.pack(fill="both", expand=True)
content1.columnconfigure(0, weight=13)
content1.columnconfigure(1, weight=11)
content1.rowconfigure(0, weight=1)

# --- KOLOM KIRI: FORMULIR DATA ---
form_card = tk.Frame(content1, bg=BG_CARD, highlightbackground=BORDER_SOFT, highlightthickness=1, padx=20, pady=16)
form_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))


def buat_judul_grup(parent):
    bar = tk.Frame(parent, bg="#F1F5F9", padx=10, pady=5)
    bar.pack(fill="x", pady=(8, 6))
    lbl = tk.Label(bar, text="", font=("Segoe UI", 9, "bold"), bg="#F1F5F9", fg="#1E3A8A")
    lbl.pack(anchor="w")
    return lbl


def buat_grid_form(parent):
    g = tk.Frame(parent, bg=BG_CARD)
    g.pack(fill="x")
    g.columnconfigure(0, weight=1)
    g.columnconfigure(1, weight=1)
    return g


def pasang_input(grid, row, col, widget):
    px = (0, 10) if col == 0 else (10, 0)
    lbl = tk.Label(grid, text="", font=("Segoe UI", 8, "bold"), bg=BG_CARD, fg=TEXT_SUB)
    lbl.grid(row=row * 2, column=col, sticky="w", padx=px, pady=(4, 2))
    widget.grid(row=row * 2 + 1, column=col, sticky="ew", padx=px, pady=(0, 4))
    return lbl


lbl_sec1 = buat_judul_grup(form_card)
fg1 = buat_grid_form(form_card)
entry_nama = ttk.Entry(fg1)
entry_age = ttk.Entry(fg1)
combo_sex = ttk.Combobox(fg1, state="readonly")
combo_cp = ttk.Combobox(fg1, state="readonly")
combo_exang = ttk.Combobox(fg1, state="readonly")
lbl_f_name = pasang_input(fg1, 0, 0, entry_nama)
lbl_f_age = pasang_input(fg1, 0, 1, entry_age)
lbl_f_sex = pasang_input(fg1, 1, 0, combo_sex)
lbl_f_cp = pasang_input(fg1, 1, 1, combo_cp)
lbl_f_exang = pasang_input(fg1, 2, 0, combo_exang)

lbl_sec2 = buat_judul_grup(form_card)
fg2 = buat_grid_form(form_card)
entry_rbp = ttk.Entry(fg2)
entry_chol = ttk.Entry(fg2)
combo_fbs = ttk.Combobox(fg2, state="readonly")
lbl_f_rbp = pasang_input(fg2, 0, 0, entry_rbp)
lbl_f_chol = pasang_input(fg2, 0, 1, entry_chol)
lbl_f_fbs = pasang_input(fg2, 1, 0, combo_fbs)

lbl_sec3 = buat_judul_grup(form_card)
fg3 = buat_grid_form(form_card)
combo_ecg = ttk.Combobox(fg3, state="readonly")
entry_maxhr = ttk.Entry(fg3)
entry_oldpeak = ttk.Entry(fg3)
combo_slope = ttk.Combobox(fg3, state="readonly")
lbl_f_ecg = pasang_input(fg3, 0, 0, combo_ecg)
lbl_f_maxhr = pasang_input(fg3, 0, 1, entry_maxhr)
lbl_f_oldpeak = pasang_input(fg3, 1, 0, entry_oldpeak)
lbl_f_slope = pasang_input(fg3, 1, 1, combo_slope)

# Tombol Utama di Bawah Form
btn_row = tk.Frame(form_card, bg=BG_CARD)
btn_row.pack(fill="x", pady=(18, 0))
btn_cek = tk.Button(
    btn_row,
    text="",
    font=("Segoe UI", 10, "bold"),
    bg=PRIMARY,
    fg="#FFFFFF",
    activebackground=PRIMARY_HOVER,
    activeforeground="#FFFFFF",
    relief="flat",
    cursor="hand2",
    pady=10,
)
btn_cek.pack(side="left", fill="x", expand=True, padx=(0, 8))
btn_unduh = tk.Button(
    btn_row,
    text="",
    font=("Segoe UI", 9, "bold"),
    bg="#F1F5F9",
    fg=TEXT_DARK,
    relief="flat",
    cursor="hand2",
    padx=14,
    pady=10,
)
btn_unduh.pack(side="right")

# --- KOLOM KANAN: RINGKASAN SKOR & BIOMETRIK ---
result_col = tk.Frame(content1, bg=BG_MAIN)
result_col.grid(row=0, column=1, sticky="nsew", padx=(12, 0))

score_card = tk.Frame(result_col, bg=BG_CARD, highlightbackground=BORDER_SOFT, highlightthickness=1, padx=20, pady=16)
score_card.pack(fill="x", pady=(0, 12))
lbl_gauge_title = tk.Label(score_card, text="", font=("Segoe UI", 11, "bold"), bg=BG_CARD, fg=TEXT_DARK)
lbl_gauge_title.pack(anchor="w")
canvas_gauge = tk.Canvas(score_card, width=320, height=155, bg=BG_CARD, highlightthickness=0)
canvas_gauge.pack(pady=(6, 4))
badge_risiko = tk.Label(
    score_card,
    text="",
    font=("Segoe UI", 10, "bold"),
    bg="#F1F5F9",
    fg=TEXT_SUB,
    padx=16,
    pady=5,
)
badge_risiko.pack(pady=(0, 6))
lbl_ringkasan_skor = tk.Label(
    score_card,
    text="",
    font=("Segoe UI", 9),
    bg=BG_CARD,
    fg=TEXT_SUB,
    wraplength=420,
    justify="center",
)
lbl_ringkasan_skor.pack()


def gambar_gauge_modern(persen, warna="#94A3B8"):
    t = UI_TEXT[current_lang]
    canvas_gauge.delete("all")
    x0, y0, x1, y1 = 45, 16, 275, 246
    canvas_gauge.create_arc(x0, y0, x1, y1, start=180, extent=-180, style="arc", width=22, outline="#E2E8F0")
    if persen > 0:
        sweep = -(persen / 100.0) * 180.0
        canvas_gauge.create_arc(x0, y0, x1, y1, start=180, extent=sweep, style="arc", width=22, outline=warna)
    canvas_gauge.create_text(160, 100, text=f"{persen:.1f}%", font=("Segoe UI", 24, "bold"), fill=TEXT_DARK)
    canvas_gauge.create_text(160, 128, text=t["gauge_sub"], font=("Segoe UI", 8), fill=TEXT_SUB)
    canvas_gauge.create_text(42, 144, text=t["gauge_low"], font=("Segoe UI", 8, "bold"), fill="#059669")
    canvas_gauge.create_text(160, 8, text=t["gauge_mid"], font=("Segoe UI", 8, "bold"), fill="#D97706")
    canvas_gauge.create_text(278, 144, text=t["gauge_high"], font=("Segoe UI", 8, "bold"), fill="#DC2626")


vital_grid = tk.Frame(result_col, bg=BG_MAIN)
vital_grid.pack(fill="x", pady=(0, 12))
vital_grid.columnconfigure(0, weight=1)
vital_grid.columnconfigure(1, weight=1)
vital_widgets = {}


def buat_kartu_vital(row, col, key):
    px = (0, 6) if col == 0 else (6, 0)
    py = (0, 6) if row == 0 else (6, 0)
    card = tk.Frame(vital_grid, bg=BG_CARD, highlightbackground=BORDER_SOFT, highlightthickness=1, padx=14, pady=10)
    card.grid(row=row, column=col, sticky="ew", padx=px, pady=py)
    lbl_title = tk.Label(card, text="", font=("Segoe UI", 8, "bold"), bg=BG_CARD, fg=TEXT_SUB)
    lbl_title.pack(anchor="w")
    row_val = tk.Frame(card, bg=BG_CARD)
    row_val.pack(fill="x", pady=(4, 0))
    lbl_val = tk.Label(row_val, text="-", font=("Segoe UI", 11, "bold"), bg=BG_CARD, fg=TEXT_DARK)
    lbl_val.pack(side="left")
    lbl_pill = tk.Label(row_val, text="", font=("Segoe UI", 7, "bold"), bg="#F1F5F9", fg=TEXT_SUB, padx=8, pady=2)
    lbl_pill.pack(side="right")
    vital_widgets[key] = (lbl_title, lbl_val, lbl_pill)


buat_kartu_vital(0, 0, "bp")
buat_kartu_vital(0, 1, "chol")
buat_kartu_vital(1, 0, "fbs")
buat_kartu_vital(1, 1, "hr")

advice_card = tk.Frame(result_col, bg=BG_CARD, highlightbackground=BORDER_SOFT, highlightthickness=1, padx=18, pady=14)
advice_card.pack(fill="both", expand=True)
lbl_note_title = tk.Label(advice_card, text="", font=("Segoe UI", 10, "bold"), bg=BG_CARD, fg=TEXT_DARK)
lbl_note_title.pack(anchor="w")
lbl_catatan = tk.Label(
    advice_card,
    text="",
    font=("Segoe UI", 8),
    bg=BG_CARD,
    fg=TEXT_SUB,
    justify="left",
    anchor="w",
    wraplength=420,
)
lbl_catatan.pack(fill="x", pady=(4, 10))
rekom_box = tk.Frame(advice_card, bg="#F8FAFC", padx=12, pady=10, highlightbackground=BORDER_SOFT, highlightthickness=1)
rekom_box.pack(fill="x")
lbl_advice_title = tk.Label(rekom_box, text="", font=("Segoe UI", 8, "bold"), bg="#F8FAFC", fg=TEXT_DARK)
lbl_advice_title.pack(anchor="w")
lbl_rekom = tk.Label(
    rekom_box,
    text="",
    font=("Segoe UI", 8),
    bg="#F8FAFC",
    fg=TEXT_SUB,
    justify="left",
    anchor="w",
    wraplength=400,
)
lbl_rekom.pack(fill="x", pady=(2, 0))


# ==============================================================================
# HALAMAN 2: RIWAYAT PEMERIKSAAN & PANDUAN STANDAR KESEHATAN
# ==============================================================================
page_riwayat = pages["riwayat"]
lbl_p2_title = tk.Label(page_riwayat, text="", font=("Segoe UI", 16, "bold"), bg=BG_MAIN, fg=TEXT_DARK)
lbl_p2_title.pack(anchor="w")
lbl_p2_sub = tk.Label(page_riwayat, text="", font=("Segoe UI", 9), bg=BG_MAIN, fg=TEXT_SUB)
lbl_p2_sub.pack(anchor="w", pady=(0, 14))

hist_card = tk.Frame(page_riwayat, bg=BG_CARD, highlightbackground=BORDER_SOFT, highlightthickness=1, padx=18, pady=14)
hist_card.pack(fill="both", expand=True, pady=(0, 14))

# Header Kartu Riwayat
hist_top_bar = tk.Frame(hist_card, bg=BG_CARD)
hist_top_bar.pack(fill="x", pady=(0, 10))
hist_title_col = tk.Frame(hist_top_bar, bg=BG_CARD)
hist_title_col.pack(side="left")
lbl_hist_title = tk.Label(hist_title_col, text="", font=("Segoe UI", 11, "bold"), bg=BG_CARD, fg=TEXT_DARK)
lbl_hist_title.pack(anchor="w")
lbl_hist_hint = tk.Label(hist_title_col, text="", font=("Segoe UI", 8), bg=BG_CARD, fg=TEXT_SUB)
lbl_hist_hint.pack(anchor="w")

hist_actions_box = tk.Frame(hist_top_bar, bg=BG_CARD)
hist_actions_box.pack(side="right")
btn_pdf_hist = tk.Button(
    hist_actions_box,
    text="",
    font=("Segoe UI", 8, "bold"),
    bg="#DBEAFE",
    fg="#1E40AF",
    relief="flat",
    cursor="hand2",
    padx=12,
    pady=6,
)
btn_pdf_hist.pack(side="left", padx=4)
btn_clear_hist = tk.Button(
    hist_actions_box,
    text="",
    font=("Segoe UI", 8, "bold"),
    bg="#FEE2E2",
    fg="#991B1B",
    relief="flat",
    cursor="hand2",
    padx=12,
    pady=6,
)
btn_clear_hist.pack(side="left", padx=4)

# Tabel Riwayat dengan Scrollbar
table_wrap = tk.Frame(hist_card, bg=BG_CARD)
table_wrap.pack(fill="both", expand=True)
cols_h = ("waktu", "nama", "usia_jk", "td", "kol", "skor", "status")
tree_riwayat = ttk.Treeview(table_wrap, columns=cols_h, show="headings", height=8)
col_widths = {
    "waktu": 120,
    "nama": 180,
    "usia_jk": 135,
    "td": 120,
    "kol": 120,
    "skor": 105,
    "status": 145,
}
for col_id, lebar in col_widths.items():
    tree_riwayat.column(col_id, width=lebar, anchor="center" if col_id != "nama" else "w")
scroll_y = ttk.Scrollbar(table_wrap, orient="vertical", command=tree_riwayat.yview)
tree_riwayat.configure(yscrollcommand=scroll_y.set)
tree_riwayat.pack(side="left", fill="both", expand=True)
scroll_y.pack(side="right", fill="y")

# Panduan Acuan Nilai Medis
guide_card = tk.Frame(page_riwayat, bg=BG_CARD, highlightbackground=BORDER_SOFT, highlightthickness=1, padx=18, pady=14)
guide_card.pack(fill="x")
lbl_guide_title = tk.Label(guide_card, text="", font=("Segoe UI", 10, "bold"), bg=BG_CARD, fg=TEXT_DARK)
lbl_guide_title.pack(anchor="w", pady=(0, 8))
g_cols = tk.Frame(guide_card, bg=BG_CARD)
g_cols.pack(fill="x")
for i in range(3):
    g_cols.columnconfigure(i, weight=1)
guide_cards_widgets = []
for col_idx in range(3):
    box = tk.Frame(g_cols, bg="#F8FAFC", padx=12, pady=10, highlightbackground=BORDER_SOFT, highlightthickness=1)
    box.grid(row=0, column=col_idx, sticky="ew", padx=4)
    gt = tk.Label(box, text="", font=("Segoe UI", 9, "bold"), bg="#F8FAFC", fg=PRIMARY)
    gt.pack(anchor="w")
    gb = tk.Label(box, text="", font=("Segoe UI", 8), bg="#F8FAFC", fg=TEXT_SUB, justify="left")
    gb.pack(anchor="w", pady=(3, 0))
    guide_cards_widgets.append((gt, gb))


# ==============================================================================
# 6. LOGIKA RENDER HASIL, RIWAYAT, DWIBAHASA & EKSPOR PDF 1 LEMBAR
# ==============================================================================
def refresh_history_table():
    for item in tree_riwayat.get_children():
        tree_riwayat.delete(item)
    yr_unit = "th" if current_lang == "id" else "yr"
    no_data = "Tidak Ada Data" if current_lang == "id" else "No Data"
    # Tampilkan urutan terbaru di paling atas dengan iid = indeks list asli
    for idx in range(len(history_records) - 1, -1, -1):
        item = history_records[idx]
        rec = item["record"]
        sex_lbl = get_label_by_code(current_lang, "sex", rec["Sex"])
        info = evaluasi_kategori_risiko(item["skor"], current_lang)
        chol_str = no_data if rec["Cholesterol"] == 0 else f"{int(rec['Cholesterol'])} mg/dL"
        tree_riwayat.insert(
            "",
            tk.END,
            iid=str(idx),
            values=(
                format_waktu_tabel(item),
                item["nama"],
                f"{int(rec['Age'])} {yr_unit} / {sex_lbl}",
                f"{int(rec['RestingBP'])} mmHg",
                chol_str,
                f"{item['skor']:.1f}%",
                info["label"],
            ),
        )


def hapus_semua_riwayat():
    t = UI_TEXT[current_lang]
    if not history_records:
        return
    if messagebox.askyesno(t["confirm_clear_title"], t["confirm_clear_body"]):
        history_records.clear()
        simpan_riwayat(history_records)
        refresh_history_table()


def simpan_pdf_dari_payload(payload):
    t = UI_TEXT[current_lang]
    if not REPORTLAB_AVAILABLE:
        messagebox.showerror(
            "Library PDF",
            "Install library reportlab terlebih dahulu:\n\npip install reportlab",
        )
        return
    nama_bersih = "".join(ch if ch.isalnum() or ch in (" ", "_", "-") else "" for ch in payload["nama"]).strip()
    prefix = "Hasil_Skrining" if current_lang == "id" else "Heart_Screening_Report"
    nama_file_default = f"{prefix}_{nama_bersih.replace(' ', '_') or 'Report'}_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf"
    path = filedialog.asksaveasfilename(
        defaultextension=".pdf",
        filetypes=[("PDF Document", "*.pdf")],
        initialfile=nama_file_default,
        title=t["btn_pdf"],
    )
    if path:
        try:
            buat_pdf_satu_halaman(path, payload, current_lang)
            messagebox.showinfo(t["pdf_saved_title"], f"{t['pdf_saved_body']}{path}")
        except Exception as e:
            messagebox.showerror("Error", str(e))


def unduh_pdf_riwayat_terpilih(_event=None):
    t = UI_TEXT[current_lang]
    selected = tree_riwayat.selection()
    if not selected:
        messagebox.showinfo(t["hist_select_title"], t["hist_select_body"])
        return
    idx = int(selected[0])
    if 0 <= idx < len(history_records):
        simpan_pdf_dari_payload(history_records[idx])


tree_riwayat.bind("<Double-1>", unduh_pdf_riwayat_terpilih)
btn_pdf_hist.config(command=unduh_pdf_riwayat_terpilih)
btn_clear_hist.config(command=hapus_semua_riwayat)


def render_hasil_aktif():
    t = UI_TEXT[current_lang]
    if last_report_payload is None:
        gambar_gauge_modern(0.0, "#94A3B8")
        badge_risiko.config(text=t["badge_ready"], bg="#F1F5F9", fg=TEXT_SUB)
        lbl_ringkasan_skor.config(text=t["summary_wait"], fg=TEXT_SUB)
        for _k, (_lbl_t, lbl_v, lbl_p) in vital_widgets.items():
            lbl_v.config(text="-")
            lbl_p.config(text=t["v_wait"], fg=TEXT_SUB, bg="#F1F5F9")
        lbl_catatan.config(text=t["note_wait"], fg=TEXT_SUB)
        rekom_box.config(bg="#F8FAFC")
        lbl_rekom.config(text=t["advice_wait"], bg="#F8FAFC", fg=TEXT_SUB)
        return
    rec = last_report_payload["record"]
    skor = last_report_payload["skor"]
    info = evaluasi_kategori_risiko(skor, current_lang)
    vitals = evaluasi_biometrik_individu(rec, current_lang)
    catatan = daftar_faktor_perhatian(rec, current_lang)
    gambar_gauge_modern(skor, info["color"])
    badge_risiko.config(text=f"{info['label']}  •  {skor:.1f}%", bg=info["bg_soft"], fg=info["color"])
    lbl_ringkasan_skor.config(text=info["ringkasan"], fg=TEXT_DARK)
    for k, (nilai_str, status_str, fg_p, bg_p) in vitals.items():
        _, lbl_v, lbl_p = vital_widgets[k]
        lbl_v.config(text=nilai_str)
        lbl_p.config(text=status_str, fg=fg_p, bg=bg_p)
    lbl_catatan.config(text=catatan, fg=TEXT_DARK)
    rekom_box.config(bg=info["bg_soft"])
    lbl_rekom.config(text=info["saran"], bg=info["bg_soft"], fg=TEXT_DARK)


def jalankan_pemeriksaan():
    global last_report_payload
    t = UI_TEXT[current_lang]
    m = MAPS[current_lang]
    raw_age = entry_age.get().strip()
    raw_rbp = entry_rbp.get().strip()
    raw_chol = entry_chol.get().strip()
    raw_maxhr = entry_maxhr.get().strip()
    raw_oldpeak = entry_oldpeak.get().strip()
    if not all([raw_age, raw_rbp, raw_chol, raw_maxhr, raw_oldpeak]):
        messagebox.showwarning(t["val_title"], t["val_empty"])
        return
    try:
        nama = entry_nama.get().strip() or t["default_person"]
        age = float(raw_age)
        rbp = float(raw_rbp)
        chol = float(raw_chol)
        maxhr = float(raw_maxhr)
        oldpeak = float(raw_oldpeak)
        if not (1 <= age <= 120):
            messagebox.showwarning(t["val_title"], t["val_age"])
            return
        if not (40 <= rbp <= 260):
            messagebox.showwarning(t["val_title"], t["val_bp"])
            return
        if not (0 <= chol <= 700):
            messagebox.showwarning(t["val_title"], t["val_chol"])
            return
        if not (50 <= maxhr <= 230):
            messagebox.showwarning(t["val_title"], t["val_hr"])
            return
        record = {
            "Age": age,
            "Sex": m["sex"][combo_sex.get()],
            "ChestPainType": m["cp"][combo_cp.get()],
            "RestingBP": rbp,
            "Cholesterol": chol,
            "FastingBS": m["fbs"][combo_fbs.get()],
            "RestingECG": m["ecg"][combo_ecg.get()],
            "MaxHR": maxhr,
            "ExerciseAngina": m["exang"][combo_exang.get()],
            "Oldpeak": oldpeak,
            "ST_Slope": m["slope"][combo_slope.get()],
        }
        skor = hitung_skor_risiko(record)
        now = datetime.now()
        payload = {
            "timestamp": now.strftime("%d-%m-%Y %H:%M:%S"),
            "waktu": now.strftime("%H:%M:%S"),
            "nama": nama,
            "skor": skor,
            "record": record,
        }
        last_report_payload = payload
        history_records.append(payload)
        simpan_riwayat(history_records)
        render_hasil_aktif()
        refresh_history_table()
    except ValueError:
        messagebox.showerror(t["val_title"], t["val_format"])


def bersihkan_formulir():
    global last_report_payload
    m = MAPS[current_lang]
    entry_nama.delete(0, tk.END)
    entry_age.delete(0, tk.END)
    entry_rbp.delete(0, tk.END)
    entry_chol.delete(0, tk.END)
    entry_maxhr.delete(0, tk.END)
    entry_oldpeak.delete(0, tk.END)
    combo_sex.set(next(iter(m["sex"].keys())))
    combo_cp.set(next(iter(m["cp"].keys())))
    combo_fbs.set(next(iter(m["fbs"].keys())))
    combo_ecg.set(next(iter(m["ecg"].keys())))
    combo_exang.set(next(iter(m["exang"].keys())))
    combo_slope.set(next(iter(m["slope"].keys())))
    last_report_payload = None
    render_hasil_aktif()


def unduh_hasil_pdf():
    t = UI_TEXT[current_lang]
    if last_report_payload is None:
        messagebox.showinfo(t["pdf_no_data_title"], t["pdf_no_data_body"])
        return
    simpan_pdf_dari_payload(last_report_payload)


def ubah_bahasa(target_lang):
    global current_lang
    prev_lang = current_lang
    saved_codes = {}
    if prev_lang in MAPS and combo_sex.get() in MAPS[prev_lang]["sex"]:
        saved_codes["sex"] = MAPS[prev_lang]["sex"][combo_sex.get()]
        saved_codes["cp"] = MAPS[prev_lang]["cp"][combo_cp.get()]
        saved_codes["fbs"] = MAPS[prev_lang]["fbs"][combo_fbs.get()]
        saved_codes["ecg"] = MAPS[prev_lang]["ecg"][combo_ecg.get()]
        saved_codes["exang"] = MAPS[prev_lang]["exang"][combo_exang.get()]
        saved_codes["slope"] = MAPS[prev_lang]["slope"][combo_slope.get()]

    current_lang = target_lang
    t = UI_TEXT[current_lang]
    m = MAPS[current_lang]

    root.title(t["app_title"])
    lbl_brand_sub.config(text=t["brand_sub"])
    lbl_lang_title.config(text=t["lang_label"])
    if current_lang == "id":
        btn_lang_id.config(bg="#2563EB", fg="#FFFFFF")
        btn_lang_en.config(bg="#1E293B", fg="#94A3B8")
    else:
        btn_lang_id.config(bg="#1E293B", fg="#94A3B8")
        btn_lang_en.config(bg="#2563EB", fg="#FFFFFF")

    # Sidebar
    nav_buttons["skrining"].config(text=f"  🩺   {t['menu_screening']}")
    nav_buttons["riwayat"].config(text=f"  📋   {t['menu_history']}")
    lbl_disc_title.config(text=t["disc_title"])
    lbl_disc_body.config(text=t["disc_body"])

    # Halaman 1
    lbl_p1_title.config(text=t["p1_title"])
    lbl_p1_sub.config(text=t["p1_sub"])
    btn_reset_form.config(text=t["btn_reset"])
    lbl_sec1.config(text=t["sec1"])
    lbl_sec2.config(text=t["sec2"])
    lbl_sec3.config(text=t["sec3"])
    lbl_f_name.config(text=t["lbl_name"])
    lbl_f_age.config(text=t["lbl_age"])
    lbl_f_sex.config(text=t["lbl_sex"])
    lbl_f_cp.config(text=t["lbl_cp"])
    lbl_f_exang.config(text=t["lbl_exang"])
    lbl_f_rbp.config(text=t["lbl_rbp"])
    lbl_f_chol.config(text=t["lbl_chol"])
    lbl_f_fbs.config(text=t["lbl_fbs"])
    lbl_f_ecg.config(text=t["lbl_ecg"])
    lbl_f_maxhr.config(text=t["lbl_maxhr"])
    lbl_f_oldpeak.config(text=t["lbl_oldpeak"])
    lbl_f_slope.config(text=t["lbl_slope"])

    combo_map_widgets = [
        ("sex", combo_sex),
        ("cp", combo_cp),
        ("fbs", combo_fbs),
        ("ecg", combo_ecg),
        ("exang", combo_exang),
        ("slope", combo_slope),
    ]
    for key_c, cb in combo_map_widgets:
        opsi_baru = list(m[key_c].keys())
        cb.config(values=opsi_baru)
        if key_c in saved_codes:
            cb.set(get_label_by_code(current_lang, key_c, saved_codes[key_c]))
        else:
            cb.set(opsi_baru[0])

    btn_cek.config(text=t["btn_check"])
    btn_unduh.config(text=t["btn_pdf"])
    lbl_gauge_title.config(text=t["card_gauge_title"])
    vital_widgets["bp"][0].config(text=t["v_bp"])
    vital_widgets["chol"][0].config(text=t["v_chol"])
    vital_widgets["fbs"][0].config(text=t["v_fbs"])
    vital_widgets["hr"][0].config(text=t["v_hr"])
    lbl_note_title.config(text=t["note_title"])
    lbl_advice_title.config(text=t["advice_title"])

    # Halaman 2 (Riwayat & Panduan)
    lbl_p2_title.config(text=t["p2_title"])
    lbl_p2_sub.config(text=t["p2_sub"])
    lbl_hist_title.config(text=t["hist_title"])
    lbl_hist_hint.config(text=t["hist_hint"])
    btn_pdf_hist.config(text=t["btn_pdf_hist"])
    btn_clear_hist.config(text=t["btn_clear_hist"])
    tree_riwayat.heading("waktu", text=t["col_time"])
    tree_riwayat.heading("nama", text=t["col_name"])
    tree_riwayat.heading("usia_jk", text=t["col_age_sex"])
    tree_riwayat.heading("td", text=t["col_bp"])
    tree_riwayat.heading("kol", text=t["col_chol"])
    tree_riwayat.heading("skor", text=t["col_score"])
    tree_riwayat.heading("status", text=t["col_status"])
    lbl_guide_title.config(text=t["guide_title"])
    guide_cards_widgets[0][0].config(text=t["g1_title"])
    guide_cards_widgets[0][1].config(text=t["g1_body"])
    guide_cards_widgets[1][0].config(text=t["g2_title"])
    guide_cards_widgets[1][1].config(text=t["g2_body"])
    guide_cards_widgets[2][0].config(text=t["g3_title"])
    guide_cards_widgets[2][1].config(text=t["g3_body"])

    render_hasil_aktif()
    refresh_history_table()


btn_cek.config(command=jalankan_pemeriksaan)
btn_unduh.config(command=unduh_hasil_pdf)
btn_reset_form.config(command=bersihkan_formulir)

# Inisialisasi aplikasi pertama kali
ubah_bahasa("id")
bersihkan_formulir()
ganti_halaman("skrining")
root.mainloop()