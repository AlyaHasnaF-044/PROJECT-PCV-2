
import os


CAMERA_MODE = "dual"

CAM_INDEX_LEFT = 1     # untuk mode "dual"
CAM_INDEX_RIGHT = 2    # untuk mode "dual"


FRAME_WIDTH = 640
FRAME_HEIGHT = 480

SWAP_LR = True  
USE_DSHOW = True       
USE_MJPG = True        

# ---------------------------------------------------------------------
# 2. CHESSBOARD
# ---------------------------------------------------------------------
CHESSBOARD_SIZE = (9, 6)   # jumlah INNER CORNER (kolom, baris), BUKAN jumlah kotak
SQUARE_SIZE_MM = 25.0      # UKUR sisi 1 kotak hasil cetak dengan penggaris (mm)!

# ---------------------------------------------------------------------
# 3. PEMROSESAN
# ---------------------------------------------------------------------
RECTIFY_ALPHA = -1       # 0 = buang area hitam hasil rectify, 1 = pertahankan semua piksel
PROCESS_SCALE = 1.0        # 1.0 = resolusi penuh (paling akurat); 0.5 = lebih cepat jika video berat

# Segmentasi orang (background subtraction MOG2)
BG_VAR_THRESHOLD = 40      # makin besar = makin tidak sensitif
MIN_PERSON_AREA = 0.02     # luas minimum orang (fraksi luas frame)
MIN_OBJECT_AREA = 0.0015   # luas minimum objek (fraksi luas frame)

# Warna objek default (HSV OpenCV: H 0-179, S 0-255, V 0-255).
# Lebih baik cari pakai 07_hsv_picker.py -> tersimpan di data/hsv_range.json
DEFAULT_HSV_LOWER = [35, 80, 50]    # contoh: hijau
DEFAULT_HSV_UPPER = [85, 255, 255]

# ---------------------------------------------------------------------
# 4. GROUND TRUTH  (UKURAN ASLI hasil ukur manual, dalam cm)
# ---------------------------------------------------------------------
GROUND_TRUTH = {
    "tinggi_badan_cm": 149.0,
    "jarak_orang_cm": 207.0,     # jarak lensa kamera ke bagian depan badan (tegak lurus)
    "objek_panjang_cm": 16.0,    # sisi horizontal saat objek menghadap depan
    "objek_tinggi_cm": 23.5,     # sisi vertikal
    "objek_lebar_cm": 13.0,      # sisi yang terlihat setelah objek diputar 90 derajat
}

# Pasangan yang dibandingkan di 09_evaluate.py:
# (nama besaran, label video di 08_measure.py, kunci hasil program, kunci ground truth)
EVALUASI = [
    ("Tinggi badan",          "depan",   "person_height_cm",  "tinggi_badan_cm"),
    ("Jarak orang ke kamera", "depan",   "person_distance_cm", "jarak_orang_cm"),
    ("Panjang objek",         "depan",   "object_width_cm",   "objek_panjang_cm"),
    ("Tinggi objek",          "depan",   "object_height_cm",  "objek_tinggi_cm"),
    ("Lebar objek",           "samping", "object_width_cm",   "objek_lebar_cm"),
]

# ---------------------------------------------------------------------
# 5. FOLDER (tidak perlu diubah)
# ---------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CALIB_LEFT_DIR = os.path.join(BASE_DIR, "calibration", "images", "left")
CALIB_RIGHT_DIR = os.path.join(BASE_DIR, "calibration", "images", "right")
DATA_DIR = os.path.join(BASE_DIR, "data")
VIDEO_DIR = os.path.join(BASE_DIR, "videos")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

PARAMS_FILE = os.path.join(DATA_DIR, "stereo_params.npz")
SGBM_FILE = os.path.join(DATA_DIR, "sgbm_params.json")
HSV_FILE = os.path.join(DATA_DIR, "hsv_range.json")

# ---------------------------------------------------------------------
# 6. PENGATURAN DEMO SATU PERINTAH (untuk `python main.py --demo`)
# ---------------------------------------------------------------------
DEMO_VIDEO = ""
DEMO_VIDEO_SAMPING = ""
DEMO_DEPAN_TIME = (14.5, 16.8)
DEMO_SAMPING_TIME = (22.0, 23.7)
DEMO_BG_FRAMES = 30
DEMO_STEP = 2   
