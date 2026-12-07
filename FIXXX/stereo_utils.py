
import json
import os

import cv2
import numpy as np

import config as C


# =====================================================================
# Folder
# =====================================================================
def ensure_dirs():
    for d in (C.CALIB_LEFT_DIR, C.CALIB_RIGHT_DIR, C.DATA_DIR, C.VIDEO_DIR, C.RESULTS_DIR):
        os.makedirs(d, exist_ok=True)


# =====================================================================
# Kamera & video
# =====================================================================
def open_capture(index, width, height):
    api = cv2.CAP_DSHOW if C.USE_DSHOW else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, api)
    if not cap.isOpened():
        raise RuntimeError(
            f"Kamera index {index} tidak bisa dibuka. Coba `python 01_test_camera.py --scan` "
            f"untuk melihat index yang tersedia, lalu ubah CAM_INDEX di config.py")
    if C.USE_MJPG:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def split_sbs(frame):
    """Pisahkan frame side-by-side menjadi (kiri, kanan)."""
    w = frame.shape[1] // 2
    return frame[:, :w].copy(), frame[:, w:2 * w].copy()


class StereoCamera:
    """Membaca pasangan frame (kiri, kanan) langsung dari stereo camera."""

    def __init__(self):
        if C.CAMERA_MODE == "sbs":
            self.caps = [open_capture(C.CAM_INDEX, C.FRAME_WIDTH, C.FRAME_HEIGHT)]
        elif C.CAMERA_MODE == "dual":
            self.caps = [open_capture(C.CAM_INDEX_LEFT, C.FRAME_WIDTH, C.FRAME_HEIGHT),
                         open_capture(C.CAM_INDEX_RIGHT, C.FRAME_WIDTH, C.FRAME_HEIGHT)]
        else:
            raise ValueError("CAMERA_MODE di config.py harus 'sbs' atau 'dual'")

    def read(self):
        if len(self.caps) == 1:
            ok, frame = self.caps[0].read()
            if not ok or frame is None:
                return False, None, None
            left, right = split_sbs(frame)
        else:
            # grab dulu keduanya, baru retrieve -> lebih sinkron
            ok1 = self.caps[0].grab()
            ok2 = self.caps[1].grab()
            if not (ok1 and ok2):
                return False, None, None
            _, left = self.caps[0].retrieve()
            _, right = self.caps[1].retrieve()
        if C.SWAP_LR:
            left, right = right, left
        return True, left, right

    def reported_fps(self):
        v = self.caps[0].get(cv2.CAP_PROP_FPS)
        return v if 1 < v < 121 else 30.0

    def release(self):
        for c in self.caps:
            c.release()


class StereoVideo:
    """Membaca video hasil 04_record_video.py (tiap frame = KIRI|KANAN berdampingan)."""

    def __init__(self, path):
        if not os.path.exists(path):
            raise SystemExit(f"Video tidak ditemukan: {path}")
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f"Video tidak bisa dibuka: {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def read(self):
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return False, None, None
        left, right = split_sbs(frame)
        return True, left, right

    def seek(self, index):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))

    def release(self):
        self.cap.release()


# =====================================================================
# Chessboard
# =====================================================================
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)


def to_gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def find_corners(img, pattern=None, fast=False):
    """Deteksi inner corner chessboard. Return (ok, corners Nx1x2 float32)."""
    pattern = pattern or C.CHESSBOARD_SIZE
    gray = to_gray(img)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    if fast:
        flags |= cv2.CALIB_CB_FAST_CHECK
    ok, corners = cv2.findChessboardCorners(gray, pattern, flags)
    if ok:
        corners = corners.reshape(-1, 1, 2).astype(np.float32)
        if not fast:
            corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), SUBPIX_CRITERIA)
        return True, np.asarray(corners, np.float32).reshape(-1, 1, 2)
    if fast:
        return False, None
    # cadangan: detektor sector-based (lebih tahan blur/pencahayaan)
    ok, corners = cv2.findChessboardCornersSB(gray, pattern, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if ok:
        return True, corners.reshape(-1, 1, 2).astype(np.float32)
    return False, None


def board_object_points(pattern=None, square=None):
    pattern = pattern or C.CHESSBOARD_SIZE
    square = square or C.SQUARE_SIZE_MM
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square
    return objp


def list_calib_pairs():
    """Pasangan (path_kiri, path_kanan) dari folder calibration/images."""
    pairs = []
    if not os.path.isdir(C.CALIB_LEFT_DIR):
        return pairs
    for name in sorted(os.listdir(C.CALIB_LEFT_DIR)):
        if not name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
            continue
        right_name = name.replace("left", "right")
        rp = os.path.join(C.CALIB_RIGHT_DIR, right_name)
        if os.path.exists(rp):
            pairs.append((os.path.join(C.CALIB_LEFT_DIR, name), rp))
    return pairs


# =====================================================================
# Hasil kalibrasi & rectification
# =====================================================================
def load_params(path=None):
    path = path or C.PARAMS_FILE
    if not os.path.exists(path):
        raise SystemExit("Belum ada hasil kalibrasi (data/stereo_params.npz). "
                         "Jalankan dulu 02_capture_chessboard.py lalu 03_calibrate.py")
    d = np.load(path)
    return {k: d[k] for k in d.files}


class Rectifier:
    def __init__(self, params):
        P = params
        self.size = (int(P["image_size"][0]), int(P["image_size"][1]))  # (w, h)
        self.map1x, self.map1y = cv2.initUndistortRectifyMap(
            P["K1"], P["D1"], P["R1"], P["P1"], self.size, cv2.CV_16SC2)
        self.map2x, self.map2y = cv2.initUndistortRectifyMap(
            P["K2"], P["D2"], P["R2"], P["P2"], self.size, cv2.CV_16SC2)
        self.Q = P["Q"].astype(np.float64)
        self.f = float(P["P1"][0, 0])          # focal length setelah rectify (piksel)
        self.cx = float(P["P1"][0, 2])
        self.cy = float(P["P1"][1, 2])
        self.baseline_mm = abs(float(P["P2"][0, 3]) / float(P["P2"][0, 0]))

    def rectify(self, left, right):
        h, w = left.shape[:2]
        if (w, h) != self.size:
            raise SystemExit(
                f"Ukuran frame {w}x{h} berbeda dengan ukuran saat kalibrasi {self.size}. "
                "Video & foto kalibrasi HARUS memakai resolusi yang sama.")
        l = cv2.remap(left, self.map1x, self.map1y, cv2.INTER_LINEAR)
        r = cv2.remap(right, self.map2x, self.map2y, cv2.INTER_LINEAR)
        return l, r

    def depth_from_disparity(self, disp):
        """Disparity (piksel, float) -> Z (mm). Piksel tidak valid = NaN.
        Z = Q[2,3] / (Q[3,2]*d + Q[3,3])  ==  f*B/d  (jika cx kiri = cx kanan)."""
        Q = self.Q
        denom = Q[3, 2] * disp + Q[3, 3]
        Z = np.full(disp.shape, np.nan, np.float32)
        valid = (disp > 0.5) & (np.abs(denom) > 1e-9)
        Z[valid] = (Q[2, 3] / denom[valid]).astype(np.float32)
        Z[~(Z > 0)] = np.nan
        return Z


def draw_epipolar_lines(img, step=40, color=(0, 255, 0)):
    out = img.copy()
    for y in range(step // 2, out.shape[0], step):
        cv2.line(out, (0, y), (out.shape[1] - 1, y), color, 1)
    return out


# =====================================================================
# Disparity (StereoSGBM)
# =====================================================================
DEFAULT_SGBM = {
    "minDisparity": 0,
    "numDisparities": 128,    # kelipatan 16 (pada resolusi PROCESS_SCALE)
    "blockSize": 7,           # ganjil
    "uniquenessRatio": 10,
    "speckleWindowSize": 100,
    "speckleRange": 2,
    "disp12MaxDiff": 1,
    "preFilterCap": 31,
}


def load_sgbm_params():
    p = dict(DEFAULT_SGBM)
    if os.path.exists(C.SGBM_FILE):
        with open(C.SGBM_FILE) as f:
            p.update(json.load(f))
    return p


def save_sgbm_params(p):
    ensure_dirs()
    with open(C.SGBM_FILE, "w") as f:
        json.dump(p, f, indent=2)


def create_sgbm(p):
    bs = int(p["blockSize"]) | 1
    nd = max(16, int(p["numDisparities"]) // 16 * 16)
    mode = getattr(cv2, "STEREO_SGBM_MODE_SGBM_3WAY", getattr(cv2, "StereoSGBM_MODE_SGBM_3WAY", 0))
    return cv2.StereoSGBM_create(
        minDisparity=int(p["minDisparity"]),
        numDisparities=nd,
        blockSize=bs,
        P1=8 * bs * bs,
        P2=32 * bs * bs,
        disp12MaxDiff=int(p["disp12MaxDiff"]),
        uniquenessRatio=int(p["uniquenessRatio"]),
        speckleWindowSize=int(p["speckleWindowSize"]),
        speckleRange=int(p["speckleRange"]),
        preFilterCap=int(p["preFilterCap"]),
        mode=mode,
    )


def compute_disparity(sgbm, left_rect, right_rect, scale=None):
    """Return disparity float32 dalam piksel RESOLUSI PENUH (ukuran sama dengan input)."""
    scale = C.PROCESS_SCALE if scale is None else scale
    gl, gr = to_gray(left_rect), to_gray(right_rect)
    h, w = gl.shape
    if scale != 1.0:
        gl = cv2.resize(gl, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        gr = cv2.resize(gr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    disp = sgbm.compute(gl, gr).astype(np.float32) / 16.0
    if scale != 1.0:
        invalid = disp <= 0
        disp = disp / scale
        disp[invalid] = -1
        disp = cv2.resize(disp, (w, h), interpolation=cv2.INTER_NEAREST)
    return disp


def colorize_disparity(disp, max_disp=None):
    valid = disp > 0
    if max_disp is None:
        max_disp = np.percentile(disp[valid], 99) if valid.any() else 1.0
    norm = np.clip(disp / max(max_disp, 1e-6) * 255, 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    color[~valid] = 0
    return color


def robust_median(values, min_count=30):
    v = values[np.isfinite(values)]
    if v.size < min_count:
        return float("nan")
    lo, hi = np.percentile(v, [10, 90])
    v = v[(v >= lo) & (v <= hi)]
    return float(np.median(v)) if v.size else float("nan")


# =====================================================================
# Segmentasi warna (objek)
# =====================================================================
def load_hsv():
    if os.path.exists(C.HSV_FILE):
        with open(C.HSV_FILE) as f:
            d = json.load(f)
        return d["lower"], d["upper"]
    return list(C.DEFAULT_HSV_LOWER), list(C.DEFAULT_HSV_UPPER)


def save_hsv(lower, upper):
    ensure_dirs()
    with open(C.HSV_FILE, "w") as f:
        json.dump({"lower": [int(x) for x in lower], "upper": [int(x) for x in upper]}, f, indent=2)


def hsv_mask(bgr, lower, upper):
    """inRange HSV; mendukung hue 'melingkar' (mis. merah: lower H=170, upper H=10)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lo = np.array(lower, np.uint8)
    hi = np.array(upper, np.uint8)
    if lo[0] <= hi[0]:
        return cv2.inRange(hsv, lo, hi)
    m1 = cv2.inRange(hsv, lo, np.array([179, hi[1], hi[2]], np.uint8))
    m2 = cv2.inRange(hsv, np.array([0, lo[1], lo[2]], np.uint8), hi)
    return cv2.bitwise_or(m1, m2)


# =====================================================================
# Utilitas tampilan
# =====================================================================
def put_text(img, text, org, scale=0.7, color=(255, 255, 255), bg=(0, 0, 0), thickness=2):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = int(org[0]), int(org[1])
    cv2.rectangle(img, (x - 3, y - th - 5), (x + tw + 3, y + base + 2), bg, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def fit_for_display(img, max_w=1600, max_h=850):
    h, w = img.shape[:2]
    s = min(max_w / w, max_h / h, 1.0)
    if s < 1.0:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img, s
