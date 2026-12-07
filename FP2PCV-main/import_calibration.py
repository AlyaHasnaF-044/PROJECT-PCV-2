
import argparse
import os

import cv2
import numpy as np

import config as C
from stereo_utils import ensure_dirs


def read_node(fs, *names, required=True):
    for name in names:
        node = fs.getNode(name)
        if not node.empty():
            return node.mat()
    if required:
        raise SystemExit(f"Key tidak ditemukan di file YAML: salah satu dari {names}")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("yaml_file", nargs="?", default=os.path.join(C.DATA_DIR, "stereo_calibration.yml"),
                    help="path file kalibrasi OpenCV YAML (.yml/.yaml)")
    ap.add_argument("--unit", choices=["auto", "m", "cm", "mm"], default="auto",
                    help="satuan T di file YAML (default: auto deteksi)")
    ap.add_argument("--recompute-rectify", action="store_true",
                    help="hitung ulang R1, R2, P1, P2, Q memakai stereoRectify")
    ap.add_argument("--alpha", type=float, default=None,
                    help="alpha untuk --recompute-rectify (-1, 0, atau 1; default: config.RECTIFY_ALPHA)")
    args = ap.parse_args()
    ensure_dirs()

    if not os.path.exists(args.yaml_file):
        raise SystemExit(f"File YAML tidak ditemukan: {args.yaml_file}")

    fs = cv2.FileStorage(args.yaml_file, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise SystemExit(f"Gagal membuka file YAML: {args.yaml_file}")

    K1 = read_node(fs, "mtx_left", "K1", "camera_matrix_left")
    D1 = read_node(fs, "dist_left", "D1", "dist_coeffs_left")
    K2 = read_node(fs, "mtx_right", "K2", "camera_matrix_right")
    D2 = read_node(fs, "dist_right", "D2", "dist_coeffs_right")
    R = read_node(fs, "R")
    T = read_node(fs, "T")
    E = read_node(fs, "E", required=False)
    F = read_node(fs, "F", required=False)
    R1 = read_node(fs, "R1", required=False)
    R2 = read_node(fs, "R2", required=False)
    P1 = read_node(fs, "P1", required=False)
    P2 = read_node(fs, "P2", required=False)
    Q = read_node(fs, "Q", required=False)
    size_mat = read_node(fs, "image_size", "img_size")
    fs.release()

    size = (int(round(float(size_mat.ravel()[0]))), int(round(float(size_mat.ravel()[1]))))
    raw_norm = float(np.linalg.norm(T))
    if args.unit == "auto":
        if raw_norm < 2.0:
            scale, unit_label = 1000.0, "meter (auto -> konversi x1000 ke mm)"
        elif raw_norm < 30.0:
            scale, unit_label = 10.0, "cm (auto -> konversi x10 ke mm)"
        else:
            scale, unit_label = 1.0, "mm (auto)"
    else:
        scale = {"m": 1000.0, "cm": 10.0, "mm": 1.0}[args.unit]
        unit_label = args.unit

    T_mm = T.astype(np.float64) * scale
    if args.recompute_rectify or any(x is None for x in (R1, R2, P1, P2, Q)):
        alpha = C.RECTIFY_ALPHA if args.alpha is None else args.alpha
        R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
            K1, D1, K2, D2, size, R, T_mm, flags=cv2.CALIB_ZERO_DISPARITY, alpha=alpha
        )
    else:
        R1, R2 = R1.astype(np.float64), R2.astype(np.float64)
        P1, P2 = P1.astype(np.float64), P2.astype(np.float64)
        Q = Q.astype(np.float64)
        P2[0, 3] *= scale
        Q[3, 2] /= scale
        roi1 = (0, 0, size[0], size[1])
        roi2 = (0, 0, size[0], size[1])

    if E is None:
        E = np.zeros((3, 3), np.float64)
    if F is None:
        F = np.zeros((3, 3), np.float64)

    np.savez(
        C.PARAMS_FILE,
        K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T_mm, E=E, F=F,
        R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
        roi1=np.array(roi1), roi2=np.array(roi2),
        image_size=np.array(size),
        rms1=np.nan, rms2=np.nan, rms_stereo=np.nan,
        square_size_mm=C.SQUARE_SIZE_MM,
    )

    baseline_mm = float(np.linalg.norm(T_mm))
    tz_ratio = abs(float(T_mm.ravel()[2])) / max(baseline_mm, 1e-9)
    np.set_printoptions(precision=4, suppress=True)

    lines = [
        "=== HASIL KALIBRASI STEREO (IMPOR YAML) ===",
        f"Sumber file                  : {args.yaml_file}",
        f"Satuan T awal                : {unit_label}",
        f"Resolusi tiap kamera         : {size[0]} x {size[1]}",
        f"Baseline |T|                 : {baseline_mm:.2f} mm ({baseline_mm / 10:.2f} cm)",
        f"Focal length setelah rectify : {P1[0, 0]:.2f} px",
        f"Principal point rectify      : ({P1[0, 2]:.2f}, {P1[1, 2]:.2f})",
        "",
        f"K kiri:\n{K1}",
        f"Distorsi kiri : {D1.ravel()}",
        f"K kanan:\n{K2}",
        f"Distorsi kanan: {D2.ravel()}",
        "",
        f"R:\n{R}",
        f"T (mm): {T_mm.ravel()}",
    ]
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(C.RESULTS_DIR, "calibration_report.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")

    print(f"\nTersimpan: {C.PARAMS_FILE}")
    print(f"\nPENTING! Pastikan di config.py resolusi tiap kamera = {size[0]}x{size[1]}:")
    print(f"  - Jika CAMERA_MODE = 'sbs'  -> FRAME_WIDTH = {size[0] * 2}, FRAME_HEIGHT = {size[1]}")
    print(f"  - Jika CAMERA_MODE = 'dual' -> FRAME_WIDTH = {size[0]}, FRAME_HEIGHT = {size[1]}")
    if tz_ratio > 0.15:
        print(f"\nPERINGATAN: |T_z| = {abs(float(T_mm.ravel()[2])):.1f} mm cukup besar dibanding baseline "
              f"({baseline_mm:.1f} mm), sehingga titik pusat cx bergeser ke {P1[0, 2]:.1f} px.")
        print("  Cek hasil gambarnya di menu [5] (rectify) & [6] (disparity).")
        print("  Jika gambar tampak miring/terpotong parah atau jarak Z meleset jauh, kalibrasi ulang di menu [2]+[3].")


if __name__ == "__main__":
    main()
