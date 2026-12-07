
import argparse
import os

import cv2
import numpy as np

import config as C
from stereo_utils import board_object_points, ensure_dirs, find_corners, fit_for_display, list_calib_pairs

CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)


def per_view_errors(objpoints, imgpoints, rvecs, tvecs, K, D):
    errs = []
    for op, ip, rv, tv in zip(objpoints, imgpoints, rvecs, tvecs):
        proj, _ = cv2.projectPoints(op, rv, tv, K, D)
        errs.append(float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - ip.reshape(-1, 2)) ** 2, axis=1)))))
    return errs


def detect_all(pairs, show=False):
    objp = board_object_points()
    objpoints, imgL, imgR, names = [], [], [], []
    size = None
    for lp, rp in pairs:
        l, r = cv2.imread(lp), cv2.imread(rp)
        if l is None or r is None:
            continue
        if size is None:
            size = (l.shape[1], l.shape[0])
        if (l.shape[1], l.shape[0]) != size:
            print(f"  [lewati] {os.path.basename(lp)}: resolusi berbeda")
            continue
        okl, cl = find_corners(l)
        okr, cr = find_corners(r)
        status = "OK" if (okl and okr) else f"GAGAL (kiri={okl}, kanan={okr})"
        print(f"  {os.path.basename(lp):20s} {status}")
        if not (okl and okr):
            continue
        # pastikan urutan corner kiri & kanan konsisten (tidak terbalik 180 derajat)
        vl = cl[-1, 0] - cl[0, 0]
        vr = cr[-1, 0] - cr[0, 0]
        if float(np.dot(vl, vr)) < 0:
            cr = cr[::-1].copy()
        objpoints.append(objp)
        imgL.append(cl)
        imgR.append(cr)
        names.append(os.path.basename(lp))
        if show:
            vl_img, vr_img = l.copy(), r.copy()
            cv2.drawChessboardCorners(vl_img, C.CHESSBOARD_SIZE, cl, True)
            cv2.drawChessboardCorners(vr_img, C.CHESSBOARD_SIZE, cr, True)
            disp, _ = fit_for_display(np.hstack([vl_img, vr_img]))
            cv2.imshow("Deteksi corner (tekan tombol apa saja)", disp)
            cv2.waitKey(0)
    cv2.destroyAllWindows()
    return objpoints, imgL, imgR, names, size


def calibrate(objpoints, imgL, imgR, size):
    rms1, K1, D1, rv1, tv1 = cv2.calibrateCamera(objpoints, imgL, size, None, None, criteria=CRITERIA)
    rms2, K2, D2, rv2, tv2 = cv2.calibrateCamera(objpoints, imgR, size, None, None, criteria=CRITERIA)
    e1 = per_view_errors(objpoints, imgL, rv1, tv1, K1, D1)
    e2 = per_view_errors(objpoints, imgR, rv2, tv2, K2, D2)
    rms_s, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        objpoints, imgL, imgR, K1, D1, K2, D2, size,
        criteria=CRITERIA, flags=cv2.CALIB_FIX_INTRINSIC)
    return dict(rms1=rms1, rms2=rms2, rms_stereo=rms_s, K1=K1, D1=D1, K2=K2, D2=D2,
                R=R, T=T, E=E, F=F, err1=e1, err2=e2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-error", type=float, default=None,
                    help="buang foto dengan reprojection error > nilai ini (px) lalu kalibrasi ulang")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    ensure_dirs()

    pairs = list_calib_pairs()
    print(f"Ditemukan {len(pairs)} pasang foto. Mendeteksi chessboard {C.CHESSBOARD_SIZE} ...")
    objpoints, imgL, imgR, names, size = detect_all(pairs, args.show)
    print(f"Pasangan valid: {len(names)} dari {len(pairs)}")
    if len(names) < 8:
        raise SystemExit("Terlalu sedikit pasangan valid (minimal 8, disarankan 20+). Ambil foto lagi.")

    res = calibrate(objpoints, imgL, imgR, size)

    if args.max_error is not None:
        keep = [i for i in range(len(names)) if res["err1"][i] <= args.max_error and res["err2"][i] <= args.max_error]
        dropped = [names[i] for i in range(len(names)) if i not in keep]
        if dropped:
            print(f"Membuang {len(dropped)} foto dengan error > {args.max_error}px: {dropped}")
            objpoints = [objpoints[i] for i in keep]
            imgL = [imgL[i] for i in keep]
            imgR = [imgR[i] for i in keep]
            names = [names[i] for i in keep]
            res = calibrate(objpoints, imgL, imgR, size)

    K1, D1, K2, D2, R, T = res["K1"], res["D1"], res["K2"], res["D2"], res["R"], res["T"]
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=C.RECTIFY_ALPHA)

    np.savez(C.PARAMS_FILE, K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, E=res["E"], F=res["F"],
             R1=R1, R2=R2, P1=P1, P2=P2, Q=Q, roi1=np.array(roi1), roi2=np.array(roi2),
             image_size=np.array(size), rms1=res["rms1"], rms2=res["rms2"], rms_stereo=res["rms_stereo"],
             square_size_mm=C.SQUARE_SIZE_MM)

    baseline = float(np.linalg.norm(T))
    fx = float(K1[0, 0])
    fov_h = 2 * np.degrees(np.arctan(size[0] / (2 * fx)))
    fov_v = 2 * np.degrees(np.arctan(size[1] / (2 * float(K1[1, 1]))))
    np.set_printoptions(precision=4, suppress=True)

    lines = []
    lines.append("=== HASIL KALIBRASI STEREO ===")
    lines.append(f"Jumlah pasangan foto dipakai : {len(names)}")
    lines.append(f"Resolusi tiap kamera         : {size[0]} x {size[1]}")
    lines.append(f"Chessboard                   : {C.CHESSBOARD_SIZE} inner corner, kotak {C.SQUARE_SIZE_MM} mm")
    lines.append("")
    lines.append(f"RMS reprojection error kiri  : {res['rms1']:.4f} px")
    lines.append(f"RMS reprojection error kanan : {res['rms2']:.4f} px")
    lines.append(f"RMS stereo calibration       : {res['rms_stereo']:.4f} px")
    lines.append("")
    lines.append(f"K kiri (camera matrix):\n{K1}")
    lines.append(f"Distorsi kiri  (k1 k2 p1 p2 k3): {D1.ravel()}")
    lines.append(f"K kanan (camera matrix):\n{K2}")
    lines.append(f"Distorsi kanan (k1 k2 p1 p2 k3): {D2.ravel()}")
    lines.append("")
    lines.append(f"R (rotasi kamera kanan relatif kiri):\n{R}")
    lines.append(f"T (translasi, mm): {T.ravel()}")
    lines.append(f"Baseline |T|                 : {baseline:.2f} mm")
    lines.append(f"Focal length setelah rectify : {P1[0, 0]:.2f} px")
    lines.append(f"FOV horizontal / vertikal    : {fov_h:.1f} / {fov_v:.1f} derajat")
    lines.append("")
    lines.append("Error per foto (kiri / kanan, px):")
    for n, a, b in zip(names, res["err1"], res["err2"]):
        flag = "  <-- tinggi" if max(a, b) > 1.0 else ""
        lines.append(f"  {n:20s} {a:.3f} / {b:.3f}{flag}")
    report = "\n".join(lines)
    print("\n" + report)
    with open(os.path.join(C.RESULTS_DIR, "calibration_report.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")

    print("\n=== PENILAIAN ===")
    if res["rms_stereo"] < 0.5:
        print("RMS stereo < 0.5 px : SANGAT BAGUS")
    elif res["rms_stereo"] < 1.0:
        print("RMS stereo < 1.0 px : BAGUS / cukup")
    else:
        print("RMS stereo >= 1.0 px: KURANG. Coba --max-error 1.0, atau ambil ulang foto yang lebih tajam.")
    if T[0, 0] > 0:
        print("PERINGATAN: T[x] positif -> kiri/kanan kemungkinan TERTUKAR. "
              "Set SWAP_LR = True di config.py lalu ambil ulang foto (atau tukar folder left/right).")
    print("Cek: ukur jarak antar-lensa dengan penggaris, bandingkan dengan baseline di atas.")
    print(f"\nTersimpan: {C.PARAMS_FILE}")
    print("Lanjut: python 05_rectify_check.py")


if __name__ == "__main__":
    main()
