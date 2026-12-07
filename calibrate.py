#!/usr/bin/env python3
"""
calibrate.py - Kalibrasi stereo camera dengan papan catur (OpenCV).

Langkah:
  1) Ambil pasangan gambar kiri/kanan:
       python calibrate.py capture --left 0 --right 1 --out calib_imgs
     tekan  s = simpan pasangan (hanya jika papan catur terdeteksi di KEDUA kamera)
            q = selesai
  2) Hitung kalibrasi:
       python calibrate.py calibrate --dir calib_imgs --cols 9 --rows 6 --square 25 --out stereo_calib.npz

  --cols/--rows  = jumlah SUDUT DALAM papan catur (bukan jumlah kotak)
  --square       = ukuran satu kotak dalam mm (ukur dengan penggaris!)
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

CRIT_SUBPIX = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
CRIT_STEREO = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)


def find_corners(gray, pattern):
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    ok, corners = cv2.findChessboardCorners(gray, pattern, flags)
    if not ok:
        return False, None
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), CRIT_SUBPIX)
    return True, corners


def open_cam(src):
    if str(src).isdigit():
        # Windows: DirectShow opens faster and honors resolution/FOURCC better than the default MSMF
        cap = cv2.VideoCapture(int(src), cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    else:
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"Tidak bisa membuka sumber video: {src}")
    return cap


# --------------------------------------------------------------------------- #
# 1) CAPTURE
# --------------------------------------------------------------------------- #
def cmd_capture(a):
    pattern = (a.cols, a.rows)
    os.makedirs(os.path.join(a.out, "left"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "right"), exist_ok=True)
    capL, capR = open_cam(a.left), open_cam(a.right)
    n = len(glob.glob(os.path.join(a.out, "left", "*.png")))
    print("s = simpan pasangan | q = keluar")

    while True:
        # grab dulu keduanya agar waktu ambil sedekat mungkin
        capL.grab()
        capR.grab()
        okL, fl = capL.retrieve()
        okR, fr = capR.retrieve()
        if not (okL and okR):
            print("Gagal membaca kamera.")
            break

        gl = cv2.cvtColor(fl, cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        okl, cl = find_corners(gl, pattern)
        okr, cr = find_corners(gr, pattern)

        vl, vr = fl.copy(), fr.copy()
        if okl:
            cv2.drawChessboardCorners(vl, pattern, cl, okl)
        if okr:
            cv2.drawChessboardCorners(vr, pattern, cr, okr)
        view = np.hstack([vl, vr])
        view = cv2.resize(view, None, fx=0.6, fy=0.6)
        status = f"Tersimpan: {n} | L:{'OK' if okl else '--'} R:{'OK' if okr else '--'}"
        cv2.putText(view, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0) if (okl and okr) else (0, 0, 255), 2)
        cv2.imshow("capture (s=simpan, q=keluar)", view)

        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("s"):
            if okl and okr:
                cv2.imwrite(os.path.join(a.out, "left", f"{n:03d}.png"), fl)
                cv2.imwrite(os.path.join(a.out, "right", f"{n:03d}.png"), fr)
                n += 1
                print(f"Pasangan {n} disimpan")
            else:
                print("Papan catur belum terdeteksi di kedua kamera.")
    capL.release()
    capR.release()
    cv2.destroyAllWindows()


# --------------------------------------------------------------------------- #
# 2) CALIBRATE
# --------------------------------------------------------------------------- #
def reproj_errors(objpts, imgpts, rvecs, tvecs, K, D):
    errs = []
    for o, i, r, t in zip(objpts, imgpts, rvecs, tvecs):
        p, _ = cv2.projectPoints(o, r, t, K, D)
        p = p.reshape(-1, 2).astype(np.float32)  # OpenCV 5 returns corners as (N,2), 4.x as (N,1,2)
        i = np.asarray(i, np.float32).reshape(-1, 2)
        errs.append(cv2.norm(i, p, cv2.NORM_L2) / len(p))
    return np.array(errs)


def cmd_calibrate(a):
    pattern = (a.cols, a.rows)
    objp = np.zeros((a.rows * a.cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2) * a.square  # satuan mm

    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp")
    lf = sorted(sum([glob.glob(os.path.join(a.dir, "left", e)) for e in exts], []))
    rf = sorted(sum([glob.glob(os.path.join(a.dir, "right", e)) for e in exts], []))
    if len(lf) != len(rf) or not lf:
        sys.exit(f"Jumlah gambar kiri ({len(lf)}) dan kanan ({len(rf)}) harus sama dan > 0")

    objpts, ptsL, ptsR, names = [], [], [], []
    size = None
    for fl, fr in zip(lf, rf):
        il, ir = cv2.imread(fl, 0), cv2.imread(fr, 0)
        if size is None:
            size = (il.shape[1], il.shape[0])
        okl, cl = find_corners(il, pattern)
        okr, cr = find_corners(ir, pattern)
        if okl and okr:
            objpts.append(objp)
            ptsL.append(cl)
            ptsR.append(cr)
            names.append(os.path.basename(fl))
        else:
            print(f"  lewati {os.path.basename(fl)} (papan catur tidak terdeteksi)")
    print(f"Pasangan valid: {len(objpts)} / {len(lf)}  | ukuran gambar: {size}")
    if len(objpts) < 10:
        print("PERINGATAN: sebaiknya >= 15-20 pasangan dengan variasi posisi/kemiringan.")

    # --- kalibrasi masing-masing kamera ---
    def calib_single(op, ip):
        rms, K, D, rv, tv = cv2.calibrateCamera(op, ip, size, None, None)
        return rms, K, D, rv, tv

    rmsL, K1, D1, rvL, tvL = calib_single(objpts, ptsL)
    rmsR, K2, D2, rvR, tvR = calib_single(objpts, ptsR)
    eL = reproj_errors(objpts, ptsL, rvL, tvL, K1, D1)
    eR = reproj_errors(objpts, ptsR, rvR, tvR, K2, D2)

    # buang pasangan dengan error besar lalu kalibrasi ulang
    keep = [i for i in range(len(objpts)) if eL[i] <= a.max_err and eR[i] <= a.max_err]
    if 8 <= len(keep) < len(objpts):
        print(f"Membuang {len(objpts) - len(keep)} pasangan dengan error > {a.max_err}px")
        objpts = [objpts[i] for i in keep]
        ptsL = [ptsL[i] for i in keep]
        ptsR = [ptsR[i] for i in keep]
        rmsL, K1, D1, rvL, tvL = calib_single(objpts, ptsL)
        rmsR, K2, D2, rvR, tvR = calib_single(objpts, ptsR)
    print(f"RMS kamera kiri : {rmsL:.4f} px | kanan: {rmsR:.4f} px")

    # --- kalibrasi stereo ---
    rms, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        objpts, ptsL, ptsR, K1, D1, K2, D2, size,
        criteria=CRIT_STEREO, flags=cv2.CALIB_FIX_INTRINSIC)
    baseline = float(np.linalg.norm(T))
    print(f"RMS stereo      : {rms:.4f} px (bagus < 0.5, lumayan < 1.0)")
    print(f"Baseline        : {baseline:.2f} mm")
    print(f"fx kiri/kanan   : {K1[0, 0]:.1f} / {K2[0, 0]:.1f} px")

    # --- rectifikasi ---
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)

    np.savez(a.out, K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, E=E, F=F,
             R1=R1, R2=R2, P1=P1, P2=P2, Q=Q, size=np.array(size),
             rms_stereo=rms, rms_left=rmsL, rms_right=rmsR,
             baseline_mm=baseline, square_mm=a.square)
    print(f"Tersimpan -> {a.out}")

    # --- gambar cek: garis epipolar harus horizontal & titik sama sejajar ---
    mLx, mLy = cv2.initUndistortRectifyMap(K1, D1, R1, P1, size, cv2.CV_32FC1)
    mRx, mRy = cv2.initUndistortRectifyMap(K2, D2, R2, P2, size, cv2.CV_32FC1)
    il = cv2.remap(cv2.imread(lf[0]), mLx, mLy, cv2.INTER_LINEAR)
    ir = cv2.remap(cv2.imread(rf[0]), mRx, mRy, cv2.INTER_LINEAR)
    both = np.hstack([il, ir])
    for y in range(0, both.shape[0], 40):
        cv2.line(both, (0, y), (both.shape[1], y), (0, 255, 0), 1)
    check = os.path.splitext(a.out)[0] + "_rectify_check.png"
    cv2.imwrite(check, both)
    print(f"Cek visual rectifikasi -> {check} (garis hijau harus melewati titik yang sama di kiri & kanan)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--cols", type=int, default=9, help="sudut dalam horizontal")
        sp.add_argument("--rows", type=int, default=6, help="sudut dalam vertikal")

    c = sub.add_parser("capture")
    common(c)
    c.add_argument("--left", default="0")
    c.add_argument("--right", default="1")
    c.add_argument("--out", default="calib_imgs")
    c.set_defaults(fn=cmd_capture)

    k = sub.add_parser("calibrate")
    common(k)
    k.add_argument("--dir", default="calib_imgs")
    k.add_argument("--square", type=float, required=True, help="ukuran kotak (mm)")
    k.add_argument("--max-err", type=float, default=1.0, help="buang view dengan error > px ini")
    k.add_argument("--out", default="stereo_calib.npz")
    k.set_defaults(fn=cmd_calibrate)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()