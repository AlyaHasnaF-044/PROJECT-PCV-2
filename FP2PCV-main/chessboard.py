
import os
import time

import cv2
import numpy as np

import config as C
from stereo_utils import StereoCamera, ensure_dirs, find_corners, fit_for_display, put_text


def preview_detect(img, scale=0.5):
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, corners = find_corners(small, fast=True)
    if ok:
        corners = corners / scale
    return ok, corners


def main():
    ensure_dirs()
    cam = StereoCamera()
    count = len([f for f in os.listdir(C.CALIB_LEFT_DIR) if f.endswith(".png")])
    print(f"Sudah ada {count} pasang foto. Foto baru akan ditambahkan.")
    flash_until = 0.0

    while True:
        ok, l, r = cam.read()
        if not ok:
            print("Frame gagal dibaca.")
            break
        okl, cl = preview_detect(l)
        okr, cr = preview_detect(r)

        vl, vr = l.copy(), r.copy()
        if okl:
            cv2.drawChessboardCorners(vl, C.CHESSBOARD_SIZE, cl, True)
        if okr:
            cv2.drawChessboardCorners(vr, C.CHESSBOARD_SIZE, cr, True)
        view = np.hstack([vl, vr])
        put_text(view, f"KIRI: {'OK' if okl else 'tidak terdeteksi'}", (20, 40), 0.9,
                 (0, 255, 0) if okl else (0, 0, 255))
        put_text(view, f"KANAN: {'OK' if okr else 'tidak terdeteksi'}", (l.shape[1] + 20, 40), 0.9,
                 (0, 255, 0) if okr else (0, 0, 255))
        put_text(view, f"Tersimpan: {count} pasang  |  SPASI=simpan  q=selesai", (20, view.shape[0] - 20), 0.8)
        if time.time() < flash_until:
            cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1), (255, 255, 255), 25)

        disp, _ = fit_for_display(view)
        cv2.imshow("Capture Chessboard", disp)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key in (ord(" "), ord("f")):
            if key == ord(" "):
                # verifikasi di resolusi penuh
                okl_full, _ = find_corners(l)
                okr_full, _ = find_corners(r)
                if not (okl_full and okr_full):
                    print("  Chessboard belum terdeteksi di kedua kamera -> tidak disimpan.")
                    continue
            name = f"{count:03d}.png"
            cv2.imwrite(os.path.join(C.CALIB_LEFT_DIR, "left_" + name), l)
            cv2.imwrite(os.path.join(C.CALIB_RIGHT_DIR, "right_" + name), r)
            count += 1
            flash_until = time.time() + 0.25
            print(f"  Disimpan pasangan #{count}")

    cam.release()
    cv2.destroyAllWindows()
    print(f"Total {count} pasang foto di calibration/images/. Lanjut: python 03_calibrate.py")


if __name__ == "__main__":
    main()
