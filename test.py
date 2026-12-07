
import argparse
import time

import cv2
import numpy as np

import config as C
from stereo_utils import StereoCamera, ensure_dirs, fit_for_display, put_text


def scan():
    api = cv2.CAP_DSHOW if C.USE_DSHOW else cv2.CAP_ANY
    print("Mencari kamera (index 0-6)...")
    for i in range(7):
        cap = cv2.VideoCapture(i, api)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 2560)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 960)
            ok, frame = cap.read()
            if ok:
                h, w = frame.shape[:2]
                note = "  <- kemungkinan stereo side-by-side (lebar ~2x tinggi atau lebih)" if w / h > 2.2 else ""
                print(f"  index {i}: OK, resolusi maksimum yang didapat {w}x{h}{note}")
            else:
                print(f"  index {i}: terbuka tapi tidak bisa membaca frame")
        cap.release()
    print("Isi CAM_INDEX / FRAME_WIDTH / FRAME_HEIGHT di config.py sesuai hasil di atas.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", action="store_true")
    args = ap.parse_args()
    if args.scan:
        scan()
        return

    ensure_dirs()
    cam = StereoCamera()
    ok, l, r = cam.read()
    if not ok:
        raise SystemExit("Gagal membaca frame dari kamera.")
    print(f"Ukuran tiap kamera: {l.shape[1]}x{l.shape[0]}  (mode {C.CAMERA_MODE})")
    print(f"FPS dilaporkan kamera: {cam.reported_fps():.1f}")

    t_prev, fps = time.time(), 0.0
    while True:
        ok, l, r = cam.read()
        if not ok:
            print("Frame gagal dibaca.")
            break
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
        t_prev = now

        view = np.hstack([l, r])
        put_text(view, "KIRI", (20, 40), 1.0, (0, 255, 0))
        put_text(view, "KANAN", (l.shape[1] + 20, 40), 1.0, (0, 255, 255))
        put_text(view, f"{l.shape[1]}x{l.shape[0]}  {fps:.1f} fps", (20, view.shape[0] - 20))
        disp, _ = fit_for_display(view)
        cv2.imshow("Tes Kamera Stereo (q = keluar, s = screenshot)", disp)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            path = f"{C.RESULTS_DIR}/test_camera.png"
            cv2.imwrite(path, np.hstack([l, r]))
            print("Disimpan:", path)
    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
