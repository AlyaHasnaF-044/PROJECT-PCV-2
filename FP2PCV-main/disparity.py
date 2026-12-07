
import argparse
import os

import cv2
import numpy as np

import config as C
from stereo_utils import (Rectifier, StereoVideo, colorize_disparity, compute_disparity, create_sgbm,
                          ensure_dirs, fit_for_display, load_params, load_sgbm_params, put_text,
                          save_sgbm_params)

TRACKBARS = [  # (nama, key param, maks, konversi slider->nilai, nilai->slider)
    ("numDisp x16", "numDisparities", 16, lambda v: max(1, v) * 16, lambda p: p // 16),
    ("blockSize", "blockSize", 25, lambda v: max(1, v) | 1, lambda p: p),
    ("minDisparity", "minDisparity", 64, lambda v: v, lambda p: p),
    ("uniqueness", "uniquenessRatio", 30, lambda v: v, lambda p: p),
    ("speckleWin", "speckleWindowSize", 300, lambda v: v, lambda p: p),
    ("speckleRange", "speckleRange", 10, lambda v: v, lambda p: p),
    ("disp12MaxDiff", "disp12MaxDiff", 25, lambda v: v, lambda p: p),
    ("preFilterCap", "preFilterCap", 63, lambda v: max(1, v), lambda p: p),
]

state = {"click": None}


def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        state["click"] = (x, y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--frame", type=int, default=None)
    args = ap.parse_args()
    ensure_dirs()

    rect = Rectifier(load_params())
    print(f"f = {rect.f:.1f} px, baseline B = {rect.baseline_mm:.1f} mm")
    vid = StereoVideo(args.video)
    n = max(vid.frame_count, 1)
    params = load_sgbm_params()

    cv2.namedWindow("Kontrol", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Kontrol", 500, 420)
    cv2.createTrackbar("frame", "Kontrol", args.frame if args.frame is not None else n // 2, n - 1, lambda v: None)
    for name, key, mx, _, inv in TRACKBARS:
        cv2.createTrackbar(name, "Kontrol", int(min(inv(params[key]), mx)), mx, lambda v: None)
    cv2.namedWindow("Disparity")
    cv2.setMouseCallback("Disparity", on_mouse)

    last_key, last_frame_idx = None, None
    lr = rr = disp = Z = None
    click_info = None
    while True:
        fidx = cv2.getTrackbarPos("frame", "Kontrol")
        if fidx != last_frame_idx:
            vid.seek(fidx)
            ok, l, r = vid.read()
            if not ok:
                print("Frame gagal dibaca")
                break
            lr, rr = rect.rectify(l, r)
            last_frame_idx, last_key = fidx, None

        for name, key, _, conv, _ in TRACKBARS:
            params[key] = conv(cv2.getTrackbarPos(name, "Kontrol"))
        pkey = tuple(sorted(params.items()))
        if pkey != last_key:
            sgbm = create_sgbm(params)
            disp = compute_disparity(sgbm, lr, rr)
            Z = rect.depth_from_disparity(disp)
            last_key = pkey

        color = colorize_disparity(disp)
        view = np.hstack([lr, color])
        w = lr.shape[1]
        dview, s = fit_for_display(view)

        if state["click"] is not None:
            cx, cy = state["click"]
            state["click"] = None
            x, y = int(cx / s), int(cy / s)
            if x >= w:
                x -= w
            win = Z[max(0, y - 4):y + 5, max(0, x - 4):x + 5]
            zval = np.nanmedian(win) if np.isfinite(win).any() else float("nan")
            dval = disp[y, x]
            click_info = (x, y, zval, dval)
            print(f"Titik ({x},{y}): disparity = {dval:.2f} px, Z = {zval / 10:.1f} cm")

        if click_info is not None:
            x, y, zval, dval = click_info
            for ox in (0, w):
                cv2.drawMarker(dview, (int((x + ox) * s), int(y * s)), (255, 255, 255), cv2.MARKER_CROSS, 20, 2)
            txt = f"d={dval:.1f}px  Z={zval / 10:.1f} cm" if np.isfinite(zval) else "disparity tidak valid"
            put_text(dview, txt, (10, 30), 0.8, (0, 255, 255))
        put_text(dview, "klik = ukur jarak | s = simpan | q = keluar", (10, dview.shape[0] - 15), 0.6)
        cv2.imshow("Disparity", dview)

        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            save_sgbm_params(params)
            cv2.imwrite(os.path.join(C.RESULTS_DIR, "disparity_map.png"), color)
            cv2.imwrite(os.path.join(C.RESULTS_DIR, "disparity_left_rectified.png"), lr)
            cv2.imwrite(os.path.join(C.RESULTS_DIR, "disparity_side_by_side.png"), view)
            print(f"Parameter disimpan ke {C.SGBM_FILE}: {params}")
            print("Gambar disimpan ke results/disparity_*.png")

    vid.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
