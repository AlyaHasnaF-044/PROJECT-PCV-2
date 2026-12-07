
import argparse

import cv2
import numpy as np

from stereo_utils import (Rectifier, StereoVideo, fit_for_display, hsv_mask, load_hsv, load_params,
                          put_text, save_hsv)

NAMES = ["H_low", "H_high", "S_low", "S_high", "V_low", "V_high"]
MAXS = [179, 179, 255, 255, 255, 255]
state = {"click": None}


def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        state["click"] = (x, y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--frame", type=int, default=None)
    args = ap.parse_args()

    rect = Rectifier(load_params())
    vid = StereoVideo(args.video)
    n = max(vid.frame_count, 1)
    lower, upper = load_hsv()
    init = [lower[0], upper[0], lower[1], upper[1], lower[2], upper[2]]

    cv2.namedWindow("Kontrol HSV", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Kontrol HSV", 500, 300)
    cv2.createTrackbar("frame", "Kontrol HSV", args.frame if args.frame is not None else n // 2, n - 1, lambda v: None)
    for name, mx, v in zip(NAMES, MAXS, init):
        cv2.createTrackbar(name, "Kontrol HSV", int(v), mx, lambda v: None)
    cv2.namedWindow("Gambar")
    cv2.setMouseCallback("Gambar", on_mouse)

    last_idx, img = None, None
    while True:
        idx = cv2.getTrackbarPos("frame", "Kontrol HSV")
        if idx != last_idx:
            vid.seek(idx)
            ok, l, r = vid.read()
            if not ok:
                break
            img, _ = rect.rectify(l, r)
            last_idx = idx
        disp_img, s = fit_for_display(img, 1100, 650)

        if state["click"] is not None:
            x, y = int(state["click"][0] / s), int(state["click"][1] / s)
            state["click"] = None
            patch = cv2.cvtColor(img[max(0, y - 3):y + 4, max(0, x - 3):x + 4], cv2.COLOR_BGR2HSV)
            h, sat, val = [int(np.median(patch[..., i])) for i in range(3)]
            print(f"HSV di ({x},{y}) = ({h}, {sat}, {val})")
            vals = [(h - 12) % 180, (h + 12) % 180, max(0, sat - 70), 255, max(0, val - 80), 255]
            for name, v in zip(NAMES, vals):
                cv2.setTrackbarPos(name, "Kontrol HSV", int(v))

        v = [cv2.getTrackbarPos(nm, "Kontrol HSV") for nm in NAMES]
        lower, upper = [v[0], v[2], v[4]], [v[1], v[3], v[5]]
        mask = hsv_mask(img, lower, upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        mask_disp, _ = fit_for_display(mask, 1100, 650)
        put_text(disp_img, "klik objek | s = simpan | q = keluar", (10, 30), 0.7)
        cv2.imshow("Gambar", disp_img)
        cv2.imshow("Mask", mask_disp)

        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            save_hsv(lower, upper)
            print(f"Disimpan: lower={lower} upper={upper} -> data/hsv_range.json")
    vid.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
