
import argparse
import os

import cv2
import numpy as np

import config as C
from stereo_utils import (Rectifier, StereoVideo, draw_epipolar_lines, ensure_dirs, find_corners,
                          list_calib_pairs, load_params, put_text)


def y_errors(l, r):
    okl, cl = find_corners(l)
    okr, cr = find_corners(r)
    if not (okl and okr):
        return None, None, None
    if float(np.dot(cl[-1, 0] - cl[0, 0], cr[-1, 0] - cr[0, 0])) < 0:
        cr = cr[::-1].copy()
    return np.abs(cl[:, 0, 1] - cr[:, 0, 1]), cl, cr


def draw_matches(l, r, cl, cr, title, lines=True):
    vl = draw_epipolar_lines(l) if lines else l.copy()
    vr = draw_epipolar_lines(r) if lines else r.copy()
    view = np.hstack([vl, vr])
    w = l.shape[1]
    rng = np.random.default_rng(0)
    if cl is not None:
        idx = np.linspace(0, len(cl) - 1, 8).astype(int)
        for i in idx:
            color = tuple(int(c) for c in rng.integers(60, 255, 3))
            p1 = (int(cl[i, 0, 0]), int(cl[i, 0, 1]))
            p2 = (int(cr[i, 0, 0]) + w, int(cr[i, 0, 1]))
            cv2.circle(view, p1, 6, color, -1)
            cv2.circle(view, p2, 6, color, -1)
            cv2.line(view, p1, p2, color, 1, cv2.LINE_AA)
    put_text(view, title, (20, 40), 1.0, (0, 255, 255))
    return view


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=None)
    ap.add_argument("--frame", type=int, default=None, help="index frame video (default: tengah)")
    args = ap.parse_args()
    ensure_dirs()

    rect = Rectifier(load_params())
    pairs = list_calib_pairs()
    before_all, after_all, example = [], [], None

    print(f"Memeriksa {len(pairs)} pasang foto kalibrasi ...")
    for lp, rp in pairs:
        l, r = cv2.imread(lp), cv2.imread(rp)
        eb, cbl, cbr = y_errors(l, r)
        lr, rr = rect.rectify(l, r)
        ea, cal, car = y_errors(lr, rr)
        if eb is None or ea is None:
            continue
        before_all.append(eb)
        after_all.append(ea)
        print(f"  {os.path.basename(lp):18s} sebelum: {eb.mean():6.2f} px   sesudah: {ea.mean():5.2f} px")
        if example is None:
            example = (l, r, cbl, cbr, lr, rr, cal, car, eb.mean(), ea.mean())

    lines = ["=== CEK RECTIFICATION (|y_kiri - y_kanan| corner chessboard) ==="]
    if before_all:
        b = np.concatenate(before_all)
        a = np.concatenate(after_all)
        lines += [f"Jumlah pasangan dicek : {len(before_all)}  ({a.size} titik)",
                  f"SEBELUM rectification: rata-rata {b.mean():.3f} px, maksimum {b.max():.3f} px",
                  f"SESUDAH rectification: rata-rata {a.mean():.3f} px, maksimum {a.max():.3f} px"]
        l, r, cbl, cbr, lr, rr, cal, car, mb, ma = example
        img_b = draw_matches(l, r, cbl, cbr, f"SEBELUM rectify  (rata2 selisih y = {mb:.2f} px)")
        img_a = draw_matches(lr, rr, cal, car, f"SESUDAH rectify  (rata2 selisih y = {ma:.2f} px)")
        cv2.imwrite(os.path.join(C.RESULTS_DIR, "rectify_before.png"), img_b)
        cv2.imwrite(os.path.join(C.RESULTS_DIR, "rectify_after.png"), img_a)
    else:
        lines.append("Tidak ada pasangan dengan chessboard terdeteksi.")

    if args.video:
        vid = StereoVideo(args.video)
        idx = args.frame if args.frame is not None else vid.frame_count // 2
        vid.seek(idx)
        ok, l, r = vid.read()
        if ok:
            lr, rr = rect.rectify(l, r)
            view = np.hstack([draw_epipolar_lines(lr), draw_epipolar_lines(rr)])
            put_text(view, f"Frame video #{idx} setelah rectification", (20, 40), 1.0, (0, 255, 255))
            cv2.imwrite(os.path.join(C.RESULTS_DIR, "rectify_video_frame.png"), view)
            raw = np.hstack([draw_epipolar_lines(l), draw_epipolar_lines(r)])
            put_text(raw, f"Frame video #{idx} SEBELUM rectification", (20, 40), 1.0, (0, 255, 255))
            cv2.imwrite(os.path.join(C.RESULTS_DIR, "rectify_video_frame_raw.png"), raw)
            lines.append(f"Frame video #{idx} disimpan ke results/rectify_video_frame.png")

    report = "\n".join(lines)
    print("\n" + report)
    with open(os.path.join(C.RESULTS_DIR, "rectify_check.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print("\nGambar tersimpan di folder results/. Lanjut: python 06_tune_disparity.py --video <video>")


if __name__ == "__main__":
    main()
