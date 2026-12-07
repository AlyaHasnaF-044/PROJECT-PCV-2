
import argparse
import csv
import json
import os
import time
from collections import deque

import cv2
import numpy as np

import config as C
from stereo_utils import (Rectifier, StereoVideo, colorize_disparity, compute_disparity, create_sgbm,
                          ensure_dirs, fit_for_display, hsv_mask, load_hsv, load_params, load_sgbm_params,
                          put_text, robust_median)


def odd(n):
    n = int(n)
    return n if n % 2 else n + 1


def largest_contour(mask, min_area):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    return c if cv2.contourArea(c) >= min_area else None


class Measurer:
    def __init__(self, args):
        self.args = args
        self.rect = Rectifier(load_params())
        self.sgbm = create_sgbm(load_sgbm_params())
        self.hsv_lower, self.hsv_upper = load_hsv()
        self.f = self.rect.f
        self.bgsub = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=C.BG_VAR_THRESHOLD, detectShadows=True)
        w, h = self.rect.size
        self.W, self.H = w, h
        k = odd(max(3, w // 256))
        self.k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        self.k_big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(k * 4), odd(k * 4)))
        self.hist_h = deque(maxlen=15)

    # ---------------- segmentasi ----------------
    def _blur(self, img):
        return cv2.GaussianBlur(img, (5, 5), 0)

    def train_background(self, lr):
        self.bgsub.apply(self._blur(lr), learningRate=-1)

    def person_mask(self, lr, Z):
        seg = self.args.seg
        zmin, zmax = self.args.zmin * 10.0, self.args.zmax * 10.0
        if seg in ("bg", "both"):
            fg = self.bgsub.apply(self._blur(lr), learningRate=0)
            m = np.where(fg == 255, 255, 0).astype(np.uint8)        # 127 = bayangan -> dibuang
            if seg == "both":
                m[np.isfinite(Z) & ((Z > zmax) | (Z < zmin))] = 0
        else:  # depth
            m = np.where(np.isfinite(Z) & (Z > zmin) & (Z < zmax), 255, 0).astype(np.uint8)
        m = cv2.medianBlur(m, 5)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.k_small)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self.k_big)
        cnt = largest_contour(m, C.MIN_PERSON_AREA * self.W * self.H)
        if cnt is None:
            return None, None
        mask = np.zeros_like(m)
        cv2.drawContours(mask, [cnt], -1, 255, -1)
        return mask, cnt

    def object_mask(self, lr, person_bbox):
        m = hsv_mask(lr, self.hsv_lower, self.hsv_upper)
        if person_bbox is not None:
            x, y, w, h = person_bbox
            region = np.zeros_like(m)
            ex, ey = int(0.3 * w), int(0.05 * h)
            region[max(0, y - ey):y + h + ey, max(0, x - ex):x + w + ex] = 255
            m = cv2.bitwise_and(m, region)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.k_small)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self.k_small, iterations=2)
        cnt = largest_contour(m, C.MIN_OBJECT_AREA * self.W * self.H)
        if cnt is None:
            return None, None
        mask = np.zeros_like(m)
        cv2.drawContours(mask, [cnt], -1, 255, -1)
        return mask, cnt

    # ---------------- pengukuran 1 frame ----------------
    def process(self, l, r, idx, t):
        lr, rr = self.rect.rectify(l, r)
        disp = compute_disparity(self.sgbm, lr, rr)
        Z = self.rect.depth_from_disparity(disp)  # mm
        res = dict(frame=idx, time_s=round(t, 3), person=0, y_top=-1, y_bot=-1, cut=0,
                   person_distance_cm=np.nan, person_height_cm=np.nan,
                   object=0, object_distance_cm=np.nan, object_width_cm=np.nan, object_height_cm=np.nan,
                   object_z_source="")

        pmask, pcnt = self.person_mask(lr, Z)
        pbbox = cv2.boundingRect(pcnt) if pcnt is not None else None
        omask, ocnt = (None, None) if self.args.no_object else self.object_mask(lr, pbbox)

        # ---- orang ----
        if pmask is not None:
            x, y, w, h = pbbox
            rows = np.count_nonzero(pmask, axis=1)
            ys = np.where(rows >= max(3, 0.02 * w))[0]
            if ys.size:
                y_top, y_bot = int(ys[0]), int(ys[-1])
                hh = y_bot - y_top
                torso = pmask.copy()
                torso[:y_top + int(0.15 * hh)] = 0
                torso[y_top + int(0.55 * hh):] = 0
                if omask is not None:
                    torso[cv2.dilate(omask, self.k_big) > 0] = 0
                zp = robust_median(Z[torso > 0])
                if not np.isfinite(zp):
                    zp = robust_median(Z[pmask > 0])
                cut = int(y_top <= 2 or y_bot >= self.H - 3)
                res.update(person=1, y_top=y_top, y_bot=y_bot, cut=cut)
                if np.isfinite(zp):
                    res["person_distance_cm"] = zp / 10.0
                    res["person_height_cm"] = (hh + 1) * zp / self.f / 10.0

        # ---- objek ----
        obox = None
        if omask is not None:
            (cx, cy), _, _ = rect = cv2.minAreaRect(ocnt)
            obox = cv2.boxPoints(rect)
            zmin, zmax = self.args.zmin * 10.0, self.args.zmax * 10.0
            Z_obj = np.where((Z >= zmin) & (Z <= zmax), Z, np.nan)
            inner = cv2.erode(omask, self.k_small, iterations=2)
            zo = robust_median(Z_obj[inner > 0], min_count=20)
            if not np.isfinite(zo):
                inner = cv2.erode(omask, self.k_small, iterations=1)
                zo = robust_median(Z_obj[inner > 0], min_count=15)
            src = "objek"
            if not np.isfinite(zo) and np.isfinite(res["person_distance_cm"]):
                zo, src = res["person_distance_cm"] * 10.0, "badan"
            s1 = obox[1] - obox[0]
            s2 = obox[2] - obox[1]
            l1, l2 = float(np.hypot(*s1)), float(np.hypot(*s2))
            horiz, vert = (l1, l2) if abs(s1[0]) >= abs(s1[1]) else (l2, l1)
            res.update(object=1, object_z_source=src)
            if np.isfinite(zo):
                res["object_distance_cm"] = zo / 10.0
                res["object_width_cm"] = horiz * zo / self.f / 10.0
                res["object_height_cm"] = vert * zo / self.f / 10.0

        vis = self.annotate(lr, disp, res, pcnt, pbbox, obox)
        return res, vis, disp

    # ---------------- anotasi ----------------
    def annotate(self, lr, disp, res, pcnt, pbbox, obox):
        vis = lr.copy()
        sc = max(0.5, self.W / 1600)
        if pcnt is not None:
            cv2.drawContours(vis, [pcnt], -1, (0, 255, 0), 2)
            x, y, w, h = pbbox
            yt, yb = res["y_top"], res["y_bot"]
            xr = min(self.W - 10, x + w + 15)
            cv2.line(vis, (x, yt), (xr, yt), (0, 255, 255), 2)
            cv2.line(vis, (x, yb), (xr, yb), (0, 255, 255), 2)
            cv2.arrowedLine(vis, (xr, (yt + yb) // 2), (xr, yt), (0, 255, 255), 2, tipLength=0.05)
            cv2.arrowedLine(vis, (xr, (yt + yb) // 2), (xr, yb), (0, 255, 255), 2, tipLength=0.05)
            if np.isfinite(res["person_height_cm"]):
                put_text(vis, f"{res['person_height_cm']:.1f} cm", (min(xr + 8, self.W - 160), (yt + yb) // 2),
                         0.9 * sc, (0, 255, 255))
        if obox is not None:
            cv2.drawContours(vis, [obox.astype(np.int32)], -1, (255, 0, 255), 3)
            if np.isfinite(res["object_width_cm"]):
                bx, by = int(obox[:, 0].min()), int(obox[:, 1].min())
                put_text(vis, f"{res['object_width_cm']:.1f} x {res['object_height_cm']:.1f} cm",
                         (bx, max(25, by - 10)), 0.8 * sc, (255, 0, 255))

        if np.isfinite(res["person_height_cm"]) and not res["cut"]:
            self.hist_h.append(res["person_height_cm"])
        lines = [f"Frame {res['frame']}  t={res['time_s']:.2f}s"]
        if res["person"]:
            hs = f"{np.median(self.hist_h):.1f}" if self.hist_h else "-"
            lines.append(f"Tinggi orang : {res['person_height_cm']:.1f} cm (median {hs})")
            lines.append(f"Jarak orang  : {res['person_distance_cm']:.1f} cm")
            if res["cut"]:
                lines.append("! kepala/kaki terpotong frame")
        else:
            lines.append("Orang tidak terdeteksi")
        if res["object"]:
            lines.append(f"Objek (LxT)  : {res['object_width_cm']:.1f} x {res['object_height_cm']:.1f} cm")
            lines.append(f"Jarak objek  : {res['object_distance_cm']:.1f} cm")
        y0 = int(35 * sc)
        for i, s in enumerate(lines):
            put_text(vis, s, (12, y0 + i * int(32 * sc)), 0.75 * sc)

        # inset disparity map di pojok kanan atas
        dc = colorize_disparity(disp)
        iw = self.W // 4
        ih = int(dc.shape[0] * iw / dc.shape[1])
        inset = cv2.resize(dc, (iw, ih))
        vis[5:5 + ih, self.W - iw - 5:self.W - 5] = inset
        cv2.rectangle(vis, (self.W - iw - 5, 5), (self.W - 5, 5 + ih), (255, 255, 255), 1)
        return vis


def open_writer(base, fps, size):
    path = base + ".mp4"
    wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if wr.isOpened():
        return wr, path
    path = base + ".avi"
    return cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, size), path


def stat(rows, key, extra=lambda r: True):
    v = np.array([r[key] for r in rows if extra(r) and np.isfinite(r[key])], np.float64)
    if v.size == 0:
        return None, None, 0
    return float(np.median(v)), float(np.std(v)), int(v.size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--label", default="depan", help="nama hasil, mis. depan / samping / jarak2m")
    ap.add_argument("--bg-frames", type=int, default=30, help="jumlah frame awal (area kosong) untuk background")
    ap.add_argument("--no-bg-train", action="store_true", help="jangan pakai frame awal sbg background (pakai --seg depth)")
    ap.add_argument("--seg", choices=["bg", "both", "depth"], default="both",
                    help="segmentasi orang: bg=background subtraction, depth=rentang jarak, both=keduanya")
    ap.add_argument("--zmin", type=float, default=50, help="jarak minimum orang (cm) untuk seg depth/both")
    ap.add_argument("--zmax", type=float, default=450, help="jarak maksimum orang (cm) untuk seg depth/both")
    ap.add_argument("--step", type=int, default=2, help="proses tiap n frame (lebih cepat)")
    ap.add_argument("--t0", type=float, default=None, help="awal rentang ringkasan (detik)")
    ap.add_argument("--t1", type=float, default=None, help="akhir rentang ringkasan (detik)")
    ap.add_argument("--segment", action="append", default=[],
                    help="ringkasan tambahan dalam 1 kali proses, format label:t0:t1 (mis. samping:12:17)")
    ap.add_argument("--no-object", action="store_true")
    ap.add_argument("--show", action="store_true", help="tampilkan proses secara live")
    args = ap.parse_args()
    if args.no_bg_train and args.seg != "depth":
        args.seg = "depth"
    ensure_dirs()

    m = Measurer(args)
    vid = StereoVideo(args.video)
    fps = vid.fps
    print(f"Video: {args.video}  ({vid.frame_count} frame, {fps:.1f} fps)")
    print(f"f = {m.f:.1f} px, baseline = {m.rect.baseline_mm:.1f} mm, HSV objek = {m.hsv_lower}..{m.hsv_upper}")

    idx = 0
    if args.seg in ("bg", "both"):
        print(f"Melatih background dari {args.bg_frames} frame pertama (area harus KOSONG) ...")
        for _ in range(args.bg_frames):
            ok, l, r = vid.read()
            if not ok:
                break
            lr, _ = m.rect.rectify(l, r)
            m.train_background(lr)
            idx += 1

    base = os.path.join(C.RESULTS_DIR, f"{args.label}_output")
    writer, out_path = open_writer(base, max(1.0, fps / args.step), (m.W, m.H))
    rows, t_start = [], time.time()
    while True:
        ok, l, r = vid.read()
        if not ok:
            break
        cur = idx
        idx += 1
        if (cur % args.step) != 0:
            continue
        res, vis, _ = m.process(l, r, cur, cur / fps)
        rows.append(res)
        writer.write(vis)
        if len(rows) % 20 == 0:
            print(f"  frame {cur}/{vid.frame_count}  ({time.time() - t_start:.0f} s)")
        if args.show:
            dv, _ = fit_for_display(vis, 1280, 720)
            cv2.imshow("Pengukuran (q = berhenti)", dv)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    writer.release()
    cv2.destroyAllWindows()

    # ---------------- simpan CSV ----------------
    csv_path = os.path.join(C.RESULTS_DIR, f"{args.label}_frames.csv")
    if rows:
        with open(csv_path, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            for r_ in rows:
                wr.writerow({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r_.items()})

    # ---------------- ringkasan per detik ----------------
    print("\nRingkasan per detik (pakai untuk memilih --t0 / --t1):")
    print("  detik | tinggi orang | jarak orang | objek L x T     | jarak objek")
    for sec in range(int(max([r_["time_s"] for r_ in rows], default=0)) + 1):
        rs = [r_ for r_ in rows if sec <= r_["time_s"] < sec + 1]
        hp, _, _ = stat(rs, "person_height_cm", lambda r_: not r_["cut"])
        dp, _, _ = stat(rs, "person_distance_cm")
        ow, _, _ = stat(rs, "object_width_cm")
        oh, _, _ = stat(rs, "object_height_cm")
        do, _, _ = stat(rs, "object_distance_cm")
        fmt = lambda v: f"{v:6.1f}" if v is not None else "     -"
        print(f"  {sec:5d} |   {fmt(hp)} cm  |  {fmt(dp)} cm  | {fmt(ow)} x {fmt(oh)} | {fmt(do)} cm")

    # ---------------- ringkasan akhir (mendukung 1 atau banyak segmen sekaligus) ----------------
    def parse_opt_float(s):
        return None if s in ("", "none", "None") else float(s)

    segments = [(args.label, args.t0, args.t1)]
    for spec in args.segment:
        parts = spec.split(":")
        if len(parts) != 3:
            raise SystemExit(f"Format --segment salah: '{spec}'. Gunakan label:t0:t1, mis. samping:12:17")
        segments.append((parts[0], parse_opt_float(parts[1]), parse_opt_float(parts[2])))

    fmt = lambda v, s: f"{v:.1f} cm (std {s:.1f})" if v is not None else "tidak terdeteksi"
    saved_summaries = []
    for seg_label, t0, t1 in segments:
        sel = [r_ for r_ in rows if (t0 is None or r_["time_s"] >= t0)
               and (t1 is None or r_["time_s"] <= t1)]
        hp, hs, hn = stat(sel, "person_height_cm", lambda r_: not r_["cut"])
        dp, ds, dn = stat(sel, "person_distance_cm")
        ow, ows, on = stat(sel, "object_width_cm")
        oh, ohs, _ = stat(sel, "object_height_cm")
        do, dos, _ = stat(sel, "object_distance_cm")
        summary = dict(label=seg_label, video=os.path.basename(args.video), t0=t0, t1=t1,
                       frames_processed=len(sel), f_px=m.f, baseline_mm=m.rect.baseline_mm,
                       person_height_cm=hp, person_height_std_cm=hs, person_frames=hn,
                       person_distance_cm=dp, person_distance_std_cm=ds,
                       object_width_cm=ow, object_width_std_cm=ows, object_height_cm=oh, object_height_std_cm=ohs,
                       object_distance_cm=do, object_distance_std_cm=dos, object_frames=on)
        sum_path = os.path.join(C.RESULTS_DIR, f"summary_{seg_label}.json")
        with open(sum_path, "w") as f:
            json.dump(summary, f, indent=2)
        saved_summaries.append(sum_path)

        rng = f"{t0 if t0 is not None else 'awal'} s - {t1 if t1 is not None else 'akhir'} s"
        print(f"\n=== HASIL [{seg_label}]  rentang {rng}, {len(sel)} frame ===")
        print(f"Tinggi orang     : {fmt(hp, hs)}")
        print(f"Jarak orang      : {fmt(dp, ds)}")
        print(f"Objek horizontal : {fmt(ow, ows)}")
        print(f"Objek vertikal   : {fmt(oh, ohs)}")
        print(f"Jarak objek      : {fmt(do, dos)}")

        cand = [r_ for r_ in sel if np.isfinite(r_["person_height_cm"]) and not r_["cut"]]
        if cand and hp is not None:
            best = min(cand, key=lambda r_: abs(r_["person_height_cm"] - hp) + (0 if r_["object"] else 1000))
            vid.seek(best["frame"])
            ok, l, r = vid.read()
            if ok:
                _, vis, disp = m.process(l, r, best["frame"], best["frame"] / fps)
                cv2.imwrite(os.path.join(C.RESULTS_DIR, f"{seg_label}_snapshot.png"), vis)
                cv2.imwrite(os.path.join(C.RESULTS_DIR, f"{seg_label}_disparity.png"), colorize_disparity(disp))
    vid.release()
    print(f"\nTersimpan: {out_path}, {csv_path}, " + ", ".join(os.path.basename(p) for p in saved_summaries))


if __name__ == "__main__":
    main()
