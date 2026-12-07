#!/usr/bin/env python3
"""
measure.py - Ukur tinggi badan + benda yang dipegang (jarak, tinggi, lebar, panjang)
             dengan STEREO camera dan dibandingkan dengan SINGLE camera. Menampilkan FPS.
             Hanya OpenCV + NumPy (tanpa YOLO / deep learning).

Cara kerja:
  1) Beberapa frame pertama = ADEGAN KOSONG (belum ada orang) -> dipakai sbg model latar. Tekan 'b' utk ulang.
  2) Orang = blob foreground terbesar (selisih terhadap latar + morfologi).
  3) Tinggi badan = (kepala -> kaki dalam piksel) * Z / f, Z dari disparitas stereo di area badan.
  4) Benda yang dipegang = bagian siluet yang LEBIH DEKAT ke kamera daripada badan (>= --item-gap cm)
     dan lebih lebar dari lengan (--item-min cm, supaya lengan tidak ikut terdeteksi).

Contoh:
  python measure.py --calib stereo_calib.npz --left 0 --right 1 --mode both
  python measure.py --calib stereo_calib.npz --left kiri.mp4 --right kanan.mp4 --mode both
  python measure.py --calib stereo_calib.npz --sbs video_sbs.mp4 --gt-height 170 --ref-height 165

Tombol: q = keluar, d = peta disparitas, b = ambil ulang latar (pastikan adegan kosong)

Catatan:
  - Kiri gambar selebar (num-disp / scale) piksel tidak punya disparitas (batas SGBM): berdirilah di kanan area itu.
  - Mono butuh ASUMSI tinggi (--ref-height); benda yang dipegang hanya bisa diukur dengan stereo.
"""
import argparse
import csv
import sys
import time
from collections import deque

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# Deteksi orang: background subtraction + morfologi (OpenCV + NumPy saja)
# --------------------------------------------------------------------------- #
class PersonDetector:
    def __init__(self, bg_frames=30, thresh=30, min_area=0.01):
        self.bg_frames, self.thresh, self.min_area = bg_frames, thresh, min_area
        self.reset()

    def reset(self):
        self.acc, self.n, self.bg = None, 0, None

    @property
    def learning(self):
        return self.bg is None

    @staticmethod
    def _blur(img):
        return cv2.GaussianBlur(img, (5, 5), 0).astype(np.float32)

    def learn(self, img):
        f = self._blur(img)
        self.acc = f if self.acc is None else self.acc + f
        self.n += 1
        if self.n >= self.bg_frames:
            self.bg = self.acc / self.n

    def detect(self, img):
        """Return (mask uint8 0/255, (x, y, w, h)) of the largest foreground blob, or (None, None)."""
        diff = np.abs(self._blur(img) - self.bg).max(axis=2)
        fg = (diff > self.thresh).astype(np.uint8) * 255
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None, None
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) < self.min_area * fg.shape[0] * fg.shape[1]:
            return None, None
        mask = np.zeros_like(fg)
        cv2.drawContours(mask, [c], -1, 255, -1)  # filled: holes inside the body are closed
        rows = np.flatnonzero((mask > 0).sum(axis=1) >= 3)  # ignore 1-2 px spikes above the head
        if rows.size == 0:
            return None, None
        x, _, w, _ = cv2.boundingRect(c)
        return mask, (x, int(rows[0]), w, int(rows[-1] - rows[0] + 1))


# --------------------------------------------------------------------------- #
# Stereo
# --------------------------------------------------------------------------- #
def make_sgbm(num_disp, block):
    return cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=num_disp, blockSize=block,
        P1=8 * block * block, P2=32 * block * block, disp12MaxDiff=1,
        uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
        preFilterCap=31, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def compute_disparity(sgbm, gl, gr, scale):
    """Disparitas dalam piksel resolusi PENUH (float32). Nilai <= 0 = tidak valid."""
    full = (gl.shape[1], gl.shape[0])
    if scale != 1.0:
        gl = cv2.resize(gl, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        gr = cv2.resize(gr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    d = sgbm.compute(gl, gr).astype(np.float32) / 16.0
    if scale != 1.0:
        d = cv2.resize(d, full, interpolation=cv2.INTER_NEAREST) / scale
    return d


def clip_box(box, W, H):
    x, y, w, h = box
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    return x0, y0, x1, y1


def stereo_measure(disp, mask, box, fx, fy, B_mm, item_gap_cm=15.0, item_min_cm=10.0, min_disp=1.0):
    """Return (body, item). body: dist/height/width/length (cm). item: dist/height/width (cm) + box, or None."""
    H, W = disp.shape
    x0, y0, x1, y1 = clip_box(box, W, H)
    w, h = x1 - x0, y1 - y0
    if w < 10 or h < 10:
        return None, None
    inner = cv2.erode(mask, np.ones((5, 5), np.uint8)) > 0  # skip edge pixels (bad disparity)
    valid = inner & (disp > min_disp)

    # body distance: median disparity of the torso rows (head/legs/arms excluded)
    ty0, ty1 = y0 + int(h * 0.25), y0 + int(h * 0.55)
    tv = valid[ty0:ty1]
    if tv.sum() < 50:
        return None, None
    d_body = float(np.median(disp[ty0:ty1][tv]))
    Z = fx * B_mm / d_body  # mm

    # depth spread of the silhouette around the body (approximate body thickness)
    zs = fx * B_mm / disp[valid]
    zs = zs[np.abs(zs - Z) < 600]
    length = float(np.percentile(zs, 95) - np.percentile(zs, 5)) if zs.size > 50 else np.nan
    body = dict(dist=Z / 10.0, height=h * Z / fy / 10.0, width=w * Z / fx / 10.0, length=length / 10.0)

    # held item: closer than the body by item_gap_cm, wider than an arm (opening removes arms)
    gap = item_gap_cm * 10.0
    d_item = fx * B_mm / max(Z - gap, 1.0)
    cand = np.zeros((H, W), np.uint8)
    ry0, ry1 = y0 + int(h * 0.20), y0 + int(h * 0.85)
    cand[ry0:ry1] = (valid[ry0:ry1] & (disp[ry0:ry1] > d_item)).astype(np.uint8) * 255
    k = max(3, int(item_min_cm * 10.0 * fx / Z))
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    cnts, _ = cv2.findContours(cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    item = None
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) >= k * k * 0.5:
            bx, by, bw, bh = cv2.boundingRect(c)
            m = np.zeros((H, W), np.uint8)
            cv2.drawContours(m, [c], -1, 255, -1)
            di = float(np.median(disp[(m > 0) & valid]))
            Zi = fx * B_mm / di
            item = dict(dist=Zi / 10.0, height=bh * Zi / fy / 10.0, width=bw * Zi / fx / 10.0,
                        box=(bx, by, bw, bh))
    return body, item


# --------------------------------------------------------------------------- #
# Single camera (butuh asumsi tinggi acuan)
# --------------------------------------------------------------------------- #
def mono_measure(box, fx, fy, ref_h_cm, img_shape):
    H, W = img_shape[:2]
    x0, y0, x1, y1 = clip_box(box, W, H)
    w, h = x1 - x0, y1 - y0
    if w < 10 or h < 10:
        return None
    Z_cm = fy * ref_h_cm / h
    return dict(dist=Z_cm, height=ref_h_cm, width=w * Z_cm / fx, length=np.nan)


# --------------------------------------------------------------------------- #
# Tampilan
# --------------------------------------------------------------------------- #
def put(img, text, org, color=(255, 255, 255), scale=0.5, th=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def fmt(m):
    if m is None:
        return "n/a"
    L = "-" if np.isnan(m["length"]) else f"{m['length']:.0f}"
    return f"J{m['dist']:.0f} T{m['height']:.0f} L{m['width']:.0f} P{L}"


def open_src(s):
    if str(s).isdigit():
        # Windows: DirectShow opens faster and honors resolution/FOURCC better than the default MSMF
        cap = cv2.VideoCapture(int(s), cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    else:
        cap = cv2.VideoCapture(s)
    if not cap.isOpened():
        sys.exit(f"Tidak bisa membuka: {s}")
    return cap


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--left", default="0")
    ap.add_argument("--right", default="1")
    ap.add_argument("--sbs", help="video side-by-side (kiri|kanan), menggantikan --left/--right")
    ap.add_argument("--mode", choices=["stereo", "mono", "both"], default="both")
    ap.add_argument("--ref-height", type=float, default=165.0, help="asumsi tinggi orang utk mono (cm)")
    ap.add_argument("--gt-dist", type=float, help="jarak sebenarnya (cm) utk hitung error")
    ap.add_argument("--gt-height", type=float, help="tinggi sebenarnya (cm) utk hitung error")
    ap.add_argument("--num-disp", type=int, default=128, help="kelipatan 16 (pada resolusi setelah scale)")
    ap.add_argument("--block", type=int, default=5)
    ap.add_argument("--scale", type=float, default=1.0, help="skala utk disparitas (0.5 = 2x lebih cepat tapi jarak/tinggi jadi ~3%% kurang akurat)")
    ap.add_argument("--bg-frames", type=int, default=30, help="jumlah frame awal (adegan kosong) utk latar")
    ap.add_argument("--fg-thresh", type=float, default=30, help="ambang selisih latar (0-255)")
    ap.add_argument("--item-gap", type=float, default=15, help="benda dianggap dipegang jika >= sekian cm di depan badan")
    ap.add_argument("--item-min", type=float, default=10, help="lebar min benda (cm); lebih kecil dianggap lengan")
    ap.add_argument("--csv", default="hasil_ukur.csv")
    ap.add_argument("--save", help="simpan video hasil (mp4)")
    ap.add_argument("--no-show", action="store_true")
    a = ap.parse_args()

    # ---- muat kalibrasi ----
    c = np.load(a.calib)
    K1, D1, K2, D2 = c["K1"], c["D1"], c["K2"], c["D2"]
    R1, R2, P1, P2 = c["R1"], c["R2"], c["P1"], c["P2"]
    size = tuple(int(v) for v in c["size"])  # (W, H)
    fx_r, fy_r = float(P1[0, 0]), float(P1[1, 1])  # fokus gambar rectified
    B_mm = float(-P2[0, 3] / P2[0, 0])  # baseline (mm)
    print(f"Ukuran kalibrasi {size} | baseline {B_mm:.1f} mm | f rectified {fx_r:.1f} px")

    mLx, mLy = cv2.initUndistortRectifyMap(K1, D1, R1, P1, size, cv2.CV_32FC1)
    mRx, mRy = cv2.initUndistortRectifyMap(K2, D2, R2, P2, size, cv2.CV_32FC1)
    sgbm = make_sgbm(a.num_disp, a.block)
    det = PersonDetector(a.bg_frames, a.fg_thresh)

    use_st = a.mode in ("stereo", "both")
    use_mo = a.mode in ("mono", "both")

    # ---- sumber video ----
    if a.sbs:
        cap = open_src(a.sbs)
        capL = capR = None
    else:
        capL, capR = open_src(a.left), (open_src(a.right) if use_st else None)
        cap = None

    def read_pair():
        if cap is not None:
            ok, f = cap.read()
            if not ok:
                return False, None, None
            h2 = f.shape[1] // 2
            return True, f[:, :h2], f[:, h2:]
        ok1, fl = capL.read()
        if capR is not None:
            ok2, fr = capR.read()
            return ok1 and ok2, fl, fr
        return ok1, fl, None

    fix = lambda im: im if im is None or (im.shape[1], im.shape[0]) == size else cv2.resize(im, size)

    writer = None
    csvf = open(a.csv, "w", newline="")
    cw = csv.writer(csvf)
    cw.writerow(["frame", "metode", "jarak_cm", "tinggi_cm", "lebar_cm", "panjang_cm",
                 "benda_jarak_cm", "benda_tinggi_cm", "benda_lebar_cm"])

    # statistik
    S = dict(fps=[], t_st=[], t_mo=[], d_st=[], d_mo=[], h_st=[], w_st=[], w_mo=[], i_w=[], i_h=[])
    recent_h = deque(maxlen=15)
    fps_ema, frame_i, show_disp = 0.0, 0, False

    while True:
        t_loop = time.perf_counter()
        ok, fl, fr = read_pair()
        if not ok:
            break
        fl, fr = fix(fl), fix(fr)

        # ===== persiapan citra =====
        t_prep_st = t_prep_mo = 0.0
        disp = None
        if use_st:
            t = time.perf_counter()
            rl = cv2.remap(fl, mLx, mLy, cv2.INTER_LINEAR)
            rr = cv2.remap(fr, mRx, mRy, cv2.INTER_LINEAR)
            disp = compute_disparity(sgbm, cv2.cvtColor(rl, cv2.COLOR_BGR2GRAY),
                                     cv2.cvtColor(rr, cv2.COLOR_BGR2GRAY), a.scale)
            t_prep_st = time.perf_counter() - t
            img = rl
            fx, fy = fx_r, fy_r
        else:
            t = time.perf_counter()
            img = cv2.undistort(fl, K1, D1)
            t_prep_mo = time.perf_counter() - t
            fx, fy = float(K1[0, 0]), float(K1[1, 1])
        vis = img.copy()

        # ===== latar (adegan kosong) =====
        if det.learning:
            det.learn(img)
            put(vis, f"Belajar latar {det.n}/{det.bg_frames} - jangan ada orang di adegan", (10, 22), (0, 200, 255), 0.6, 2)
            if not a.no_show:
                cv2.imshow("Stereo vs Mono", vis)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
            continue

        # ===== deteksi orang (dipakai bersama) =====
        t = time.perf_counter()
        mask, box = det.detect(img)
        t_det = time.perf_counter() - t

        # ===== pengukuran =====
        t_st_m = t_mo_m = 0.0
        if box is not None:
            ms = mi = mm = None
            if use_st:
                t = time.perf_counter()
                ms, mi = stereo_measure(disp, mask, box, fx, fy, B_mm, a.item_gap, a.item_min)
                t_st_m = time.perf_counter() - t
            if use_mo:
                t = time.perf_counter()
                mm = mono_measure(box, fx, fy, a.ref_height, img.shape)
                t_mo_m = time.perf_counter() - t

            x, y, w, h = box
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
            put(vis, "Orang", (x, max(15, y - 6)), (0, 255, 0), 0.6, 2)
            if y + h >= img.shape[0] - 2:
                put(vis, "kaki terpotong frame -> tinggi kurang", (x, min(img.shape[0] - 6, y + 20)), (0, 0, 255))
            line_y = min(img.shape[0] - 40, y + h + 16)
            if ms:
                recent_h.append(ms["height"])
                put(vis, f"ST {fmt(ms)}  (tinggi median {np.median(recent_h):.1f})", (x, line_y), (0, 255, 255))
                line_y += 16
                cw.writerow([frame_i, "stereo"] + [f"{ms[k]:.1f}" for k in ("dist", "height", "width", "length")]
                            + ([f"{mi[k]:.1f}" for k in ("dist", "height", "width")] if mi else ["", "", ""]))
                S["d_st"].append(ms["dist"]); S["h_st"].append(ms["height"]); S["w_st"].append(ms["width"])
                if mi:
                    bx, by, bw, bh = mi["box"]
                    cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (255, 0, 255), 2)
                    put(vis, f"Benda T{mi['height']:.0f} L{mi['width']:.0f} J{mi['dist']:.0f}cm",
                        (bx, max(15, by - 6)), (255, 0, 255), 0.55, 1)
                    S["i_w"].append(mi["width"]); S["i_h"].append(mi["height"])
            if mm:
                put(vis, "MO " + fmt(mm), (x, min(img.shape[0] - 6, line_y)), (255, 200, 0))
                cw.writerow([frame_i, "mono"] + [("" if np.isnan(mm[k]) else f"{mm[k]:.1f}")
                                                 for k in ("dist", "height", "width", "length")] + ["", "", ""])
                S["d_mo"].append(mm["dist"]); S["w_mo"].append(mm["width"])

        # ===== FPS =====
        pipe_st = t_prep_st + t_det + t_st_m
        pipe_mo = t_prep_mo + t_det + t_mo_m
        if use_st: S["t_st"].append(pipe_st)
        if use_mo: S["t_mo"].append(pipe_mo)

        dt = time.perf_counter() - t_loop
        fps_ema = (1.0 / dt) if fps_ema == 0 else 0.9 * fps_ema + 0.1 * (1.0 / dt)
        S["fps"].append(1.0 / dt)

        hud = [f"FPS total: {fps_ema:.1f}  | deteksi: {t_det * 1000:.0f} ms"]
        if use_st:
            hud.append(f"Stereo pipeline: {1 / max(pipe_st, 1e-6):.1f} FPS ({pipe_st * 1000:.0f} ms)")
        if use_mo:
            hud.append(f"Mono   pipeline: {1 / max(pipe_mo, 1e-6):.1f} FPS ({pipe_mo * 1000:.0f} ms)")
        hud.append("J=jarak T=tinggi L=lebar P=panjang(kedalaman) [cm]  | b=ulang latar")
        for k, s_ in enumerate(hud):
            put(vis, s_, (10, 22 + 20 * k), (0, 255, 0), 0.55, 1)

        if show_disp and disp is not None:
            dv = np.clip(disp / (a.num_disp / a.scale) * 255, 0, 255).astype(np.uint8)
            dv = cv2.applyColorMap(dv, cv2.COLORMAP_JET)
            dv = cv2.resize(dv, (vis.shape[1] // 3, vis.shape[0] // 3))
            vis[-dv.shape[0]:, -dv.shape[1]:] = dv

        if a.save:
            if writer is None:
                writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), 20,
                                         (vis.shape[1], vis.shape[0]))
            writer.write(vis)
        if not a.no_show:
            cv2.imshow("Stereo vs Mono", vis)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("d"):
                show_disp = not show_disp
            if k == ord("b"):
                det.reset()
        frame_i += 1

    csvf.close()
    if writer:
        writer.release()
    if not a.no_show:
        cv2.destroyAllWindows()

    # ===== ringkasan =====
    med = lambda v: float(np.median(v))
    print("\n================ RINGKASAN ================")
    print(f"Frame diukur         : {frame_i}")
    if det.learning:
        print("PERINGATAN: video habis sebelum latar selesai dipelajari (--bg-frames terlalu besar?)")
    if S["fps"]:
        print(f"FPS total rata-rata  : {np.mean(S['fps']):.1f}")
    if S["t_st"]:
        print(f"Stereo pipeline      : {1 / np.mean(S['t_st']):.1f} FPS  ({np.mean(S['t_st']) * 1000:.0f} ms/frame)")
    if S["t_mo"]:
        print(f"Mono pipeline        : {1 / np.mean(S['t_mo']):.1f} FPS  ({np.mean(S['t_mo']) * 1000:.0f} ms/frame)")
    if S["d_st"]:
        print(f"Stereo  jarak median : {med(S['d_st']):.1f} cm (std {np.std(S['d_st']):.1f}) | "
              f"TINGGI BADAN {med(S['h_st']):.1f} cm | lebar {med(S['w_st']):.1f} cm")
    if S["i_w"]:
        print(f"Benda dipegang       : tinggi {med(S['i_h']):.1f} cm x lebar {med(S['i_w']):.1f} cm "
              f"(terdeteksi di {len(S['i_w'])}/{len(S['d_st'])} frame)")
    elif S["d_st"]:
        print("Benda dipegang       : tidak terdeteksi")
    if S["d_mo"]:
        print(f"Mono    jarak median : {med(S['d_mo']):.1f} cm (std {np.std(S['d_mo']):.1f}) | "
              f"tinggi (asumsi) {a.ref_height:.1f} cm | lebar {med(S['w_mo']):.1f} cm")
    if a.gt_dist is not None:
        for name, v in (("Stereo", S["d_st"]), ("Mono", S["d_mo"])):
            if v:
                err = np.abs(np.array(v) - a.gt_dist)
                print(f"Error jarak {name:6s}: MAE {err.mean():.1f} cm ({100 * err.mean() / a.gt_dist:.1f}%)")
    if a.gt_height is not None and S["h_st"]:
        err = np.abs(np.array(S["h_st"]) - a.gt_height)
        print(f"Error tinggi Stereo  : MAE {err.mean():.1f} cm | Mono: {abs(a.ref_height - a.gt_height):.1f} cm (dari asumsi)")
    print(f"Data per-frame -> {a.csv}")


if __name__ == "__main__":
    main()