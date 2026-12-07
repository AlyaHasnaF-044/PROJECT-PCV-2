
import argparse
import os
import subprocess
import sys

import cv2
import numpy as np

import config as C
from stereo_utils import ensure_dirs, fit_for_display, load_params, put_text


def run_script(script_name, extra_args=None):
    cmd = [sys.executable, os.path.join(C.BASE_DIR, script_name)] + list(extra_args or [])
    print("\n" + "-" * 66)
    print(">>", " ".join([os.path.basename(script_name)] + list(extra_args or [])))
    print("-" * 66, flush=True)
    res = subprocess.run(cmd, cwd=C.BASE_DIR)
    if res.returncode != 0:
        raise SystemExit(f"Script {script_name} berhenti dengan kode {res.returncode}.")


def find_video(explicit=None):
    if explicit:
        path = explicit if os.path.isabs(explicit) else os.path.join(C.BASE_DIR, explicit)
        if os.path.exists(path):
            return path
        if os.path.exists(os.path.join(C.VIDEO_DIR, explicit)):
            return os.path.join(C.VIDEO_DIR, explicit)
        raise SystemExit(f"Video tidak ditemukan: {explicit}")
    demo_video = getattr(C, "DEMO_VIDEO", "")
    if demo_video:
        return find_video(demo_video)
    if not os.path.isdir(C.VIDEO_DIR):
        return None
    vids = [
        os.path.join(C.VIDEO_DIR, f)
        for f in os.listdir(C.VIDEO_DIR)
        if f.lower().endswith((".avi", ".mp4", ".mkv", ".mov"))
    ]
    if not vids:
        return None
    vids.sort(key=os.path.getmtime, reverse=True)
    return vids[0]


def show_rectify_preview():
    pairs = [
        (os.path.join(C.RESULTS_DIR, "rectify_before.png"),
         os.path.join(C.RESULTS_DIR, "rectify_after.png")),
        (os.path.join(C.RESULTS_DIR, "rectify_video_frame_raw.png"),
         os.path.join(C.RESULTS_DIR, "rectify_video_frame.png")),
    ]
    imgs = []
    for bp, ap in pairs:
        imgs = [cv2.imread(p) for p in (bp, ap) if os.path.exists(p)]
        if imgs:
            break
    if not imgs:
        return
    combined = np.vstack(imgs) if len(imgs) == 2 else imgs[0]
    disp, _ = fit_for_display(combined, max_w=1500, max_h=850)
    put_text(disp, "Tekan SPASI / tombol apa saja untuk lanjut ke pengukuran video...",
             (15, disp.shape[0] - 18), 0.7, (0, 255, 255))
    cv2.imshow("Demo [2/4] Bukti Rectification (Sebelum vs Sesudah)", disp)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_demo(video_arg=None, show=True, recalibrate=False):
    ensure_dirs()
    video = find_video(video_arg)
    if video is None:
        raise SystemExit(
            "Belum ada video di folder videos/. Rekam dulu dengan menu [4] "
            "(04_record_video.py), atau masukkan file video stereo ke folder videos/."
        )

    print("=" * 66)
    print("  DEMO LENGKAP PROYEK 2 — PENGUKURAN SUBJEK & OBJEK STEREO CAMERA")
    print("=" * 66)
    print(f"Video utama : {os.path.relpath(video, C.BASE_DIR)}")

    # 1. KALIBRASI
    print("\n[1/4] KALIBRASI STEREO")
    if recalibrate or not os.path.exists(C.PARAMS_FILE):
        run_script("03_calibrate.py")
    else:
        p = load_params()
        baseline = float(np.linalg.norm(p["T"]))
        print(f"  Memakai hasil kalibrasi tersimpan: {os.path.relpath(C.PARAMS_FILE, C.BASE_DIR)}")
        print(f"  Resolusi tiap kamera : {int(p['image_size'][0])} x {int(p['image_size'][1])}")
        rms1, rms2, rmss = float(p["rms1"]), float(p["rms2"]), float(p["rms_stereo"])
        if np.isfinite(rmss):
            print(f"  RMS kiri / kanan     : {rms1:.4f} px / {rms2:.4f} px")
            print(f"  RMS stereo           : {rmss:.4f} px")
        else:
            print("  RMS                  : (diimpor dari file YAML)")
        print(f"  Baseline |T|         : {baseline:.2f} mm")
        print(f"  Focal length rectify : {float(p['P1'][0, 0]):.2f} px")

    # 2. RECTIFICATION
    print("\n[2/4] BUKTI RECTIFICATION (GARIS EPIPOLAR)")
    run_script("05_rectify_check.py", ["--video", video])
    if show:
        show_rectify_preview()

    # 3. DISPARITY & PENGUKURAN DARI VIDEO
    print("\n[3/4] DISPARITY, JARAK, DAN PENGUKURAN DARI VIDEO")
    t0_d, t1_d = getattr(C, "DEMO_DEPAN_TIME", (None, None))
    t0_s, t1_s = getattr(C, "DEMO_SAMPING_TIME", (None, None))
    bg_frames = getattr(C, "DEMO_BG_FRAMES", 30)
    demo_step = getattr(C, "DEMO_STEP", 2)
    demo_vid_samping = getattr(C, "DEMO_VIDEO_SAMPING", "")

    args_depan = [
        "--video", video,
        "--label", "depan",
        "--bg-frames", str(bg_frames),
        "--step", str(demo_step),
    ]
    if t0_d is not None:
        args_depan += ["--t0", str(t0_d)]
    if t1_d is not None:
        args_depan += ["--t1", str(t1_d)]

    # Jika posisi samping ada di video yang sama, proses cukup 1 kali putar!
    if not demo_vid_samping and (t0_s is not None or t1_s is not None):
        s_t0 = "" if t0_s is None else str(t0_s)
        s_t1 = "" if t1_s is None else str(t1_s)
        args_depan += ["--segment", f"samping:{s_t0}:{s_t1}"]

    if show:
        args_depan.append("--show")
    run_script("08_measure.py", args_depan)

    # Jika posisi samping direkam di file video terpisah
    if demo_vid_samping:
        vid_s = find_video(demo_vid_samping)
        args_samping = [
            "--video", vid_s,
            "--label", "samping",
            "--bg-frames", str(bg_frames),
            "--step", str(demo_step),
        ]
        if t0_s is not None:
            args_samping += ["--t0", str(t0_s)]
        if t1_s is not None:
            args_samping += ["--t1", str(t1_s)]
        if show:
            args_samping.append("--show")
        run_script("08_measure.py", args_samping)

    # 4. EVALUASI
    print("\n[4/4] EVALUASI VS UKURAN ASLI")
    run_script("09_evaluate.py")

    print("\n" + "=" * 66)
    print("  DEMO SELESAI — Semua hasil & gambar tersimpan di folder results/")
    print("=" * 66)


def interactive_menu():
    while True:
        vid = find_video()
        vid_info = os.path.relpath(vid, C.BASE_DIR) if vid else "(belum ada video di videos/)"
        cal_info = "ADA" if os.path.exists(C.PARAMS_FILE) else "BELUM"
        print("\n" + "=" * 66)
        print("  PROYEK 2 — PENGUKURAN SUBJEK & OBJEK DENGAN STEREO CAMERA")
        print("=" * 66)
        print(f"  Status -> Kalibrasi: {cal_info} | Video aktif: {vid_info}")
        print("-" * 66)
        print("-" * 66)
        print("  Tahap Persiapan & Lab:")
        print("  [1]  Tes kamera stereo (live)        [1s] Scan index kamera")
        print("  [2]  Ambil foto chessboard (25-35 pasang)")
        print("  [3]  Kalibrasi kamera & stereo")
        print("  [4]  Rekam video stereo")
        print("")
        print("  Tahap Pengolahan Video:")
        print("  [5]  Cek rectification (garis epipolar & error y)")
        print("  [6]  Tuning disparity StereoSGBM & cek jarak Z")
        print("  [7]  Pilih warna HSV objek")
        print("  [8]  Jalankan pengukuran video (live)")
        print("  [q]  Keluar")
        print("=" * 66)

        choice = input("Pilih menu [Enter = D]: ").strip().lower() or "d"
        try:
            if choice == "q":
                break
            elif choice == "d":
                run_demo(show=True, recalibrate=False)
            elif choice == "dr":
                run_demo(show=True, recalibrate=True)
            elif choice == "1":
                run_script("test.py")
            elif choice == "1s":
                run_script("test.py", ["--scan"])
            elif choice == "2":
                run_script("chessboard.py")
            elif choice == "3":
                run_script("calibrate.py")
            elif choice == "4":
                name = input("Nama video [Enter = rekaman]: ").strip() or "rekaman"
                run_script("record.py", ["--name", name])
            elif choice == "5":
                args = ["--video", vid] if vid else []
                run_script("rectify.py", args)
            elif choice == "6":
                if not vid:
                    print("Belum ada video di folder videos/. Rekam dulu di menu [4].")
                    continue
                run_script("disparity.py", ["--video", vid])
            elif choice == "7":
                if not vid:
                    print("Belum ada video di folder videos/. Rekam dulu di menu [4].")
                    continue
                run_script("hsv.py", ["--video", vid])
            elif choice == "8":
                if not vid:
                    print("Belum ada video di folder videos/. Rekam dulu di menu [4].")
                    continue
                run_script("measure.py", ["--video", vid, "--label", "depan", "--show"])
            else:
                print("Pilihan tidak dikenal.")
        except SystemExit as e:
            print(f"\n[Info] {e}")
        except KeyboardInterrupt:
            print("\nDibatalkan.")


def main():
    ap = argparse.ArgumentParser(description="Entry point tunggal Proyek 2 Stereo Camera")
    ap.add_argument("--demo", action="store_true", help="langsung jalankan demo lengkap ke dosen")
    ap.add_argument("--recalibrate", action="store_true", help="jalankan ulang kalibrasi saat --demo")
    ap.add_argument("--video", default=None, help="path file video untuk --demo")
    ap.add_argument("--no-show", action="store_true", help="jangan buka jendela preview/live saat --demo")
    args = ap.parse_args()

    if args.demo:
        run_demo(video_arg=args.video, show=not args.no_show, recalibrate=args.recalibrate)
    else:
        interactive_menu()


if __name__ == "__main__":
    main()
