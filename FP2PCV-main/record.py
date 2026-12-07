
import argparse
import os
import time

import cv2
import numpy as np

import config as C
from stereo_utils import StereoCamera, ensure_dirs, fit_for_display, put_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="rekaman")
    args = ap.parse_args()
    ensure_dirs()

    cam = StereoCamera()
    writer, path, n_frames, rec_start = None, None, 0, 0.0
    t_prev, fps = time.time(), cam.reported_fps()
    print("Tekan r untuk mulai merekam, q untuk keluar.")

    while True:
        ok, l, r = cam.read()
        if not ok:
            print("Frame gagal dibaca.")
            break
        now = time.time()
        fps = 0.95 * fps + 0.05 * (1.0 / max(now - t_prev, 1e-6))
        t_prev = now
        frame = np.hstack([l, r])

        if writer is not None:
            writer.write(frame)
            n_frames += 1

        view = frame.copy()
        if writer is not None:
            cv2.circle(view, (40, 40), 15, (0, 0, 255), -1)
            put_text(view, f"REC {now - rec_start:5.1f}s  ({n_frames} frame)", (65, 50), 1.0, (0, 0, 255))
        else:
            put_text(view, "r = rekam   q = keluar", (20, 50), 1.0)
        put_text(view, f"{fps:.1f} fps", (20, view.shape[0] - 20))
        disp, _ = fit_for_display(view)
        cv2.imshow("Rekam Video Stereo", disp)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            if writer is None:
                path = os.path.join(C.VIDEO_DIR, f"{args.name}_{time.strftime('%H%M%S')}.avi")
                rec_fps = float(round(max(5.0, min(fps, 60.0))))
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), rec_fps,
                                         (frame.shape[1], frame.shape[0]))
                if not writer.isOpened():
                    raise SystemExit("VideoWriter gagal dibuka.")
                n_frames, rec_start = 0, now
                print(f"Mulai merekam -> {path} ({rec_fps:.0f} fps)")
            else:
                writer.release()
                writer = None
                print(f"Selesai: {path}  ({n_frames} frame, {now - rec_start:.1f} detik)")

    if writer is not None:
        writer.release()
        print(f"Selesai: {path}  ({n_frames} frame)")
    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
