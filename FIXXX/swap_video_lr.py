
import os
import sys

import cv2
import numpy as np


def main():
    if len(sys.argv) < 2:
        raise SystemExit('Pakai: python swap_video_lr.py "videos/nama_video.avi"')
    src = sys.argv[1]
    if not os.path.exists(src):
        raise SystemExit(f"File tidak ditemukan: {src}")

    base, _ = os.path.splitext(src)
    dst = base + "_fixed.avi"

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Gagal membuka video: {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    half = w // 2
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        swapped = np.hstack([frame[:, half:2 * half], frame[:, :half]])
        out.write(swapped)
        n += 1
        if n % 100 == 0:
            print(f"  diproses {n}/{total} frame...")
    cap.release()
    out.release()
    print(f"Selesai ({n} frame) -> {dst}")


if __name__ == "__main__":
    main()
