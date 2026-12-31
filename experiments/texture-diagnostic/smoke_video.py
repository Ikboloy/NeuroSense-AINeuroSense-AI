"""Offline integration test: camera motion is not required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2
import numpy as np
from stereo_video import stream


def check():
    rng = np.random.default_rng(42)
    background = rng.integers(0, 256, (128, 320), dtype=np.uint8)
    patch = rng.integers(0, 256, (64, 64), dtype=np.uint8)
    background = cv2.GaussianBlur(background, (5,5), 1)
    patch = cv2.GaussianBlur(patch, (5,5), 1)
    with TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "moving.avi")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"FFV1"), 10, (640, 128), False)
        assert writer.isOpened(), "FFV1 encoder required"
        positions = [90, 130, 170]
        try:
            for x in positions:
                left = background.copy()
                right = np.roll(background, -4, axis=1)
                left[32:96, x:x+64] = right[32:96, x-16:x+48] = patch
                writer.write(np.hstack((left, right)))
            writer.write(np.zeros((128, 640), np.uint8))
        finally:
            writer.release()
        rows = list(stream(path))
    print(rows)
    assert len(rows) == 4 and not rows[-1]["boxes"]
    for row, x in zip(rows, positions):
        (a, b, w, h), = row["boxes"]
        assert abs(a+w/2-x-32) < 10 and abs(b+h/2-64) < 10
        assert 40 <= w <= 85 and 40 <= h <= 85


if __name__ == "__main__":
    check()
