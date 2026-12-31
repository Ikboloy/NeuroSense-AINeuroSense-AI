"""Stream rectified side-by-side video through the NeuroSense CPU model."""
import argparse
import importlib.util
import json
import cv2
import numpy as np

# fast.so is a ctypes library, not a Python extension.
spec = importlib.util.spec_from_file_location("cpu_reference", "fast.py")
cpu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cpu)


def analyze(frame, threshold, min_area):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, width = gray.shape
    if width % 2 or h < 16 or width <= 296:
        raise ValueError("Expected equal views at least 149x16 each")
    left, right = (x.copy() for x in np.hsplit(gray, 2))
    d, refined, _ = cpu.run(left, right)
    valid = d > 0
    mask = np.zeros_like(d)
    mask[valid] = refined >= threshold
    stats = cv2.connectedComponentsWithStats(mask)[2]
    boxes = [row[:4].tolist() for row in stats[1:] if row[4] >= min_area]
    return dict(coverage=float(valid.mean()), boxes=boxes)


def stream(path, threshold=10, min_area=250):
    if not np.isfinite(threshold) or threshold <= 0 or min_area < 1:
        raise ValueError("Positive disparity and area required")
    cap = cv2.VideoCapture(str(path))
    try:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                if not i:
                    raise ValueError("No readable frames")
                break
            yield dict(frame=i, **analyze(frame, threshold, min_area))
            i += 1
    finally:
        cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--threshold", type=float, default=10)
    parser.add_argument("--min-area", type=int, default=250)
    for result in stream(**vars(parser.parse_args())):
        print(json.dumps(result), flush=True)
