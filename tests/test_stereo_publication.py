"""Check published stereo results without downloading the original images."""
import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "texture-diagnostic"


def test_stereo_publication():
    data = (ROOT / "external.csv").read_text(encoding="utf-8").strip()
    dashboard = (ROOT / "space/benchmark.html").read_text(encoding="utf-8")
    assert dashboard.split("const csv=`", 1)[1].split("`", 1)[0].strip() == data
    paper = (ROOT / "paper.tex").read_text(encoding="utf-8")
    scenes = ("cones", "teddy", "venus")
    methods = ("raw", "histogram", "local")
    scores = {}
    for row in csv.DictReader(data.splitlines()):
        key = row["scene"], row["method"]
        assert key not in scores, key
        bad, scored, kept = (int(row[k]) for k in ("bad2", "scored", "kept"))
        assert 0 <= bad <= scored <= kept and scored > 0, key
        error = float(row["bad_pct"])
        assert abs(error - 100 * bad / scored) <= 0.0005, key
        scores[key] = float(row["coverage_pct"]), error
    assert set(scores) == {(s, m) for s in scenes for m in methods}
    for method in methods:
        scores["mean", method] = tuple(
            mean(scores[s, method][i] for s in scenes) for i in (0, 1)
        )
    for scene in (*scenes, "mean"):
        cells = [scene.title()]
        for method in methods:
            coverage, error = scores[scene, method]
            cells.append(f"{coverage:.2f} / {error:.2f}")
        assert " & ".join(cells) in paper, cells
