"""같은 fold(같은 사람 묶음)끼리 두 실험의 macro-F1 을 짝지어 비교한다.

    python tools/compare_folds.py E2:E1 E3:E2 E4:E3 ...     (뒤가 비교 기준)
출력: results/fold_compare.md  (fold 별 차이, 오른 fold 수, 평균 차이)
fold 가 사람 단위로 고정이라 실험 사이 차이는 '같은 사람들에 대한' 차이다. fold 5개라 통계 검정은 약하다 → 오른 fold 수와 함께 본다.
"""
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def folds(e):
    m = json.loads((ROOT / "results" / e / "metrics.json").read_text(encoding="utf-8"))
    return [f["macro_f1"] for f in m["cv"]["folds"]], m["cv"]["f1_mean"]


def main(pairs):
    lines = ["# 같은 fold 끼리 비교 (macro-F1)", "",
             "| 비교 | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | 평균 차이 | 오른 fold |", "|---|---|---|---|---|---|---|---|"]
    out = {}
    for p in pairs:
        a, b = p.split(":")
        fa, ma = folds(a)
        fb, mb = folds(b)
        d = [x - y for x, y in zip(fa, fb)]
        up = sum(x > 0 for x in d)
        lines.append(f"| {a} vs {b} | " + " | ".join(f"{x:+.3f}" for x in d) + f" | {ma - mb:+.3f} | {up}/{len(d)} |")
        out[p] = {"diff": d, "mean": ma - mb, "up": up}
    (ROOT / "results" / "fold_compare.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (ROOT / "results" / "fold_compare.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1:])
