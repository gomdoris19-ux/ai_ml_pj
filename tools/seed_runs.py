"""학습 seed 를 바꿔 같은 실험을 여러 번 학습 → 실험 사이 차이가 seed 잡음보다 큰지 확인.

    python tools/seed_runs.py --exps E3 E4 E8 --seeds 1 2 --jobs 6
데이터셋(data/dataset/<exp>)은 run_experiments.py 가 만든 것을 그대로 쓰고 학습만 다시 한다.
결과: results/seeds/<exp>_s<seed>/metrics.json, 요약 results/seed_summary.md (seed 42 = 원래 실행 포함)
"""
import sys
import json
import argparse
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_experiments as RE  # noqa: E402


def train(e, seed):
    cfg = e["cfg"]
    name = f"seeds/{e['name']}_s{seed}"
    cmd = [sys.executable, "scripts/p3_train_mlp.py", "--exp", name, "--dataset", e["name"], "--model", cfg["model"],
           "--quiet", "--cv", "--seed", str(seed)]
    if cfg["class_weight"]:
        cmd.append("--class-weight")
    if cfg.get("augment"):
        cmd.append("--augment")
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        print(r.stdout[-800:], r.stderr[-800:])
        raise RuntimeError(f"{name} 실패")
    return name


def load(path):
    m = json.loads(path.read_text(encoding="utf-8"))
    return m["cv"]["f1_mean"], [f["macro_f1"] for f in m["cv"]["folds"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    ex = {e["name"]: e for e in RE.EXPERIMENTS}
    if not a.summary_only:
        jobs = [(ex[n], s) for n in a.exps for s in a.seeds]
        with ThreadPoolExecutor(a.jobs) as pool:
            for name in pool.map(lambda j: train(*j), jobs):
                print("done", name, flush=True)
    lines = ["# seed 를 바꿔 다시 학습한 CV macro-F1", "",
             "같은 데이터·같은 fold, 학습 seed(가중치 초기값·배치 순서·증강)만 다름. 42 = 실험 표의 원래 실행.", "",
             "| 실험 | " + " | ".join(f"seed {s}" for s in [42] + a.seeds) + " | 평균 | seed 간 표준편차 |",
             "|---|" + "---|" * (len(a.seeds) + 3)]
    out = {}
    for n in a.exps:
        vals, folds = [], []
        for s in [42] + a.seeds:
            p = ROOT / "results" / (n if s == 42 else f"seeds/{n}_s{s}") / "metrics.json"
            if p.exists():
                v, f = load(p)
                vals.append(v)
                folds.append(f)
        out[n] = {"f1": vals, "mean": float(np.mean(vals)), "std": float(np.std(vals)),
                  "fold_mean": np.mean(folds, axis=0).tolist()}
        lines.append(f"| {n} | " + " | ".join(f"{v:.3f}" for v in vals) + f" | **{np.mean(vals):.3f}** | {np.std(vals):.3f} |")
    (ROOT / "results" / "seed_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    old = {}
    sj = ROOT / "results" / "seed_summary.json"
    if sj.exists():
        old = json.loads(sj.read_text(encoding="utf-8"))
    old.update(out)
    sj.write_text(json.dumps(old, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
