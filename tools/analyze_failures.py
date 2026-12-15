"""실패 분석: k-fold 검증 예측(results/<exp>/cv_predictions.csv)으로 어디서 틀리는지 본다.

검증 사람(fold 에서 빠진 사람)의 창만 쓰므로 테스트 없이도 '처음 보는 사람'에 대한 오류를 볼 수 있다.

출력 (results/failure_analysis/)
  <exp>.md                 사람별·view별·stance별·출처(1차/2차)별 정확도, 클래스 쌍별 오류, 확신하고 틀린 창 목록
  <exp>_by_person.png      사람별 정확도 막대 (창 수 표시)
  <exp>_confusion_norm.png 행 정규화 혼동 행렬 (recall 기준)
  compare.md               (--compare 로 둘 이상 주면) 클래스별 recall·F1 비교

  python tools/analyze_failures.py E6
  python tools/analyze_failures.py E6 --compare E0 E6
"""
import sys
import csv
import json
import argparse
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from common import get_paths  # noqa: E402


def load(paths, exp):
    p = paths["results"] / exp / "cv_predictions.csv"
    if not p.exists():
        raise SystemExit(f"{p} 없음 → p3 --cv 먼저")
    with open(p, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    labels = [k[2:] for k in rows[0] if k.startswith("p_")]
    return rows, labels


def acc_table(rows, key):
    g = defaultdict(lambda: [0, 0])
    for r in rows:
        g[r[key]][0] += int(r["correct"])
        g[r[key]][1] += 1
    return sorted(((k, c / n, n) for k, (c, n) in g.items()), key=lambda t: t[1])


def source_of(vid):
    """mixed_yt47 이상 = 2차 수집, 그 밖 = 1차."""
    if vid.startswith("mixed_yt"):
        try:
            return "2차" if int(vid[8:]) >= 47 else "1차"
        except ValueError:
            pass
    return "1차"


def per_class(rows, labels):
    out = {}
    for c in labels:
        tp = sum(r["true"] == c and r["pred"] == c for r in rows)
        t = sum(r["true"] == c for r in rows)
        p = sum(r["pred"] == c for r in rows)
        rec = tp / t if t else float("nan")
        pre = tp / p if p else float("nan")
        f1 = 2 * pre * rec / (pre + rec) if p and t and (pre + rec) else 0.0
        out[c] = {"recall": rec, "precision": pre, "f1": f1, "n": t}
    return out


def analyze(paths, exp, out_dir, top=15):
    rows, labels = load(paths, exp)
    n = len(rows)
    acc = sum(int(r["correct"]) for r in rows) / n
    pc = per_class(rows, labels)
    macro = np.mean([v["f1"] for v in pc.values()])

    # 혼동 행렬 (행 정규화)
    idx = {c: i for i, c in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), int)
    for r in rows:
        cm[idx[r["true"]], idx[r["pred"]]] += 1
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cmn[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(labels)), labels, rotation=30)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{exp} k-fold (row-normalized)")
    fig.tight_layout()
    fig.savefig(out_dir / f"{exp}_confusion_norm.png", dpi=150)
    plt.close(fig)

    # 사람별
    bp = acc_table(rows, "person")
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(bp) + 1))
    ax.barh([b[0] for b in bp], [b[1] for b in bp], color="#4C72B0")
    for i, (_, a, k) in enumerate(bp):
        ax.text(a + 0.01, i, f"{a:.2f} (n={k})", va="center", fontsize=7)
    ax.axvline(acc, color="gray", ls="--", lw=1)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("window accuracy (as validation person)")
    ax.set_title(f"{exp}: accuracy by person (dashed = overall {acc:.2f})")
    fig.tight_layout()
    fig.savefig(out_dir / f"{exp}_by_person.png", dpi=150)
    plt.close(fig)

    for r in rows:
        r["src"] = source_of(r["video_id"])

    # 쌍별 오류
    pairs = Counter((r["true"], r["pred"]) for r in rows if r["true"] != r["pred"])
    # 확신하고 틀린 창
    wrong = [r for r in rows if r["true"] != r["pred"]]
    wrong.sort(key=lambda r: -float(r[f"p_{r['pred']}"]))
    # 사람별 클래스별 recall (가장 나쁜 사람의 무엇이 틀렸나)
    L = ["# 실패 분석: " + exp, "",
         f"k-fold 검증 창 {n}개 (각 창은 그 사람이 학습에 없던 fold 에서 예측). acc {acc:.3f}, macro-F1 {macro:.3f}", "",
         "## 클래스별", "", "| 클래스 | 창 수 | recall | precision | F1 |", "|---|---|---|---|---|"]
    for c, v in pc.items():
        L.append(f"| {c} | {v['n']} | {v['recall']:.2f} | {v['precision']:.2f} | {v['f1']:.2f} |")
    L += ["", "## 가장 많이 틀린 쌍 (정답 → 예측)", ""]
    for (t, p), k in pairs.most_common(8):
        L.append(f"- {t} → {p}: {k}개 ({k / max(1, sum(r['true'] == t for r in rows)):.0%} of {t})")
    for key, title in [("view", "view별"), ("stance", "stance별"), ("src", "수집 차수별")]:
        L += ["", f"## {title}", ""]
        for k, a, m in acc_table(rows, key):
            L.append(f"- {k}: {a:.2f} (n={m})")
    L += ["", "## 사람별 (낮은 순)", "", "| 사람 | acc | 창 수 | 가장 많이 틀린 쌍 |", "|---|---|---|---|"]
    for p, a, m in bp:
        pr = Counter((r["true"], r["pred"]) for r in rows if r["person"] == p and r["true"] != r["pred"]).most_common(2)
        L.append(f"| {p} | {a:.2f} | {m} | " + ", ".join(f"{t}→{q} {k}" for (t, q), k in pr) + " |")
    L += ["", f"## 확신하고 틀린 창 상위 {top}개", "", "| 영상 | 사람 | view | 시간(초) | 정답 | 예측 | 확신도 |",
          "|---|---|---|---|---|---|---|"]
    for r in wrong[:top]:
        L.append(f"| {r['video_id']} | {r['person']} | {r['view']} | {float(r['start_s']):.1f}–{float(r['end_s']):.1f} | "
                 f"{r['true']} | {r['pred']} | {float(r['p_' + r['pred']]):.2f} |")
    (out_dir / f"{exp}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:40]))
    return pc, acc, macro


def main():
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description="k-fold 검증 예측으로 실패 분석")
    ap.add_argument("exps", nargs="+")
    ap.add_argument("--data", default="data")
    ap.add_argument("--compare", action="store_true", help="주어진 실험들의 클래스별 recall·F1 비교표")
    a = ap.parse_args()
    paths = get_paths(a.data)
    out_dir = paths["results"] / "failure_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {e: analyze(paths, e, out_dir) for e in a.exps}
    if a.compare and len(a.exps) > 1:
        labels = sorted({c for pc, _, _ in res.values() for c in pc},
                        key=lambda c: ["guard", "jab", "cross", "hook", "uppercut"].index(c))
        L = ["# 클래스별 비교 (k-fold 검증)", "", "| 클래스 | " + " | ".join(f"{e} recall | {e} F1" for e in a.exps) + " |",
             "|---|" + "---|---|" * len(a.exps)]
        for c in labels:
            cells = []
            for e in a.exps:
                v = res[e][0].get(c)
                cells += [f"{v['recall']:.2f}", f"{v['f1']:.2f}"] if v else ["–", "–"]
            L.append(f"| {c} | " + " | ".join(cells) + " |")
        L.append("| **전체** | " + " | ".join(f"acc {res[e][1]:.3f} | macro-F1 {res[e][2]:.3f}" for e in a.exps) + " |")
        (out_dir / "compare.md").write_text("\n".join(L) + "\n", encoding="utf-8")
        print("\n" + "\n".join(L))
    json.dump({e: {"acc": r[1], "macro_f1": r[2]} for e, r in res.items()},
              open(out_dir / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
