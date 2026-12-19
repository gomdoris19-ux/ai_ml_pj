"""보고서 그림: 키포인트로 그린 뼈대 (YouTube 화면을 쓰지 않음). 프로젝트 .venv 로 실행.

  python report/make_figures.py strip mixed_yt70 44.2 45.2 --title "hook → uppercut 로 틀림" --out report/figures/fail1.png
  python report/make_figures.py failures E6        # 실패 분석 표의 확신하고 틀린 창 상위 몇 개를 그림으로

뼈대는 p1_2 처리(보간·크기·yaw·좌우 반전) 뒤 좌표. 정면 = x-y, 위에서 본 모습 = x-(−z).
"""
import sys
import csv
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from common import POSE_CONNECTIONS  # noqa: E402

PROC = ROOT / "data/processed/interp_resample_scale_mirror_yaw"
LEFT = {11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31}      # 앞손 쪽 (반전 뒤)


def seg_color(a, b):
    if a in LEFT and b in LEFT:
        return "tab:red"
    if a not in LEFT and b not in LEFT and a > 10 and b > 10:
        return "tab:blue"
    return "0.4"


def draw(ax, P, view):
    X = P[:, 0]
    Y = P[:, 1] if view == "front" else -P[:, 2]
    for a, b in POSE_CONNECTIONS:
        if view == "top" and (a >= 25 or b >= 25 or a <= 10 or b <= 10):
            continue                       # 위에서 본 모습은 상체만 (다리가 겹쳐 보기 어려움)
        if a > 10 or b > 10:
            ax.plot([X[a], X[b]], [Y[a], Y[b]], color=seg_color(a, b), lw=1.6)
    ax.scatter(X[[15, 16]], Y[[15, 16]], s=14, c=["tab:red", "tab:blue"], zorder=3)
    if view == "top":
        ax.scatter([X[0]], [Y[0]], s=10, c="0.4", marker="^")   # 코 = 얼굴 방향
    ax.set_aspect("equal")
    ax.axis("off")


def strip(vid, t0, t1, n=6, title="", out=None, label=""):
    z = np.load(PROC / f"{vid}.npz", allow_pickle=True)
    pose, ts = z["pose"], z["time_s"]
    idx = [int(np.argmin(np.abs(ts - t))) for t in np.linspace(t0, t1, n)]
    fig, axes = plt.subplots(2, n, figsize=(1.35 * n, 3.6))
    allp = pose[idx]
    lim_x = (allp[:, :, 0].min() - 0.1, allp[:, :, 0].max() + 0.1)
    for j, i in enumerate(idx):
        draw(axes[0, j], pose[i], "front")
        axes[0, j].set_xlim(*lim_x)
        axes[0, j].set_ylim(allp[:, :, 1].min() - 0.1, allp[:, :, 1].max() + 0.1)
        axes[0, j].set_title(f"{ts[i]:.2f}s", fontsize=7)
        draw(axes[1, j], pose[i], "top")
        axes[1, j].set_xlim(*lim_x)
        axes[1, j].set_ylim((-allp[:, :, 2]).min() - 0.1, (-allp[:, :, 2]).max() + 0.1)
    axes[0, 0].text(-0.15, 0.5, "front", transform=axes[0, 0].transAxes, rotation=90, va="center", fontsize=7)
    axes[1, 0].text(-0.15, 0.5, "top", transform=axes[1, 0].transAxes, rotation=90, va="center", fontsize=7)
    fig.suptitle(title or f"{vid} {t0:.1f}–{t1:.1f}s {label}", fontsize=9)
    fig.text(0.5, 0.01, "red = lead arm/leg, blue = rear (after southpaw mirroring)", ha="center", fontsize=6.5, color="0.4")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    out = Path(out or ROOT / f"report/figures/{vid}_{t0:.1f}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print("→", out)
    return out


def failures(exp, k=6):
    rows = list(csv.DictReader(open(ROOT / "results" / exp / "cv_predictions.csv", encoding="utf-8")))
    wrong = [r for r in rows if r["true"] != r["pred"]]
    wrong.sort(key=lambda r: -float(r[f"p_{r['pred']}"]))
    seen, outs = set(), []
    for r in wrong:
        if r["video_id"] in seen:
            continue
        seen.add(r["video_id"])
        t0, t1 = float(r["start_s"]), float(r["end_s"])
        title = f"{r['video_id']} ({r['person']}, {r['view']}) {t0:.1f}–{t1:.1f}s: true {r['true']} → pred {r['pred']} ({float(r['p_' + r['pred']]):.2f})"
        outs.append(strip(r["video_id"], t0, t1, title=title,
                          out=ROOT / f"report/figures/fail_{exp}_{len(outs) + 1}.png"))
        if len(outs) >= k:
            break
    return outs


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("strip")
    a.add_argument("vid")
    a.add_argument("t0", type=float)
    a.add_argument("t1", type=float)
    a.add_argument("--n", type=int, default=6)
    a.add_argument("--title", default="")
    a.add_argument("--out")
    a.add_argument("--proc", help="p1_2 결과 폴더 이름 (기본 interp_resample_scale_mirror_yaw)")
    b = sub.add_parser("failures")
    b.add_argument("exp")
    b.add_argument("--k", type=int, default=6)
    x = ap.parse_args()
    if x.cmd == "strip":
        if x.proc:
            global PROC
            PROC = ROOT / "data/processed" / x.proc
        strip(x.vid, x.t0, x.t1, x.n, x.title, x.out)
    else:
        failures(x.exp, x.k)


if __name__ == "__main__":
    main()
