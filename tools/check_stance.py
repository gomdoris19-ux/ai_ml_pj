"""p1 키포인트로 stance(orthodox / southpaw)를 추정한다. sources.csv 의 stance 를 확인하는 용도.

선별 도구의 추정(골반 정렬 후 앞발)은 1차에서 두 영상을 southpaw 로 잘못 봤다 (프레임 확인 후 orthodox 로 정정).
그래서 카메라 각도에 영향을 덜 받는 '몸 기준' 방법을 따로 만들었다.

  1) 프레임마다 앞쪽 방향 f = 어깨선(수평)에 수직인 방향 중 코가 있는 쪽 (권투 자세에서 얼굴은 상대를 본다)
  2) d = (왼발목 − 오른발목) · f  → 양수면 왼발이 앞 = orthodox, 음수면 southpaw
  3) 검출된 프레임의 중앙값과, 양수 프레임 비율을 본다

이 방법이 맞는지는 1차 채택 영상(프레임으로 모두 orthodox 확인)으로 먼저 확인한다.

  python tools/check_stance.py                 # sources.csv 의 trainval 전부
  python tools/check_stance.py --ids mixed_yt47 mixed_yt48
"""
import sys
import csv
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from common import get_paths, load_sources, load_raw_npz  # noqa: E402

NOSE, L_SH, R_SH, L_ANK, R_ANK = 0, 11, 12, 27, 28


def stance_score(world):
    w = world[:, :, :3]
    ok = np.isfinite(w[:, [NOSE, L_SH, R_SH, L_ANK, R_ANK]]).all(axis=(1, 2))
    w = w[ok]
    if len(w) == 0:
        return np.nan, np.nan
    sh = w[:, R_SH] - w[:, L_SH]
    sh[:, 1] = 0                                     # 수평면 (y 가 위쪽)
    f = np.stack([-sh[:, 2], np.zeros(len(sh)), sh[:, 0]], axis=1)   # 어깨선에 수직
    f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-9
    nose = w[:, NOSE] - 0.5 * (w[:, L_SH] + w[:, R_SH])
    f *= np.sign(np.sum(nose * f, axis=1, keepdims=True) + 1e-9)     # 코가 있는 쪽이 앞
    d = np.sum((w[:, L_ANK] - w[:, R_ANK]) * f, axis=1)
    return float(np.median(d)), float(np.mean(d > 0))


def main():
    ap = argparse.ArgumentParser(description="키포인트로 stance 추정")
    ap.add_argument("--data", default="data")
    ap.add_argument("--ids", nargs="+")
    ap.add_argument("--out", help="결과 csv")
    a = ap.parse_args()
    paths = get_paths(a.data)
    rows = [r for r in load_sources(paths["sources"]) if r["split"] == "trainval"]
    if a.ids:
        rows = [r for r in rows if r["video_id"] in set(a.ids)]
    out = []
    for r in rows:
        p = paths["raw"] / f"{r['video_id']}.npz"
        if not p.exists():
            continue
        med, pos = stance_score(load_raw_npz(p)["world"])
        guess = "orthodox" if med > 0 else "southpaw"
        out.append({"video_id": r["video_id"], "person": r["person"], "view": r["view"], "stance_csv": r["stance"],
                    "median_d_m": f"{med:.3f}", "left_front_ratio": f"{pos:.2f}", "guess": guess,
                    "match": int(guess == r["stance"])})
        print(f"{r['video_id']:<12} {r['person']:<16} {r['view']:<5} csv={r['stance']:<8} d={med:+.3f}m "
              f"왼발앞 {pos:.0%} → {guess}{'' if guess == r['stance'] else '  ← 다름'}")
    if a.out and out:
        with open(a.out, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)


if __name__ == "__main__":
    main()
