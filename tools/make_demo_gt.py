"""데모 콤비네이션(R5) 정답 초안 만들기.

데모는 촬영목록의 순서표대로 치므로, p1_2 가 찾은 펀치(피크)를 순서표의 펀치 순서에 맞춰 라벨을 붙이면 된다.
피크를 놓치거나 더 찾을 수 있어서, 손(앞손 L / 뒷손 R) 순서로 정렬(편집 거리 DP)해 맞춘다.
  - 맞춘 피크: 순서표의 라벨
  - 순서표에 없는 피크(손짓·스텝): other  → p4 정답에서 무시
  - 순서표에는 있는데 못 찾은 펀치: 목록으로 알려 줌 (그림을 보고 직접 넣어야 함)

출력
  data/annotations/combo_demo_draft.csv   (idx, start, end, peak, label, hand, expect)
  data/annotations/plots/combo_demo_punches.jpg  (피크 프레임 + 라벨, git 제외)
확인 후
  python tools/make_punch_labels.py --set combo_demo 7=hook ...   # 틀린 것 고치기 (번호=라벨)
  python tools/make_demo_gt.py --final                              # → data/annotations/combo_demo.csv (p4 --gt)

  python tools/make_demo_gt.py          # 초안
"""
import sys
import csv
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))
from common import get_paths, load_sources  # noqa: E402
import make_punch_labels as mpl  # noqa: E402

# 촬영목록 R5 순서표. 1 잽, 2 크로스, 3 앞손 훅, 4 뒷손 훅, 5 앞손 어퍼컷, 6 뒷손 어퍼컷
SEQUENCE = [1, 1, 1] + [2, 2, 2] + [3, 4] * 2 + [5, 6] * 2 + [1, 2] * 3 + [1, 2, 3] * 2 + [1, 1, 2] * 2 \
    + [3, 6] * 2 + [1, 2, 5, 2] * 2
NUM = {1: ("jab", "L"), 2: ("cross", "R"), 3: ("hook", "L"), 4: ("hook", "R"), 5: ("uppercut", "L"),
       6: ("uppercut", "R")}


def align(det_hands, exp_hands):
    """편집 거리 정렬. 반환: 검출 인덱스 → 순서표 인덱스 (없으면 None)"""
    n, m = len(det_hands), len(exp_hands)
    INF = 10 ** 9
    D = [[INF] * (m + 1) for _ in range(n + 1)]
    B = [[None] * (m + 1) for _ in range(n + 1)]
    D[0][0] = 0
    for i in range(n + 1):
        for j in range(m + 1):
            if i and D[i - 1][j] + 1 < D[i][j]:                                   # 검출만 있음 (other)
                D[i][j], B[i][j] = D[i - 1][j] + 1, "del"
            if j and D[i][j - 1] + 1 < D[i][j]:                                   # 못 찾은 펀치
                D[i][j], B[i][j] = D[i][j - 1] + 1, "ins"
            if i and j:
                c = D[i - 1][j - 1] + (0 if det_hands[i - 1] == exp_hands[j - 1] else 2)
                if c < D[i][j]:
                    D[i][j], B[i][j] = c, "match"
    i, j, mp = n, m, {}
    missing = []
    while i or j:
        b = B[i][j]
        if b == "match":
            mp[i - 1] = j - 1 if det_hands[i - 1] == exp_hands[j - 1] else None
            if mp[i - 1] is None:
                missing.append(j - 1)
            i, j = i - 1, j - 1
        elif b == "del":
            mp[i - 1] = None
            i -= 1
        else:
            missing.append(j - 1)
            j -= 1
    return mp, sorted(missing)


def main():
    ap = argparse.ArgumentParser(description="데모 정답 초안")
    ap.add_argument("--data", default="data")
    ap.add_argument("--id", default="combo_demo")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    paths = get_paths(a.data)
    vid = a.id
    if a.final:
        rows = mpl.read_csv(paths["annotations"] / f"{vid}_draft.csv")
        out = [{**r, "label": r["label"] if r["label"] in mpl.PUNCH_CLASSES else "other"} for r in rows]
        mpl.write_csv(paths["annotations"] / f"{vid}.csv", out, ["start", "end", "peak", "label", "hand"])
        print(f"→ annotations/{vid}.csv (펀치 {sum(r['label'] != 'other' for r in out)}개)")
        return
    src = {r["video_id"]: r for r in load_sources(paths["sources"])}
    if vid not in src:
        raise SystemExit(f"sources.csv 에 {vid} 줄이 없음 (맨 앞 # 을 지웠는지 확인)")
    auto = mpl.read_csv(paths["annotations"] / f"{vid}_auto.csv")
    exp = [NUM[k] for k in SEQUENCE]
    mp, missing = align([e["hand"] for e in auto], [h for _, h in exp])
    rows = []
    for i, e in enumerate(auto):
        j = mp.get(i)
        lab = exp[j][0] if j is not None else "skip"
        rows.append({"idx": i, "start": e["start"], "end": e["end"], "peak": e["peak"], "label": lab,
                     "hand": e["hand"], "lead_rear": mpl.lead_rear(e["hand"]), "score": e.get("score", ""),
                     "guess": f"#{SEQUENCE[j]}" if j is not None else "-", "elbow_deg": "", "elbow_h": "", "fist_h": ""})
    mpl.write_csv(paths["annotations"] / f"{vid}_draft.csv", rows, mpl.COLS)
    row = src[vid]
    video = paths["data"] / row["file"]
    mpl.sheet(video, rows, paths["annotations"] / "plots" / f"{vid}_punches.jpg")
    print(f"순서표 펀치 {len(SEQUENCE)}개, 검출 {len(auto)}개, 맞춤 {sum(v is not None for v in mp.values())}개, "
          f"순서표에 없는 검출 {sum(v is None for v in mp.values())}개 (skip)")
    if missing:
        print("못 찾은 순서표 펀치 (순번, 번호): " + ", ".join(f"{j + 1}:#{SEQUENCE[j]}" for j in missing))
    print(f"→ annotations/{vid}_draft.csv, plots/{vid}_punches.jpg  (그림을 보고 --set 으로 고친 뒤 --final)")


if __name__ == "__main__":
    main()
