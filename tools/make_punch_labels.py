"""섞인 구간(mixed)의 펀치별 라벨 만들기.

따라하기·강습 영상은 잽·크로스·훅·어퍼컷이 섞여 나와 구간 하나를 한 클래스로 라벨링할 수 없다.
대신 p1_2 가 자동으로 찾은 펀치(피크)마다 라벨을 단다. 그러면 섞인 구간도 학습 데이터로 쓸 수 있다.

순서
  1) draft: p1_2 의 annotations/<id>_auto.csv 를 읽어
       - 손을 앞손/뒷손(lead/rear)으로 채우고 (p1_2 가 southpaw 를 반전한 뒤 검출하므로 hand L = 앞손)
       - 펀치 종류는 피크 순간의 팔 모양으로 추정만 해 둔다 (arm_guess). 사람이 프레임을 보고 확인·수정한다
           팔꿈치가 펴짐(각도 ≥ straight_deg)         → 앞손 jab / 뒷손 cross
           굽음 + 주먹이 팔꿈치보다 위, 팔꿈치는 어깨 아래 → uppercut (아래에서 위로 올려 침)
           굽음 + 팔꿈치가 어깨 높이 근처               → hook (팔꿈치를 들고 옆으로 돌려 침)
       - 피크 시각의 프레임을 번호와 함께 한 장으로 모은다 → annotations/plots/<id>_punches.jpg (git 제외: YouTube 캡처)
     출력: annotations/<id>_draft.csv
  2) 사람이 그림을 보고 draft 의 label 을 고친다 (빼야 할 피크는 label 을 skip 으로).
     python tools/make_punch_labels.py --set <id> 3=hook 4=hook 7=skip ...   # 번호=라벨 로 고치기
  3) final: draft → annotations/<id>.csv (skip 은 other 로 남겨 p2 에서 그 창을 버림). p2·p4 는 <id>.csv 를 자동 결과보다 우선 쓴다.

사용 예
  python tools/make_punch_labels.py --draft mixed_yt01 mixed_yt02
  python tools/make_punch_labels.py --set mixed_yt01 5=hook 6=uppercut 9=skip
  python tools/make_punch_labels.py --final mixed_yt01
"""
import sys
import csv
import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from common import (get_paths, load_sources, load_raw_npz, PUNCH_CLASSES,  # noqa: E402
                    L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST, L_HIP, R_HIP)

RULES = ROOT / "tools" / "punch_label_rules.csv"


def rule_label(rule, lr):
    """행마다 근거가 분명한 사전 라벨 (punch_label_rules.csv). 사람이 프레임을 보고 틀린 것만 고친다.
    팔 모양(피크 순간 팔꿈치 각도·높이, 손목 변위 방향)으로 자동 추정하는 것은 실제 영상에서 클래스 간 분포가 크게 겹쳐
    (크로스 팔꿈치 각도 중앙값 102°, 어퍼컷 손목 위쪽 변위 중앙값 0.04) 쓰지 않았다. 추정값은 elbow_* 열에 참고로만 남긴다."""
    return {"straight": "jab" if lr == "lead" else "cross",
            "hook": "hook", "uppercut": "uppercut",
            "lead_hook": "hook" if lr == "lead" else "skip",
            "jab_rearhook": "jab" if lr == "lead" else "hook",
            # 2차 영상에서 추가 (화면 글자·제목으로 손별 펀치가 정해진 구간)
            "rear_hook": "hook" if lr == "rear" else "skip",              # 뒷손 훅 강의: 앞손은 잽·가드 섞임 → 프레임으로
            "jab_rearupper": "jab" if lr == "lead" else "uppercut",      # 화면 글자 JAB, REAR UPPER
            "cross_leadupper": "uppercut" if lr == "lead" else "cross",  # 화면 글자 CROSS, L. UPPER
            }[rule]


COLS = ["idx", "start", "end", "peak", "label", "hand", "lead_rear", "score", "guess", "elbow_deg", "elbow_h", "fist_h"]
STRAIGHT_DEG = 140.0


def arm_shape(raw, t, side):
    """피크 시각 t 의 팔 모양. side = 'L'/'R' (해부학적 손). 높이는 어깨 기준, 몸통 길이로 나눈 값 (y 위쪽 +)."""
    w = raw["world"][:, :, :3]
    i = int(np.argmin(np.abs(raw["times"] - t)))
    S, E, W = (L_SHOULDER, L_ELBOW, L_WRIST) if side == "L" else (R_SHOULDER, R_ELBOW, R_WRIST)
    f = w[i]
    if not np.isfinite(f[[S, E, W]]).all():
        return np.nan, np.nan, np.nan
    torso = np.nanmedian(np.linalg.norm(0.5 * (w[:, L_SHOULDER] + w[:, R_SHOULDER]) - 0.5 * (w[:, L_HIP] + w[:, R_HIP]), axis=1))
    a, b = f[S] - f[E], f[W] - f[E]
    ang = float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9), -1, 1))))
    return ang, float((f[E, 1] - f[S, 1]) / torso), float((f[W, 1] - f[S, 1]) / torso)


def arm_guess(lr, ang, eh, wh):
    if not np.isfinite(ang):
        return "jab" if lr == "lead" else "cross"
    if ang >= STRAIGHT_DEG:
        return "jab" if lr == "lead" else "cross"
    if wh - eh > 0.25 and eh < -0.25:
        return "uppercut"
    return "hook"


def lead_rear(hand):
    """p1_2 는 southpaw 를 좌우 반전한 뒤 검출하므로 _auto.csv 의 hand 는 이미 L = 앞손, R = 뒷손."""
    return "lead" if hand == "L" else "rear"


def read_csv(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(p, rows, cols):
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def sheet(video, rows, out, width=240, cols=6):
    cap = cv2.VideoCapture(str(video))
    tiles = []
    for r in rows:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(r["peak"]) * 1000)
        ok, fr = cap.read()
        if not ok:
            continue
        h, w = fr.shape[:2]
        fr = cv2.resize(fr, (width, int(h * width / w)))
        cv2.putText(fr, f"#{r['idx']} {r['lead_rear']} {r['label']}", (3, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2)
        tiles.append(fr)
    cap.release()
    if not tiles:
        return
    hh = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, hh - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    img = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    out.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
    buf.tofile(str(out))


def draft(paths, src, vid):
    row = src[vid]
    auto = paths["annotations"] / f"{vid}_auto.csv"
    if not auto.exists():
        raise SystemExit(f"{auto} 없음 → p1_2 를 먼저 실행")
    raw = load_raw_npz(paths["raw"] / f"{vid}.npz")
    rules = {r["video_id"]: r["rule"] for r in read_csv(RULES)} if RULES.exists() else {}
    rows = []
    for i, e in enumerate(read_csv(auto)):
        lr = lead_rear(e["hand"])
        # 해부학적 손: orthodox 앞손 = 왼손, southpaw 앞손 = 오른손 (raw 는 반전 전 좌표)
        side = ("L" if lr == "lead" else "R") if row["stance"] != "southpaw" else ("R" if lr == "lead" else "L")
        ang, eh, wh = arm_shape(raw, float(e["peak"]), side)
        g = arm_guess(lr, ang, eh, wh)
        lab = rule_label(rules[vid], lr) if vid in rules else (e["label"] if e["label"] in PUNCH_CLASSES else g)
        rows.append({"idx": i, "start": e["start"], "end": e["end"], "peak": e["peak"], "label": lab,
                     "hand": e["hand"], "lead_rear": lr, "score": e["score"], "guess": g,
                     "elbow_deg": f"{ang:.0f}", "elbow_h": f"{eh:.2f}", "fist_h": f"{wh:.2f}"})
    write_csv(paths["annotations"] / f"{vid}_draft.csv", rows, COLS)
    video = paths["data"] / row["file"] if row["file"] else paths["videos"] / f"{vid}.mp4"
    sheet(video, rows, paths["annotations"] / "plots" / f"{vid}_punches.jpg")
    print(f"{vid}: 펀치 {len(rows)}개 (앞손 {sum(r['lead_rear'] == 'lead' for r in rows)}) 추정 "
          + ", ".join(f"{c} {sum(r['label'] == c for r in rows)}" for c in PUNCH_CLASSES)
          + f" → {vid}_draft.csv, plots/{vid}_punches.jpg")


def set_labels(paths, vid, pairs):
    p = paths["annotations"] / f"{vid}_draft.csv"
    rows = read_csv(p)
    for kv in pairs:
        k, v = kv.split("=")
        if v not in PUNCH_CLASSES + ["skip"]:
            raise SystemExit(f"라벨은 {PUNCH_CLASSES} 또는 skip: {kv}")
        for idx in k.split(","):
            if "-" in idx:
                a, b = map(int, idx.split("-"))
                ids = range(a, b + 1)
            else:
                ids = [int(idx)]
            for i in ids:
                rows[i]["label"] = v
    write_csv(p, rows, COLS)
    print(f"{vid}: " + ", ".join(f"{c} {sum(r['label'] == c for r in rows)}" for c in PUNCH_CLASSES + ["skip"]))


def final(paths, vid):
    """draft → <id>.csv. skip 한 피크도 지우지 않고 label=other 로 남긴다.
    지우면 p2 가 그 구간을 '펀치 없음' 으로 보고 guard 창으로 만들어 버린다 (손짓·틀린 동작이 guard 로 섞임).
    other 는 학습 클래스가 아니므로 p2 에서 그 펀치가 걸친 창은 버려진다 (p1_2 손 규칙의 other 와 같은 처리)."""
    rows = []
    for r in read_csv(paths["annotations"] / f"{vid}_draft.csv"):
        if r["label"] in PUNCH_CLASSES:
            rows.append(r)
        elif r["label"] == "skip":
            rows.append({**r, "label": "other"})
    write_csv(paths["annotations"] / f"{vid}.csv", rows, ["start", "end", "peak", "label", "hand", "score"])
    n = sum(r["label"] in PUNCH_CLASSES for r in rows)
    print(f"{vid}: 확정 {n}개 (+ 제외 피크 {len(rows) - n}개는 other) → annotations/{vid}.csv")


def main():
    ap = argparse.ArgumentParser(description="섞인 구간의 펀치별 라벨")
    ap.add_argument("--data", default="data")
    ap.add_argument("--draft", nargs="+")
    ap.add_argument("--set", nargs="+", help="<id> 번호=라벨 ... (번호는 3 / 3,5 / 3-7)")
    ap.add_argument("--final", nargs="+")
    ap.add_argument("--sheet", nargs="+", help="draft 의 현재 라벨로 확인 그림만 다시 그림")
    a = ap.parse_args()
    paths = get_paths(a.data)
    src = {r["video_id"]: r for r in load_sources(paths["sources"])}
    for vid in a.draft or []:
        draft(paths, src, vid)
    if a.set:
        set_labels(paths, a.set[0], a.set[1:])
    for vid in a.sheet or []:
        row = src[vid]
        video = paths["data"] / row["file"] if row["file"] else paths["videos"] / f"{vid}.mp4"
        sheet(video, read_csv(paths["annotations"] / f"{vid}_draft.csv"), paths["annotations"] / "plots" / f"{vid}_punches.jpg")
    for vid in a.final or []:
        final(paths, vid)


if __name__ == "__main__":
    main()
