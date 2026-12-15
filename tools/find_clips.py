"""내가 찍은 녹화(R1~R4)에서 손뼉 위치를 찾아 클립 경계(t_start, t_end)를 sources.csv 에 채운다.

촬영목록대로 한 녹화에 클립 네 개(잽 → 크로스 → 훅 → 어퍼컷)를 연달아 찍고, 클립 끝마다 카메라를 보고 손뼉을 한 번 친다.
손뼉 = 두 손목이 거의 붙음(3D 거리 < --clap-dist m) + 손목이 어깨와 골반 사이 높이.
가드 자세에서도 두 주먹이 가깝지만 보통 15cm 이상 떨어져 있고 턱 높이라 구분된다.

  클립 1 = [첫 검출 + 0.5초, 손뼉 1 − 0.3초]
  클립 k = [손뼉 k−1 + 0.7초, 손뼉 k − 0.3초]

찾은 손뼉 시각과 확인용 그림(results/screening/frames/<녹화>_claps.jpg, git 제외)을 보여 주고,
--write 를 주면 sources.csv 에서 그 파일을 쓰는 줄(# 로 막힌 줄 포함)의 t_start·t_end·date 를 채우고 # 을 지운다.
손뼉이 4개가 아니면 쓰지 않는다 (그림을 보고 --claps 로 직접 시각을 준다).

  python tools/find_clips.py videos/R1_s1_home_front.mp4                 # 찾기만
  python tools/find_clips.py videos/R1_s1_home_front.mp4 --write --date 2026-12-20
  python tools/find_clips.py videos/R1_s1_home_front.mp4 --claps 41.2 83.0 130.5 178.9 --write --date 2026-12-20
"""
import sys
import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from common import get_paths  # noqa: E402

L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP = 11, 12, 15, 16, 23, 24


def scan(video, sample_fps=10.0, complexity=1, max_width=640):
    import mediapipe as mp
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=complexity, smooth_landmarks=True,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"영상을 열 수 없음: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps / sample_fps)))
    ts, W = [], []
    i = -1
    while cap.grab():
        i += 1
        if i % step:
            continue
        ok, fr = cap.retrieve()
        if not ok:
            break
        h, w = fr.shape[:2]
        if w > max_width:
            fr = cv2.resize(fr, (max_width, int(h * max_width / w)))
        r = pose.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        p = np.full((33, 3), np.nan)
        if r.pose_world_landmarks:
            p = np.array([[l.x, -l.y, l.z] for l in r.pose_world_landmarks.landmark])
        ts.append(i / fps)
        W.append(p)
    cap.release()
    pose.close()
    return np.array(ts), np.array(W)


def find_claps(ts, W, clap_dist=0.07, min_gap=8.0):
    d = np.linalg.norm(W[:, L_WR] - W[:, R_WR], axis=1)
    hy = 0.5 * (W[:, L_WR, 1] + W[:, R_WR, 1])
    sh = 0.5 * (W[:, L_SH, 1] + W[:, R_SH, 1])
    hip = 0.5 * (W[:, L_HIP, 1] + W[:, R_HIP, 1])
    cand = (d < clap_dist) & (hy < sh) & (hy > hip)
    cand &= np.isfinite(d)
    claps = []
    for k in np.flatnonzero(cand):
        if claps and ts[k] - claps[-1][0] < min_gap:
            if d[k] < claps[-1][1]:
                claps[-1] = (ts[k], d[k])
            continue
        claps.append((ts[k], d[k]))
    det = np.flatnonzero(np.isfinite(d))
    first = ts[det[0]] if len(det) else 0.0
    return [c[0] for c in claps], first, d


def sheet(video, times, out, width=320):
    cap = cv2.VideoCapture(str(video))
    tiles = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, fr = cap.read()
        if not ok:
            continue
        h, w = fr.shape[:2]
        fr = cv2.resize(fr, (width, int(h * width / w)))
        cv2.putText(fr, f"clap? {t:.1f}s", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        tiles.append(fr)
    cap.release()
    if tiles:
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imencode(".jpg", np.hstack(tiles))[1].tofile(str(out))


def write_sources(path, file_rel, bounds, date):
    lines = path.read_text(encoding="utf-8-sig").split("\n")
    idx = [i for i, l in enumerate(lines) if l.lstrip("#").split(",")[1:2] == [file_rel]]
    if len(idx) != len(bounds):
        raise SystemExit(f"sources.csv 에서 {file_rel} 을 쓰는 줄이 {len(idx)}개인데 클립은 {len(bounds)}개")
    for i, (a, b) in zip(idx, bounds):
        f = lines[i].lstrip("#").split(",")
        f[10], f[11] = f"{a:.1f}", f"{b:.1f}"
        if date:
            f[8] = date
        lines[i] = ",".join(f)
        print(f"  {f[0]}: {a:.1f} ~ {b:.1f} 초")
    path.write_text("\n".join(lines), encoding="utf-8-sig")


def main():
    ap = argparse.ArgumentParser(description="손뼉으로 클립 경계 찾기")
    ap.add_argument("video", help="data 기준 경로 (예: videos/R1_s1_home_front.mp4)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--n-clips", type=int, default=4)
    ap.add_argument("--claps", type=float, nargs="+", help="손뼉 시각을 직접 줌 (초)")
    ap.add_argument("--clap-dist", type=float, default=0.07, help="두 손목 3D 거리 (m)")
    ap.add_argument("--write", action="store_true", help="sources.csv 에 채움")
    ap.add_argument("--date", help="촬영 날짜 YYYY-MM-DD")
    a = ap.parse_args()
    paths = get_paths(a.data)
    video = paths["data"] / a.video
    first = 0.0
    if a.claps:
        claps = sorted(a.claps)
    else:
        ts, W = scan(video)
        claps, first, _ = find_claps(ts, W, a.clap_dist)
        print(f"손뼉 후보 {len(claps)}개: " + ", ".join(f"{c:.1f}" for c in claps))
        out = paths["data"].parent / "results" / "screening" / "frames" / f"{Path(a.video).stem}_claps.jpg"
        sheet(video, claps, out)
        print(f"확인 그림 → {out}")
    if len(claps) != a.n_clips:
        print(f"!! 손뼉이 {a.n_clips}개가 아님 → 그림을 보고 --claps 로 시각을 직접 주세요")
        sys.exit(2)
    starts = [first + 0.5] + [c + 0.7 for c in claps[:-1]]
    bounds = [(s, c - 0.3) for s, c in zip(starts, claps)]
    for k, (s, e) in enumerate(bounds):
        print(f"  클립 {k + 1}: {s:.1f} ~ {e:.1f} 초 ({e - s:.0f}초)")
    if a.write:
        write_sources(paths["sources"], a.video.replace("\\", "/"), bounds, a.date)
        print("sources.csv 를 고쳤어요. 맨 앞 # 이 지워졌는지 확인하세요.")


if __name__ == "__main__":
    main()
