# scripts/p1_create_raw_keypoints.py
#
# sources.csv 에 적힌 영상(직접 찍은 로컬 영상 + YouTube URL)에서 MediaPipe Pose 키포인트를 뽑는다.
#
# 출력: data/raw_keypoints/<video_id>.npz
#   data          (N_det*33, 6)  [frame, landmark, x, y, z, visibility]
#                 - 원본 베이스라인과 같은 형식 (원본 p2 도 그대로 읽을 수 있음). 검출된 프레임만, frame = 처리한 프레임 번호
#                 - 3D world 좌표 (m, 원점 = 골반 중심, y 는 위쪽이 + 가 되도록 뒤집음 — 원본과 같음)
#   world         (T, 33, 4)     [x, y, z, visibility]  모든 프레임. 미검출 프레임은 NaN
#   image         (T, 33, 3)     [u_px, v_px, visibility] 2D 이미지 좌표(픽셀). p4 에서 원본 영상 위에 뼈대를 그릴 때 쓴다
#   detected      (T,)  bool     프레임별 검출 여부 (p1_2 보간·자르기 판단에 씀)
#   timestamps_ms (T,)  float    프레임별 영상 시간 (ms). p1_2 에서 30fps 로 다시 샘플링할 때 씀
#   video_frame   (T,)  int      원본 영상의 프레임 번호 (t_start 로 앞을 잘랐을 때도 원본 기준)
#   fps, width, height, n_frames, n_detected  (scalar)
# 출력: data/raw_keypoints/<video_id>_meta.json   (위 scalar + url, stream, 검출률)
# 출력: data/raw_keypoints/detection_report.csv     (영상별 검출률 모음. 90% 미만은 warn=1)
#
# 지난 과제(AI_ML_Python_Final_old)에서 고친 p1 에서 가져온 기능:
#   2D 이미지 좌표, 프레임별 검출 여부, 타임스탬프 저장, --test 옵션
#   (--test 는 이번에는 sources.csv 의 split=test 영상만 처리하는 뜻으로 바꿨다.
#    train/test 구분을 폴더가 아니라 sources.csv 한곳에서만 관리해야 실수로 섞이지 않는다.)
#
# 사용 예
#   python scripts/p1_create_raw_keypoints.py                 # sources.csv 의 모든 영상 (이미 있는 npz 는 건너뜀)
#   python scripts/p1_create_raw_keypoints.py --test          # split=test 영상만
#   python scripts/p1_create_raw_keypoints.py --ids jab_yt01 --force

import sys
import csv
import json
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from common import get_paths, add_data_arg, load_sources, N_LM  # noqa: E402

DETECTION_WARN = 0.90   # 계획서 기준: 검출률 90% 미만 영상은 빼거나 따로 표시


def download_youtube(url, out_path):
    """YouTube 영상을 out_path(.mp4)로 받는다. 파일 이름은 제목 대신 video_id 를 써서 항상 같게 한다."""
    from pytubefix import YouTube
    yt = YouTube(url)
    # 영상+음성 한 파일(progressive) 중 가장 높은 해상도. 없으면 영상만 있는 mp4 (포즈 추출에 음성은 필요 없음)
    stream = (yt.streams.filter(progressive=True, file_extension="mp4")
              .order_by("resolution").desc().first())
    if stream is None:
        stream = (yt.streams.filter(only_video=True, file_extension="mp4")
                  .order_by("resolution").desc().first())
    info = {"title": yt.title, "itag": stream.itag, "resolution": stream.resolution,
            "fps": getattr(stream, "fps", None), "progressive": stream.is_progressive}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        print(f"  이미 받은 영상 → {out_path}")
    else:
        stream.download(output_path=str(out_path.parent), filename=out_path.name)
        print(f"  다운로드 → {out_path}  {info}")
    return info


def _float_or_none(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def extract_3d_keypoints(video_path, out_path, t_start=None, t_end=None, complexity=2):
    """영상 한 개에서 키포인트를 뽑아 npz 로 저장하고 메타정보 dict 를 돌려준다."""
    import mediapipe as mp
    # 영상마다 모델을 새로 만든다. 원본은 모델 하나를 모든 영상에 썼는데,
    # 그러면 앞 영상의 추적 상태(smooth_landmarks)가 다음 영상 첫 프레임에 섞일 수 있다.
    pose_model = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=complexity,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없음: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    world_frames, image_frames, detected, timestamps, video_frame = [], [], [], [], []
    pbar = tqdm(total=n_reported, desc=Path(video_path).name, ascii=True, dynamic_ncols=False)
    idx = -1
    while True:
        # grab 으로 프레임을 읽고, 쓸 프레임만 retrieve 로 풀어 낸다.
        # t_start 이전 프레임은 이미지로 바꾸지 않아 긴 YouTube 영상 뒤쪽 구간을 뽑을 때 빨라진다 (결과는 같음)
        if not cap.grab():
            break
        idx += 1
        pbar.update(1)
        t_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if not (t_ms > 0 or idx == 0):          # 일부 코덱은 POS_MSEC 를 0 으로 준다
            t_ms = idx / fps * 1000.0
        t_s = t_ms / 1000.0
        if t_start is not None and t_s < t_start:
            continue
        if t_end is not None and t_s > t_end:
            break
        ret, frame = cap.retrieve()
        if not ret:
            break

        res = pose_model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        world = np.full((N_LM, 4), np.nan)
        image = np.full((N_LM, 3), np.nan)
        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                world[i] = [lm.x, -lm.y, lm.z, lm.visibility]     # 원본처럼 y 를 뒤집어 위쪽이 +
        if res.pose_landmarks:
            for i, lm in enumerate(res.pose_landmarks.landmark):
                image[i] = [lm.x * width, lm.y * height, lm.visibility]
        world_frames.append(world)
        image_frames.append(image)
        detected.append(bool(res.pose_world_landmarks))
        timestamps.append(t_ms)
        video_frame.append(idx)
    cap.release()
    pbar.close()
    pose_model.close()

    world_all = np.stack(world_frames) if world_frames else np.empty((0, N_LM, 4))
    image_all = np.stack(image_frames) if image_frames else np.empty((0, N_LM, 3))
    detected = np.array(detected, dtype=bool)
    timestamps = np.array(timestamps, dtype=float)
    video_frame = np.array(video_frame, dtype=int)
    T = len(detected)

    # 원본 형식 (N_det*33, 6): 검출된 프레임만
    rows = []
    for f in np.flatnonzero(detected):
        for i in range(N_LM):
            x, y, z, v = world_all[f, i]
            rows.append([f, i, x, y, z, v])
    df = pd.DataFrame(rows, columns=["frame", "landmark", "x", "y", "z", "visibility"])

    n_det = int(detected.sum())
    rate = n_det / T if T else 0.0
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, data=df.to_numpy(), world=world_all, image=image_all, detected=detected,
             timestamps_ms=timestamps, video_frame=video_frame, fps=fps, width=width, height=height,
             n_frames=T, n_detected=n_det)
    return {"fps": fps, "width": width, "height": height, "n_frames": T,
            "n_frames_reported": n_reported, "n_detected": n_det, "detection_rate": rate,
            "duration_s": T / fps if fps else None, "t_start": t_start, "t_end": t_end}


REPORT_COLS = ["video_id", "class", "person", "split", "fps", "n_frames", "n_detected", "detection_rate", "warn"]


def report_row(r, meta):
    rate = meta.get("detection_rate", 0.0)
    return {"video_id": r["video_id"], "class": r["class"], "person": r["person"], "split": r["split"],
            "fps": f"{meta.get('fps', 0):.3f}", "n_frames": meta.get("n_frames"),
            "n_detected": meta.get("n_detected"), "detection_rate": f"{rate:.3f}",
            "warn": int(rate < DETECTION_WARN)}


def write_report(raw_dir, rows):
    """영상별 검출률을 detection_report.csv 에 합쳐 쓴다 (이번에 처리 안 한 영상의 기존 줄은 유지)."""
    path = Path(raw_dir) / "detection_report.csv"
    old = {}
    if path.exists():
        with open(path, encoding="utf-8-sig", newline="") as f:
            old = {r["video_id"]: r for r in csv.DictReader(f)}
    for r in rows:
        old[r["video_id"]] = r
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REPORT_COLS, extrasaction="ignore")
        w.writeheader()
        for k in sorted(old):
            w.writerow(old[k])
    return path


def main():
    ap = argparse.ArgumentParser(description="sources.csv 의 영상에서 MediaPipe 키포인트 추출")
    add_data_arg(ap)
    ap.add_argument("--ids", nargs="+", help="처리할 video_id (생략하면 전부)")
    ap.add_argument("--split", choices=["trainval", "test", "demo"], help="이 split 의 영상만 처리")
    ap.add_argument("--test", action="store_true", help="--split test 와 같음 (지난 과제 p1 의 옵션)")
    ap.add_argument("--force", action="store_true", help="이미 npz 가 있어도 다시 추출")
    ap.add_argument("--complexity", type=int, default=2, help="MediaPipe model_complexity (원본 2)")
    args = ap.parse_args()
    if args.test:
        args.split = "test"

    paths = get_paths(args.data)
    sources = load_sources(paths["sources"])
    if args.ids:
        sources = [r for r in sources if r["video_id"] in set(args.ids)]
    if args.split:
        sources = [r for r in sources if r["split"] == args.split]
    print(f"처리할 영상: {len(sources)}개")

    report = []
    for r in sources:
        vid = r["video_id"]
        out = paths["raw"] / f"{vid}.npz"
        meta_path = paths["raw"] / f"{vid}_meta.json"
        if out.exists() and not args.force:
            print(f"[skip] {vid}: 이미 있음 (--force 로 다시 추출)")
            if meta_path.exists():
                with open(meta_path, encoding="utf-8") as f:
                    report.append(report_row(r, json.load(f)))
            continue

        # 영상 파일 찾기: file 열(데이터 폴더 기준 경로)이 있으면 그것, 없으면 videos/<id>.mp4
        video_path = paths["data"] / r["file"] if r["file"] else paths["videos"] / f"{vid}.mp4"
        stream_info = None
        if not video_path.exists():
            if r["url"]:
                print(f"[download] {vid}: {r['url']}")
                try:
                    stream_info = download_youtube(r["url"], video_path)
                except Exception as e:  # 다운로드 실패해도 다른 영상은 계속 처리
                    print(f"  !! 다운로드 실패: {e}")
                    continue
            else:
                print(f"  !! {vid}: 영상 파일 없음 ({video_path}), url 도 없음 → 건너뜀")
                continue

        print(f"[extract] {vid}  ({r['class']}, {r['person']}, {r['view']}, {r['stance']})")
        meta = extract_3d_keypoints(video_path, out, _float_or_none(r["t_start"]), _float_or_none(r["t_end"]),
                                    args.complexity)
        try:
            rel = str(video_path.relative_to(paths["data"]))
        except ValueError:
            rel = str(video_path)
        meta.update({"video_id": vid, "video_path": rel, "url": r["url"], "stream": stream_info,
                     "source_row": r})
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        row = report_row(r, meta)
        print(f"  frames={meta['n_frames']}, detected={meta['n_detected']} ({meta['detection_rate']:.1%}), "
              f"fps={meta['fps']:.2f}" + ("   ⚠ 검출률 90% 미만: 영상을 빼거나 보고서에 따로 표시" if row["warn"] else ""))
        report.append(row)

    if report:
        path = write_report(paths["raw"], report)
        n_warn = sum(int(r["warn"]) for r in report)
        print(f"\n검출률 보고서 → {path}  (90% 미만 {n_warn}개)")


if __name__ == "__main__":
    main()
