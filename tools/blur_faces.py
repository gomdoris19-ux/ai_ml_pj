"""내가 찍은 영상에서 얼굴을 흐린 사본을 만든다 (보고서 캡처·공유용). 원본은 그대로 둔다.

키포인트 추출(p1)은 항상 원본 영상으로 한다. 흐린 영상으로 추출하면 얼굴 랜드마크(0~10)가
달라져 모델 입력이 바뀌기 때문이다. 이 도구의 결과는 보여 주는 용도로만 쓴다.
데모 오버레이는 p4 --blur-face 가 p1 의 얼굴 좌표로 직접 흐린다 (run_test_demo.py eval 이 켬).

  python tools/blur_faces.py videos/R1_s1_home_front.mp4            # → videos/R1_s1_home_front_blur.mp4
  python tools/blur_faces.py videos/R5_demo.mp4 --out videos/R5_demo_blur.mp4

얼굴 위치 = MediaPipe Pose 의 코·눈·귀(0~10) 좌표 (common.face_box). 사람을 못 찾은 프레임은
직전 위치를 1초까지 쓰고, 그보다 길면 화면 위쪽 35% 를 가린다. 소리는 남지 않는다.
"""
import sys
import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from common import get_paths, face_box, blur_face  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="영상의 얼굴을 흐린 사본 만들기")
    ap.add_argument("video", help="data 기준 경로 (예: videos/R1_s1_home_front.mp4)")
    ap.add_argument("--out", help="data 기준 출력 경로 (생략하면 <이름>_blur.mp4)")
    ap.add_argument("--data", default="data")
    a = ap.parse_args()

    import mediapipe as mp
    paths = get_paths(a.data)
    src = paths["data"] / a.video
    dst = paths["data"] / a.out if a.out else src.with_name(src.stem + "_blur.mp4")
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise SystemExit(f"영상을 열 수 없음: {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1, smooth_landmarks=True)

    last_box, miss, n_found = None, 999, 0
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        r = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        box = None
        if r.pose_landmarks:
            pts = np.array([[l.x * W, l.y * H] for l in r.pose_landmarks.landmark])
            box = face_box(pts)
        if box is not None:
            last_box, miss = box, 0
            n_found += 1
        else:
            miss += 1
            if miss > fps:
                last_box = (0, 0, W, H * 0.35)
        blur_face(frame, last_box)
        writer.write(frame)
        if i % 300 == 0:
            print(f"  {i}/{n}", flush=True)
    writer.release()
    cap.release()
    pose.close()
    print(f"얼굴 찾음 {n_found}/{i} 프레임 ({n_found / max(i, 1):.1%}) → {dst}")


if __name__ == "__main__":
    main()
