"""데모 두 개(정면·45°)를 제목 카드와 함께 이어 붙여 제출용 MP4 하나로 만든다 (H.264, 소리 없음).
각 데모가 1분이 안 되므로(앞뒤 카메라 놓는 장면을 잘라서) 이어 붙여 1~3분 조건을 맞춘다.

  pip install imageio-ffmpeg   (ffmpeg 실행 파일이 들어 있음. 이미 ffmpeg 가 있으면 --ffmpeg 로 경로를 줌)
  python tools/join_demos.py
→ results/<최종 모델>/predict_final/demo_front_45_h264.mp4
"""
import sys
import argparse
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PARTS = [("combo_demo", ["Demo 1 / 2", "camera: FRONT", "combination 44 punches", "",
                         "red border = wrong prediction"]),
         ("combo_demo_45", ["Demo 2 / 2", "camera: 45 deg (right-front)", "combination 40 punches", "",
                            "red border = wrong prediction"])]


def card(path, w, h, fps, lines, sec=2.0):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    img = np.zeros((h, w, 3), np.uint8)
    base = w / 480
    widest = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, base, 2)[0][0] for t in lines if t)
    fs = base * min(1.0, 0.9 * w / widest)                     # 가장 긴 줄이 화면 폭 90% 안에 들어가게
    gap = int(60 * fs)
    for i, t in enumerate(lines):
        size = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)[0]
        cv2.putText(img, t, ((w - size[0]) // 2, h // 2 - gap * 2 + i * gap), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    (255, 255, 255) if i else (0, 200, 255), 2 if i else 3, cv2.LINE_AA)
    for _ in range(int(sec * fps)):
        out.write(img)
    out.release()


def main():
    ap = argparse.ArgumentParser(description="데모 두 개를 이어 붙여 제출용 MP4 만들기")
    ap.add_argument("--exp", default=None, help="생략하면 results/final_model.txt")
    ap.add_argument("--ffmpeg", default=None)
    a = ap.parse_args()
    exp = a.exp or (ROOT / "results/final_model.txt").read_text(encoding="utf-8").split()[0]
    d = ROOT / "results" / exp / "predict_final"
    ff = a.ffmpeg
    if ff is None:
        try:
            import imageio_ffmpeg
            ff = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            raise SystemExit("ffmpeg 가 필요: pip install imageio-ffmpeg 또는 --ffmpeg <경로>")
    vids = [d / f"{v}_overlay.mp4" for v, _ in PARTS]
    for v in vids:
        if not v.exists():
            raise SystemExit(f"{v} 없음 → python tools/run_test_demo.py eval 먼저")
    c = cv2.VideoCapture(str(vids[0]))
    w, h, fps = int(c.get(3)), int(c.get(4)), c.get(5)
    c.release()
    with tempfile.TemporaryDirectory() as tmp:
        inputs = []
        for (vid, lines), v in zip(PARTS, vids):
            cp = Path(tmp) / f"{vid}_card.mp4"
            card(cp, w, h, fps, lines)
            inputs += [cp, v]
        out = d / "demo_front_45_h264.mp4"
        cmd = [ff, "-hide_banner", "-loglevel", "error", "-y"]
        for p in inputs:
            cmd += ["-i", str(p)]
        n = len(inputs)
        flt = "".join(f"[{i}:v]scale={w}:{h},setsar=1,fps={fps}[v{i}];" for i in range(n)) + \
              "".join(f"[v{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[out]"
        cmd += ["-filter_complex", flt, "-map", "[out]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                "-preset", "medium", "-movflags", "+faststart", "-an", str(out)]
        subprocess.run(cmd, check=True)
    print(f"→ {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
