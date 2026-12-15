"""영상에서 지정 시각들의 프레임을 한 장(격자)으로 모은다. 선별·채택 때 사람이 직접 보는 용도.

  python tools/grab_frames.py <영상> <출력.jpg> --t 0 4 8 ...        # 지정 시각
  python tools/grab_frames.py <영상> <출력.jpg> --range 10 30 --step 2  # 구간을 일정 간격으로
출력은 results/screening/frames/ 아래에 두면 git 에 올라가지 않는다 (YouTube 캡처, 저작권).
"""
import argparse
from pathlib import Path
import cv2
import numpy as np


def grab(video, times, width=320, cols=5):
    cap = cv2.VideoCapture(str(video))
    tiles = []
    for tt in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, tt * 1000)
        ok, fr = cap.read()
        if not ok:
            continue
        h, w = fr.shape[:2]
        fr = cv2.resize(fr, (width, int(h * width / w)))
        cv2.putText(fr, f"{tt:.1f}s", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        tiles.append(fr)
    cap.release()
    if not tiles:
        return None
    hh = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, hh - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--t", type=float, nargs="+")
    ap.add_argument("--range", type=float, nargs=2)
    ap.add_argument("--step", type=float, default=2.0)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--cols", type=int, default=5)
    a = ap.parse_args()
    times = a.t or list(np.arange(a.range[0], a.range[1] + 1e-6, a.step))
    img = grab(a.video, times, a.width, a.cols)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
    buf.tofile(a.out)          # 한글 경로
    print(a.out)


if __name__ == "__main__":
    main()
