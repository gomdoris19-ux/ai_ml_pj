"""YouTube 후보 영상 자동 선별 도구.

강습 영상은 말하는 장면, 클로즈업, 화면 전환이 길어서 쓸 수 있는 구간(펀치 한 종류를 고정 카메라·전신으로
반복하는 구간)이 짧다. 83개 후보를 사람이 처음부터 끝까지 다 보는 대신, 빠르게 키포인트를 뽑아
'쓸 만한 구간'을 자동으로 제안하고 사람은 제안 구간만 확인한다.

빠른 선별 (전체 추출은 너무 오래 걸림)
  - 초당 5프레임만 MediaPipe 에 넣고, model_complexity=1, 가로 640px 로 줄여서 처리
시간축으로 계산하는 것
  - 검출 여부, 발목·발끝 visibility (전신이 보이는지)
  - 화면 전환: 연속 샘플 사이 화면 차이 급변 / 2D 골반 위치의 순간 점프
  - 줌: 화면 대비 몸 크기(2D 몸통+정강이 길이)가 주변(10초) 중앙값에서 20% 넘게 달라짐
    (머리~발 높이는 무릎을 굽히면 줄어 줌으로 오인됨 → 스쿼트 영상으로 확인하고 바꿈)
  - 손목 신호 (p1_2 펀치 검출과 같은 정의: |손목 − 가드 위치| / 어깨 폭). 단 강습 영상은 말하는 장면이
    섞여 영상 전체 중앙값이 가드 자세가 아닐 수 있어서, 가드 위치를 10초 이동 중앙값으로 잡는다.
제안 구간 조건 (모두 만족하는 연속 구간)
  - 검출 ≥ 90%, 발 보임, 전환·줌 없음, 펀치 피크 5개 이상, 5초 이상
  - 피크 사이가 6초 넘게 비면 (설명하는 시간) 구간을 나눈다
추가로 추정하는 것 (확인용, 그대로 믿지 않음)
  - 펀치 손 (왼손/오른손 비율), stance (골반 정렬 후 어느 발이 앞인지), view (골반선 각도)

출력
  results/screening/<cand>.png          시간축 그림 + 제안 구간
  results/screening/summary.csv          후보별 통과 여부, 제안 t_start·t_end
  results/screening/frames/<cand>_s<k>.jpg  제안 구간의 프레임 8장 (사람이 확인용. 저작권 때문에 git 에 올리지 않음)
  results/screening/cache/<cand>.npz     선별 키포인트 (기준을 바꿔 다시 분석할 때 MediaPipe 를 다시 안 돌림)

영상 파일: data/videos/candidates/<YouTube ID>.mp4
  YouTube 가 로그인(봇 확인)을 요구해 자동 다운로드가 막힐 수 있다. 그때는 직접 받아서 이 이름으로 넣는다.
  python tools/screen_candidates.py --list          # 어떤 파일이 있고 없는지, 넣어야 할 파일 이름

사용 예
  python tools/screen_candidates.py --priority 1 --limit 3     # 우선순위 1 후보 3개로 도구 확인
  python tools/screen_candidates.py                             # 파일이 있는 후보 전부
  python tools/screen_candidates.py --reanalyze                 # 캐시로 기준만 바꿔 다시 분석
  python tools/screen_candidates.py --video some.mp4 --name test  # 후보 목록에 없는 파일 하나
"""
import sys
import csv
import re
import warnings
import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

warnings.filterwarnings("ignore", message="All-NaN slice")
warnings.filterwarnings("ignore", message="Mean of empty slice")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from common import L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST, L_HIP, R_HIP, L_ANKLE, R_ANKLE  # noqa: E402

CAND_CSV = ROOT / "docs" / "youtube_candidates.csv"
CAND_DIR = ROOT / "data" / "videos" / "candidates"
OUT = ROOT / "results" / "screening"
FEET = [27, 28, 31, 32]           # 발목, 발끝
VIDEO_EXT = [".mp4", ".webm", ".mkv", ".mov"]


# ---------------------------------------------------------------------------
# 후보 목록
# ---------------------------------------------------------------------------
def yt_id(url):
    m = re.search(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})", url)
    return m.group(1) if m else re.sub(r"\W", "_", url)[-20:]


def load_candidates():
    with open(CAND_CSV, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["cand_id"] = yt_id(r["url"])
    return rows


def local_file(cid):
    for ext in VIDEO_EXT:
        p = CAND_DIR / f"{cid}{ext}"
        if p.exists():
            return p
    return None


def try_download(row):
    """p1 의 download_youtube 를 그대로 쓴다. 로그인 요구 등으로 실패하면 직접 받아 넣으라고 알려 준다."""
    from p1_create_raw_keypoints import download_youtube
    out = CAND_DIR / f"{row['cand_id']}.mp4"
    try:
        download_youtube(row["url"], out)
        return out
    except Exception as e:
        print(f"  !! 다운로드 실패 ({type(e).__name__}): 직접 받아서 {out} 로 넣을 것")
        return None


# ---------------------------------------------------------------------------
# 빠른 키포인트 추출
# ---------------------------------------------------------------------------
def extract_fast(path, sample_fps, complexity, max_width):
    import mediapipe as mp
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없음: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, int(round(fps / sample_fps)))
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=complexity,
                                  smooth_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    T, det, world, img, diff = [], [], [], [], []
    prev = None
    idx = -1
    while True:
        if not cap.grab():
            break
        idx += 1
        if idx % step:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        scale = min(1.0, max_width / W)
        if scale < 1.0:
            frame = cv2.resize(frame, (int(W * scale), int(H * scale)))
        g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36)).astype(np.float32) / 255
        diff.append(float(np.mean(np.abs(g - prev))) if prev is not None else 0.0)
        prev = g
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        w = np.full((33, 3), np.nan)
        im = np.full((33, 3), np.nan)
        if res.pose_world_landmarks:
            w[:] = [[lm.x, -lm.y, lm.z] for lm in res.pose_world_landmarks.landmark]
        if res.pose_landmarks:
            im[:] = [[lm.x, lm.y, lm.visibility] for lm in res.pose_landmarks.landmark]   # 정규화 좌표 (0~1)
        T.append(idx / fps)
        det.append(bool(res.pose_world_landmarks))
        world.append(w)
        img.append(im)
    cap.release()
    pose.close()
    return {"t": np.array(T), "det": np.array(det), "world": np.array(world), "img": np.array(img),
            "diff": np.array(diff), "fps": fps, "width": W, "height": H, "sample_fps": fps / step}


# ---------------------------------------------------------------------------
# 분석
# ---------------------------------------------------------------------------
def _rolling_median(x, n):
    """NaN 을 앞뒤 값으로 채운 뒤 이동 중앙값."""
    x = np.asarray(x, float).copy()
    ok = np.isfinite(x)
    if not ok.any():
        return x
    idx = np.arange(len(x))
    x[~ok] = np.interp(idx[~ok], idx[ok], x[ok])
    return median_filter(x, size=max(1, n), mode="nearest")


def find_runs(mask):
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def analyze(s, a):
    t, det, world, img = s["t"], s["det"], s["world"], s["img"]
    sf = s["sample_fps"]
    n = len(t)
    win = int(round(10 * sf))                # 10초

    # 전신: 발목·발끝 visibility, 머리부터 발까지 화면 안
    feet_vis = np.nanmin(img[:, FEET, 2], axis=1) if n else np.zeros(0)
    feet_y = np.nanmax(img[:, FEET, 1], axis=1) if n else np.zeros(0)
    head_y = np.nanmin(img[:, 0:11, 1], axis=1) if n else np.zeros(0)
    feet_ok = det & (np.nan_to_num(feet_vis) >= a.feet_vis) & (np.nan_to_num(feet_y, nan=9) <= 1.0) \
        & (np.nan_to_num(head_y, nan=-9) >= 0.0)

    # 화면 전환: 화면 차이 급변 + 골반 2D 순간 점프
    diff = s["diff"]
    cut_thr = max(a.cut_min, float(np.median(diff)) * a.cut_ratio) if n else 1.0
    hip2d = 0.5 * (img[:, L_HIP, :2] + img[:, R_HIP, :2])
    jump = np.zeros(n, bool)
    if n > 1:
        d = np.linalg.norm(np.diff(hip2d, axis=0), axis=1)
        jump[1:] = np.nan_to_num(d) > a.jump
    cut = (diff > cut_thr) | jump

    # 줌: 화면 대비 몸 크기. 머리~발 높이는 무릎을 굽히면(어퍼컷, 스쿼트) 줄어 줌으로 오인되므로
    #     자세에 덜 민감한 2D 몸통 길이(어깨 중심~골반 중심) + 정강이 길이(무릎~발목) 평균을 쓴다.
    def seg2d(a_, b_):
        return np.linalg.norm(img[:, a_, :2] - img[:, b_, :2], axis=1)
    torso2d = np.linalg.norm(0.5 * (img[:, L_SHOULDER, :2] + img[:, R_SHOULDER, :2])
                             - 0.5 * (img[:, L_HIP, :2] + img[:, R_HIP, :2]), axis=1)
    body_h = torso2d + 0.5 * (seg2d(25, 27) + seg2d(26, 28))
    body_med = _rolling_median(body_h, win)
    zoom = np.abs(body_h / np.maximum(body_med, 1e-3) - 1) > a.zoom
    zoom &= det

    # 손목 신호 (p1_2 와 같은 정의, 가드 위치만 10초 이동 중앙값)
    mid_sh = 0.5 * (world[:, L_SHOULDER] + world[:, R_SHOULDER])
    sw = np.nanmedian(np.linalg.norm(world[:, L_SHOULDER] - world[:, R_SHOULDER], axis=1)) if det.any() else 1.0
    dsig = []
    for wi in (L_WRIST, R_WRIST):
        rel = world[:, wi] - mid_sh
        guard = np.stack([_rolling_median(rel[:, k], win) for k in range(3)], axis=1)
        dsig.append(np.linalg.norm(rel - guard, axis=1) / max(sw, 1e-6))
    dL, dR = dsig
    sig = np.nan_to_num(np.fmax(dL, dR))
    peaks, _ = find_peaks(sig, height=a.peak_height, prominence=a.peak_prominence,
                          distance=max(1, int(round(0.3 * sf))))

    # 골반 정렬 후 발 앞뒤 (stance), 골반선 각도 (view)
    hip = world[:, L_HIP] - world[:, R_HIP]
    hip_ang = np.degrees(np.arctan2(hip[:, 2], hip[:, 0]))

    good = feet_ok & ~zoom
    # 한 샘플짜리 구멍은 메운다 (5fps 에서 0.2초)
    for a0, b0 in find_runs(~good):
        if b0 - a0 <= 1 and a0 > 0 and b0 < n:
            good[a0:b0] = True
    good &= ~cut

    segments = []
    for r0, r1 in find_runs(good):
        pk = peaks[(peaks >= r0) & (peaks < r1)]
        if len(pk) == 0:
            continue
        # 피크 사이가 max_idle 초 넘게 비면 나눔 (설명·휴식 구간)
        groups, cur = [], [pk[0]]
        for p in pk[1:]:
            if t[p] - t[cur[-1]] > a.max_idle:
                groups.append(cur)
                cur = [p]
            else:
                cur.append(p)
        groups.append(cur)
        for g in groups:
            t0 = max(t[r0], t[g[0]] - 1.0)
            t1 = min(t[r1 - 1], t[g[-1]] + 1.0)
            m = (t >= t0) & (t <= t1)
            det_rate = float(det[m].mean())
            if len(g) < a.min_peaks or t1 - t0 < a.min_dur or det_rate < 0.9:
                continue
            g = np.array(g)
            handL = float(np.mean(dL[g] >= dR[g]))
            ang = np.nanmedian(np.abs(hip_ang[m]))
            ang = min(ang, 180 - ang)                       # 0 = 정면, 90 = 측면
            view = "front" if ang < 22.5 else ("45" if ang < 67.5 else "side")
            # stance: 골반선을 x 축으로 돌린 뒤 왼발이 앞(-z)이면 orthodox
            ws = world[m]
            hv = ws[:, L_HIP] - ws[:, R_HIP]
            a_ = np.arctan2(hv[:, 2], hv[:, 0])
            c, s_ = np.cos(a_), np.sin(a_)
            zl = -s_ * ws[:, L_ANKLE, 0] + c * ws[:, L_ANKLE, 2]
            zr = -s_ * ws[:, R_ANKLE, 0] + c * ws[:, R_ANKLE, 2]
            lead_left = float(np.nanmean(zl < zr))
            segments.append({"t_start": round(float(t0), 1), "t_end": round(float(t1), 1),
                             "n_peaks": int(len(g)), "punch_hand_L": round(handL, 2),
                             "det_rate": round(det_rate, 3), "hip_angle": round(float(ang), 1),
                             "view_guess": view, "lead_left_frac": round(lead_left, 2),
                             "stance_guess": "orthodox" if lead_left >= 0.5 else "southpaw",
                             "peaks_t": [round(float(t[p]), 2) for p in g]})
    stats = {"duration_s": round(float(t[-1]) if n else 0.0, 1), "det_rate": round(float(det.mean()) if n else 0, 3),
             "feet_rate": round(float(feet_ok.mean()) if n else 0, 3), "n_cuts": int(cut.sum()),
             "zoom_rate": round(float(zoom.mean()) if n else 0, 3), "n_peaks": int(len(peaks))}
    series = {"feet_ok": feet_ok, "cut": cut, "zoom": zoom, "body_h": body_h, "body_med": body_med,
              "diff": diff, "cut_thr": cut_thr, "dL": dL, "dR": dR, "sig": sig, "peaks": peaks, "good": good}
    return stats, segments, series


# ---------------------------------------------------------------------------
# 그림
# ---------------------------------------------------------------------------
def plot_screening(path, name, title, s, stats, segments, ser, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = s["t"]
    fig, ax = plt.subplots(4, 1, figsize=(14, 7.5), sharex=True,
                           gridspec_kw={"height_ratios": [0.8, 1, 1, 2]})
    ax[0].fill_between(t, 0, s["det"].astype(float), step="mid", color="tab:blue", alpha=0.4, label="detected")
    ax[0].fill_between(t, 0, ser["feet_ok"].astype(float) * 0.6, step="mid", color="tab:green", alpha=0.6,
                       label="full body (feet visible)")
    ax[0].set_yticks([])
    ax[0].legend(loc="upper right", fontsize=7, ncol=2)
    ax[1].plot(t, ser["diff"], lw=0.7, color="gray", label="frame diff")
    ax[1].axhline(ser["cut_thr"], color="r", ls="--", lw=0.7)
    ax[1].plot(t[ser["cut"]], ser["diff"][ser["cut"]], "rx", ms=5, label="cut / jump")
    ax[1].legend(loc="upper right", fontsize=7)
    ax[2].plot(t, ser["body_h"], lw=0.8, color="tab:purple", label="body scale (torso+shin, 2D)")
    ax[2].plot(t, ser["body_med"], lw=0.8, color="k", ls=":")
    ax[2].fill_between(t, 0, ser["zoom"].astype(float) * np.nanmax(np.r_[ser["body_h"], 1]), step="mid",
                       color="orange", alpha=0.3, label="zoom")
    ax[2].legend(loc="upper right", fontsize=7)
    ax[3].plot(t, ser["dL"], lw=0.6, color="tab:red", alpha=0.6, label="left wrist")
    ax[3].plot(t, ser["dR"], lw=0.6, color="tab:blue", alpha=0.6, label="right wrist")
    ax[3].plot(t[ser["peaks"]], ser["sig"][ser["peaks"]], "kv", ms=4, label="punch peak")
    ax[3].axhline(a.peak_height, color="gray", ls="--", lw=0.7)
    for k, sg in enumerate(segments):
        for x in ax:
            x.axvspan(sg["t_start"], sg["t_end"], color="gold", alpha=0.25)
        ax[3].text(sg["t_start"], ax[3].get_ylim()[1] * 0.9 if k == 0 else np.nanmax(ser["sig"]) * 0.95,
                   f"s{k} n={sg['n_peaks']} L={sg['punch_hand_L']:.0%}", fontsize=7)
    ax[3].set_ylabel("|wrist-guard|/sh.w")
    ax[3].set_xlabel("video time (s)")
    ax[3].legend(loc="upper right", fontsize=7, ncol=3)
    ax[0].set_title(f"{name}  {title[:70]}\n det {stats['det_rate']:.0%}  full body {stats['feet_rate']:.0%}  "
                    f"cuts {stats['n_cuts']}  peaks {stats['n_peaks']}  → proposed segments {len(segments)} (yellow)",
                    fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def contact_sheet(video, seg, out_path, s_cache, n=8, width=320):
    """제안 구간에서 프레임 8장 (펀치 피크 4장 + 고르게 4장)을 한 장으로. 펀치 종류·stance·각도를 눈으로 확인하는 용도."""
    peaks = seg["peaks_t"]
    pk = [peaks[i] for i in np.linspace(0, len(peaks) - 1, min(4, len(peaks))).astype(int)]
    ev = list(np.linspace(seg["t_start"], seg["t_end"], n - len(pk)))
    times = sorted(pk + ev)
    cap = cv2.VideoCapture(str(video))
    tiles = []
    for tt in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, tt * 1000)
        ok, fr = cap.read()
        if not ok:
            continue
        h, w = fr.shape[:2]
        fr = cv2.resize(fr, (width, int(h * width / w)))
        # 뼈대는 그리지 않는다: 영상 탐색(seek) 시각과 선별 샘플 시각이 어긋나 뼈대가 사람과 엇나가 보였음 (스쿼트 영상으로 확인)
        lab = f"{tt:.1f}s" + (" peak" if tt in pk else "")
        cv2.putText(fr, lab, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        tiles.append(fr)
    cap.release()
    if not tiles:
        return
    hh = max(t_.shape[0] for t_ in tiles)
    tiles = [cv2.copyMakeBorder(t_, 0, hh - t_.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t_ in tiles]
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
    buf.tofile(str(out_path))           # cv2.imwrite 는 한글 경로에 저장하지 못함


# ---------------------------------------------------------------------------
SUMMARY_COLS = ["cand_id", "class", "우선순위", "검색 제목", "url", "file", "duration_s", "det_rate", "feet_rate",
                "n_cuts", "zoom_rate", "n_peaks", "n_segments", "pass", "t_start", "t_end", "seg_n_peaks",
                "punch_hand_L", "view_guess", "stance_guess", "segments"]


def write_summary(rows):
    path = OUT / "summary.csv"
    old = {}
    if path.exists():
        with open(path, encoding="utf-8-sig", newline="") as f:
            old = {r["cand_id"]: r for r in csv.DictReader(f)}
    for r in rows:
        old[r["cand_id"]] = r
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_COLS, extrasaction="ignore")
        w.writeheader()
        for k in sorted(old, key=lambda k: (old[k].get("class", ""), old[k].get("우선순위", ""), k)):
            w.writerow(old[k])
    return path


def screen_one(name, video, meta, a):
    cache = OUT / "cache" / f"{name}.npz"
    if a.reanalyze and cache.exists():
        z = np.load(cache)
        s = {k: z[k] for k in z.files}
        s["sample_fps"] = float(s["sample_fps"])
    else:
        s = extract_fast(video, a.sample_fps, a.complexity, a.max_width)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **s)
    stats, segs, ser = analyze(s, a)
    plot_screening(OUT / f"{name}.png", name, meta.get("검색 제목", ""), s, stats, segs, ser, a)
    if not a.no_frames and video is not None:
        for k, sg in enumerate(segs):
            contact_sheet(video, sg, OUT / "frames" / f"{name}_s{k}.jpg", s)
    best = max(segs, key=lambda g: (g["n_peaks"], g["t_end"] - g["t_start"])) if segs else None
    row = {"cand_id": name, "class": meta.get("class", ""), "우선순위": meta.get("우선순위", ""),
           "검색 제목": meta.get("검색 제목", ""), "url": meta.get("url", ""),
           "file": str(video.relative_to(ROOT)) if video and video.is_relative_to(ROOT) else str(video),
           **stats, "n_segments": len(segs), "pass": int(bool(segs)),
           "segments": "; ".join(f"s{k} {g['t_start']}-{g['t_end']} n={g['n_peaks']} L={g['punch_hand_L']} "
                                 f"{g['view_guess']} {g['stance_guess']}" for k, g in enumerate(segs))}
    if best:
        row.update({"t_start": best["t_start"], "t_end": best["t_end"], "seg_n_peaks": best["n_peaks"],
                    "punch_hand_L": best["punch_hand_L"], "view_guess": best["view_guess"],
                    "stance_guess": best["stance_guess"]})
    print(f"  {name:<14} {meta.get('class', ''):<18} {stats['duration_s']:>6.0f}s det {stats['det_rate']:.0%} "
          f"전신 {stats['feet_rate']:.0%} 전환 {stats['n_cuts']:>3} 피크 {stats['n_peaks']:>3} → 제안 구간 {len(segs)}"
          + (f"  (최고: {best['t_start']}~{best['t_end']}s, {best['n_peaks']}번)" if best else ""))
    return row


def main():
    ap = argparse.ArgumentParser(description="YouTube 후보 자동 선별")
    ap.add_argument("--priority", nargs="+", help="우선순위 (예: 1 2)")
    ap.add_argument("--class", dest="cls", nargs="+", help="클래스 (jab cross hook uppercut all)")
    ap.add_argument("--ids", nargs="+", help="후보 ID (YouTube ID)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--list", action="store_true", help="파일 있는지/없는지와 넣어야 할 파일 이름만 출력")
    ap.add_argument("--download", action="store_true", help="파일이 없으면 p1 의 download_youtube 로 받아 봄")
    ap.add_argument("--video", help="후보 목록에 없는 영상 파일 하나를 선별 (도구 확인용)")
    ap.add_argument("--name", default="custom", help="--video 의 이름")
    ap.add_argument("--reanalyze", action="store_true", help="cache 의 키포인트로 기준만 바꿔 다시 분석")
    ap.add_argument("--no-frames", action="store_true", help="확인용 프레임 이미지 생략")
    ap.add_argument("--sample-fps", type=float, default=5.0)
    ap.add_argument("--complexity", type=int, default=1)
    ap.add_argument("--max-width", type=int, default=640)
    ap.add_argument("--feet-vis", type=float, default=0.5, help="발목·발끝 visibility 최소")
    ap.add_argument("--cut-min", type=float, default=0.08, help="화면 전환으로 볼 화면 차이 최소값")
    ap.add_argument("--cut-ratio", type=float, default=6.0, help="화면 차이가 중앙값의 몇 배면 전환")
    ap.add_argument("--jump", type=float, default=0.15, help="샘플 사이 골반 2D 이동(화면 비율)이 이보다 크면 전환")
    ap.add_argument("--zoom", type=float, default=0.20, help="몸 크기가 10초 중앙값에서 이 비율 넘게 변하면 줌 (스쿼트 깊이 앉기 ≈ 18%% 라 0.2)")
    ap.add_argument("--peak-height", type=float, default=0.45)
    ap.add_argument("--peak-prominence", type=float, default=0.3)
    ap.add_argument("--max-idle", type=float, default=6.0, help="피크 사이가 이보다 길면 구간을 나눔(초)")
    ap.add_argument("--min-peaks", type=int, default=5)
    ap.add_argument("--min-dur", type=float, default=5.0)
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    if a.video:
        row = screen_one(a.name, Path(a.video).resolve(), {"검색 제목": Path(a.video).name}, a)
        print(f"요약 → {write_summary([row])}")
        return

    cands = load_candidates()
    if a.priority:
        cands = [c for c in cands if c["우선순위"] in a.priority]
    if a.cls:
        cands = [c for c in cands if any(x in c["class"].split(";") for x in a.cls)]
    if a.ids:
        cands = [c for c in cands if c["cand_id"] in a.ids]

    if a.list:
        have = [c for c in cands if local_file(c["cand_id"])]
        print(f"후보 {len(cands)}개 중 파일 있음 {len(have)}개.  넣을 폴더: {CAND_DIR}")
        for c in cands:
            f = local_file(c["cand_id"])
            print(f"  {'O' if f else '-'} {c['cand_id']}.mp4  [{c['class']}, 우선{c['우선순위']}] {c['url']}  {c['검색 제목'][:50]}")
        return

    todo = []
    for c in cands:
        f = local_file(c["cand_id"])
        if f is None and a.download:
            f = try_download(c)
        if f is None and not (a.reanalyze and (OUT / "cache" / f"{c['cand_id']}.npz").exists()):
            continue
        todo.append((c, f))
    if a.limit:
        todo = todo[:a.limit]
    print(f"선별할 후보: {len(todo)}개 (파일 없는 후보는 건너뜀 → --list 로 확인)")
    rows = []
    for c, f in todo:
        try:
            rows.append(screen_one(c["cand_id"], f, c, a))
        except Exception as e:
            print(f"  !! {c['cand_id']}: {type(e).__name__}: {e}")
        write_summary(rows)
    if rows:
        print(f"\n요약 → {OUT / 'summary.csv'}  (통과 {sum(r['pass'] for r in rows)}/{len(rows)})")
        print(f"그림 → {OUT}/<후보>.png, 확인용 프레임 → {OUT / 'frames'}")


if __name__ == "__main__":
    main()
