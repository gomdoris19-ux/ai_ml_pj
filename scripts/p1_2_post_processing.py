"""p1_2: 권투용 후처리 (원본의 점프·바닥 보정 대신 새로 작성).

입력: data/raw_keypoints/<video_id>.npz (p1 결과), data/sources.csv
출력: data/processed/<이름>/<video_id>.npz   pose (T,33,3), image (T,33,3), time_s (T,), segment (T,), fps
      data/processed/<이름>/summary.csv        영상별 처리 요약 (검출률, 보간·잘라 낸 프레임, yaw 각, 펀치 수)
      data/annotations/<video_id>_auto.csv     자동 검출한 펀치 구간 (start,end,peak,label,hand,score — 초 단위)
      data/annotations/plots/<video_id>.png    펀치 검출 신호 그림 (사람이 확인·수정할 때 봄)
<이름>은 켠 단계로 자동으로 정해진다 (예: interp_resample_scale_mirror_yaw). 실험마다 다른 폴더에 저장해 서로 덮어쓰지 않는다.

단계와 각 단계가 해결하는 문제 (모두 플래그로 끌 수 있다 — 실험에서 한 가지씩 바꾸기 위해)
  1. 보간·자르기   (--no-interp)
     문제: 팔이 빠르게 움직이거나 몸에 가려지면 MediaPipe 가 몇 프레임씩 놓친다. 원본은 미검출 프레임을
           그냥 빼고 앞뒤를 이어 붙여서, 창 안에서 시간이 튄다.
     해결: max_gap(0.3초, 펀치 한 번 길이) 이하로 짧게 빠진 구간은 앞뒤 검출 프레임 사이를 선형 보간한다.
           그보다 길면 움직임을 지어내게 되므로 보간하지 않고 잘라 내어 구간(segment)을 나눈다.
           p2 는 창을 segment 안에서만 만든다. min_seg(1초)보다 짧은 조각은 창 하나도 못 만들므로 버린다.
  2. 30fps 리샘플   (--no-resample)
     문제: YouTube·휴대폰 영상은 30fps 와 60fps 가 섞여 있다. 같은 30프레임 창이 60fps 에서는 0.5초라서
           같은 펀치가 영상마다 다른 길이로 보인다.
     해결: 프레임별 타임스탬프로 1/30초 간격 시각을 만들고 선형 보간해 모든 영상을 30fps 로 맞춘다.
  3. 크기 정규화   (--no-scale)
     문제: 사람 키·카메라 거리에 따라 좌표 크기가 다르다.
     해결: 골반 중심을 원점으로 옮기고 몸통 길이(어깨 중심~골반 중심, 영상별 중앙값)로 나눈다.
           어깨 폭이 아니라 몸통 길이를 쓰는 이유: 스트레이트·훅에서 어깨가 앞으로 나오면 어깨 폭 자체가 변한다.
  4. southpaw 좌우 반전   (--no-mirror)
     문제: 왼손잡이(southpaw)는 앞손·뒷손이 거울처럼 바뀌어, 같은 잽이 다른 손 움직임으로 보인다.
     해결: sources.csv 에서 stance=southpaw 인 영상은 x 를 뒤집고 좌우 랜드마크를 서로 바꿔 orthodox 처럼 만든다.
  5. 영상별 yaw 정렬   (--no-yaw)
     문제: 카메라 각도(정면·45°·측면)에 따라 같은 동작의 좌표가 돌아가 보인다.
     해결: 영상 전체에서 골반선(오른쪽→왼쪽 골반) 방향의 중앙값을 구해 x 축에 오도록 영상마다 **한 번만** 돌린다.
           프레임마다 돌리면 스트레이트에서 허리·어깨가 도는 단서까지 지워지므로 그렇게 하지 않는다.
  6. 펀치 구간 자동 검출   (--no-annotate 로 끔)
     신호: 손목이 가드 위치(영상별 중앙값, 어깨 중심 기준)에서 벗어난 거리 / 어깨 폭. 양손 중 큰 값.
           거리의 비율이라 크기·회전·좌우 반전에 영향을 받지 않는다. 그래도 실험 간에 라벨이 바뀌지 않도록
           검출은 항상 '보간+30fps' 만 한 시퀀스에서 한다 (위 플래그와 무관).
     검출: scipy.signal.find_peaks 로 피크를 찾고, 피크 높이의 일정 비율까지 내려가는 지점을 시작·끝으로 둔다.
     사람이 고친 annotations/<id>.csv 가 있으면 p2·p4 는 그것을 우선 쓴다 (자동 결과는 _auto.csv 에만 쓴다).

사용 예
  python scripts/p1_2_post_processing.py                          # 모든 단계 켬
  python scripts/p1_2_post_processing.py --no-scale --no-yaw --no-mirror   # 보간+리샘플만
  python scripts/p1_2_post_processing.py --viz jab_me01           # 처리 결과를 viser 로 재생 (원본 기능)
"""
import sys
import csv
import json
import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from common import (get_paths, add_data_arg, load_sources, load_raw_npz, load_annotations,  # noqa: E402
                    MIRROR_PERM, L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST, L_HIP, R_HIP,
                    CLASS_COLORS, PUNCH_CLASSES)

STEPS = ["interp", "resample", "scale", "mirror", "yaw"]


# ---------------------------------------------------------------------------
# 1. 보간·자르기
# ---------------------------------------------------------------------------
def find_runs(mask):
    """True 가 이어지는 구간 [(start, end), ...] (end 는 포함 안 함)."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def fill_short_gaps(xyz, uv, detected, times, max_gap_s):
    """max_gap_s 이하로 빠진 구간을 시간 기준 선형 보간한다. 영상 앞뒤 끝의 미검출은 보간하지 않는다."""
    xyz, uv, valid = xyz.copy(), uv.copy(), detected.copy()
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 1 / 30
    n_filled = 0
    for a, b in find_runs(~detected):
        if a == 0 or b == len(detected):
            continue
        if (b - a) * dt > max_gap_s + 1e-6:
            continue
        w = ((times[a:b] - times[a - 1]) / (times[b] - times[a - 1]))[:, None, None]
        xyz[a:b] = xyz[a - 1] + w * (xyz[b] - xyz[a - 1])
        uv[a:b] = uv[a - 1] + w * (uv[b] - uv[a - 1])
        valid[a:b] = True
        n_filled += b - a
    return xyz, uv, valid, n_filled


def make_segments(valid, times, min_seg_s):
    """검출(또는 보간)된 프레임이 이어지는 구간마다 번호를 붙인다. 짧은 조각은 -1 (버림)."""
    seg = np.full(len(valid), -1, dtype=int)
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 1 / 30
    k = 0
    for a, b in find_runs(valid):
        if times[b - 1] - times[a] + dt >= min_seg_s - 1e-6:
            seg[a:b] = k
            k += 1
    return seg


# ---------------------------------------------------------------------------
# 2. 30fps 리샘플
# ---------------------------------------------------------------------------
def resample_segments(xyz, uv, times, seg, fps_out):
    out_xyz, out_uv, out_t, out_seg = [], [], [], []
    for k in np.unique(seg[seg >= 0]):
        idx = np.flatnonzero(seg == k)
        t = times[idx]
        if len(idx) == 1:
            continue
        new_t = t[0] + np.arange(int(np.floor((t[-1] - t[0]) * fps_out + 1e-6)) + 1) / fps_out
        new_t = np.clip(new_t, t[0], t[-1])        # 부동소수점 오차로 끝을 넘지 않게
        f_xyz = interp1d(t, xyz[idx], axis=0)
        f_uv = interp1d(t, uv[idx], axis=0)
        out_xyz.append(f_xyz(new_t))
        out_uv.append(f_uv(new_t))
        out_t.append(new_t)
        out_seg.append(np.full(len(new_t), k))
    if not out_t:
        return (np.empty((0,) + xyz.shape[1:]), np.empty((0,) + uv.shape[1:]),
                np.empty(0), np.empty(0, dtype=int))
    return (np.concatenate(out_xyz), np.concatenate(out_uv),
            np.concatenate(out_t), np.concatenate(out_seg))


# ---------------------------------------------------------------------------
# 3~5. 좌표 정규화
# ---------------------------------------------------------------------------
def normalize_scale(xyz):
    mid_hip = 0.5 * (xyz[:, L_HIP] + xyz[:, R_HIP])
    xyz = xyz - mid_hip[:, None]
    mid_sh = 0.5 * (xyz[:, L_SHOULDER] + xyz[:, R_SHOULDER])
    torso = float(np.median(np.linalg.norm(mid_sh, axis=1)))
    return xyz / max(torso, 1e-6), torso


def mirror_lr(xyz):
    out = xyz[:, MIRROR_PERM].copy()
    out[..., 0] *= -1
    return out


def align_yaw(xyz):
    """골반선(R_HIP→L_HIP) 방향 중앙값이 +x 축이 되도록 y 축 둘레로 한 번 돌린다. 돌린 각(도)을 돌려준다."""
    v = xyz[:, L_HIP] - xyz[:, R_HIP]
    u = v[:, [0, 2]] / (np.linalg.norm(v[:, [0, 2]], axis=1, keepdims=True) + 1e-9)
    med = np.median(u, axis=0)
    a = float(np.arctan2(med[1], med[0]))
    c, s = np.cos(a), np.sin(a)
    out = xyz.copy()
    out[..., 0] = c * xyz[..., 0] + s * xyz[..., 2]
    out[..., 2] = -s * xyz[..., 0] + c * xyz[..., 2]
    return out, np.degrees(a)


# ---------------------------------------------------------------------------
# 6. 펀치 구간 자동 검출
# ---------------------------------------------------------------------------
def punch_signal(xyz):
    mid_sh = 0.5 * (xyz[:, L_SHOULDER] + xyz[:, R_SHOULDER])
    sw = float(np.median(np.linalg.norm(xyz[:, L_SHOULDER] - xyz[:, R_SHOULDER], axis=1)))
    d = []
    for w in (L_WRIST, R_WRIST):
        rel = xyz[:, w] - mid_sh
        guard = np.median(rel, axis=0)          # 영상 대부분이 가드 자세라는 가정
        d.append(np.linalg.norm(rel - guard, axis=1) / max(sw, 1e-6))
    return d[0], d[1]


def detect_punches(xyz, times, seg, fps, label, height, prominence, distance_s, edge_rel, max_punch_s):
    dL, dR = punch_signal(xyz)
    sig = np.maximum(dL, dR)
    events = []
    smooth = np.zeros_like(sig)
    for k in np.unique(seg):
        idx = np.flatnonzero(seg == k)
        s = uniform_filter1d(sig[idx], size=3, mode="nearest")
        smooth[idx] = s
        base = float(np.median(s))
        peaks, _ = find_peaks(s, height=height, prominence=prominence,
                              distance=max(1, int(round(distance_s * fps))))
        half = int(round(max_punch_s * fps / 2))
        for p in peaks:
            thr = base + edge_rel * (s[p] - base)
            a = p
            while a > 0 and s[a - 1] > thr and p - a < half:
                a -= 1
            b = p
            while b < len(s) - 1 and s[b + 1] > thr and b - p < half:
                b += 1
            gi = idx[p]
            events.append({"start": times[idx[a]], "end": times[idx[b]], "peak": times[gi],
                           "label": label, "hand": "L" if dL[gi] >= dR[gi] else "R",
                           "score": float(s[p])})
    return events, smooth, dL, dR


def write_events(path, events):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start", "end", "peak", "label", "hand", "score"])
        for e in events:
            w.writerow([f"{e['start']:.3f}", f"{e['end']:.3f}", f"{e['peak']:.3f}", e["label"],
                        e.get("hand", ""), f"{e.get('score', 0):.2f}"])


def plot_detection(path, vid, cls, times, sig, dL, dR, events, manual, height):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(times, dL, lw=0.6, color="tab:red", alpha=0.5, label="left wrist (lead*)")
    ax.plot(times, dR, lw=0.6, color="tab:blue", alpha=0.5, label="right wrist (rear*)")
    ax.plot(times, sig, lw=1.0, color="k", label="signal (max, smoothed)")
    ax.axhline(height, color="gray", ls="--", lw=0.8)
    col = CLASS_COLORS.get(cls, (0.5, 0.5, 0.5))
    for e in events:
        ax.axvspan(e["start"], e["end"], color=col, alpha=0.25)
        ax.plot(e["peak"], e["score"], "v", color=col)
    for e in manual or []:
        ax.axvspan(e["start"], e["end"], ymin=0.92, ymax=1.0, color="purple", alpha=0.6)
    ax.set_xlabel("video time (s)")
    ax.set_ylabel("|wrist - guard| / shoulder width")
    ax.set_title(f"{vid} ({cls}) auto punches: {len(events)}"
                 + (f" | manual: {len(manual)}" if manual else "") + "   (* after southpaw mirroring)")
    ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 영상 한 개 처리
# ---------------------------------------------------------------------------
def clean_sequence(raw, interp, resample, max_gap, min_seg, fps_out):
    xyz = raw["world"][..., :3]
    uv = raw["image"]
    det, times = raw["detected"], raw["times"]
    if interp:
        xyz, uv, valid, n_filled = fill_short_gaps(xyz, uv, det, times, max_gap)
    else:
        valid, n_filled = det.copy(), 0      # 보간을 끄면 미검출 프레임마다 구간이 끊긴다
    seg = make_segments(valid, times, min_seg)
    n_dropped = int(len(seg) - (seg >= 0).sum())
    if resample:
        xyz, uv, times, seg = resample_segments(xyz, uv, times, seg, fps_out)
        fps = fps_out
    else:
        keep = seg >= 0
        xyz, uv, times, seg = xyz[keep], uv[keep], times[keep], seg[keep]
        fps = raw["fps"]
    return xyz, uv, times, seg, fps, n_filled, n_dropped


def process_video(row, paths, out_dir, args):
    vid = row["video_id"]
    raw = load_raw_npz(paths["raw"] / f"{vid}.npz")
    T = len(raw["detected"])
    info = {"video_id": vid, "class": row["class"], "stance": row["stance"], "view": row["view"],
            "split": row["split"], "fps_raw": round(raw["fps"], 3), "n_frames_raw": T,
            "detection_rate": round(float(raw["detected"].mean()) if T else 0.0, 3)}

    xyz, uv, times, seg, fps, n_filled, n_dropped = clean_sequence(
        raw, args.interp, args.resample, args.max_gap, args.min_seg, args.fps)
    info.update({"n_interp_frames": n_filled, "n_dropped_frames": n_dropped,
                 "n_segments": int(len(np.unique(seg))), "n_frames_out": int(len(times))})
    if len(times) == 0:
        print(f"  !! {vid}: 남은 프레임 없음 (검출률 {info['detection_rate']:.0%}) → 건너뜀")
        return info

    base_xyz = xyz          # 펀치 검출용: 크기·반전·yaw 를 적용하기 전 (실험 변형과 무관하게 라벨을 고정)
    torso, yaw, mirrored = None, None, False
    if args.scale:
        xyz, torso = normalize_scale(xyz)
    if args.mirror and row["stance"] == "southpaw":
        xyz = mirror_lr(xyz)
        mirrored = True
    if args.yaw:
        xyz, yaw = align_yaw(xyz)
    info.update({"torso_len": None if torso is None else round(torso, 4),
                 "yaw_deg": None if yaw is None else round(yaw, 1), "mirrored": int(mirrored)})

    np.savez(out_dir / f"{vid}.npz", pose=xyz.astype(np.float32), image=uv.astype(np.float32),
             time_s=times, segment=seg, fps=fps,
             steps=json.dumps({s: bool(getattr(args, s)) for s in STEPS}))

    # --- 펀치 구간 자동 검출: 항상 보간+30fps 시퀀스에서 (실험 플래그와 무관하게 라벨을 고정)
    if args.annotate:
        if args.interp and args.resample:
            dxyz, dt_, dseg = base_xyz, times, seg
        else:
            dxyz, _, dt_, dseg, _, _, _ = clean_sequence(raw, True, True, args.max_gap, args.min_seg, args.fps)
        if row["stance"] == "southpaw":
            dxyz = mirror_lr(dxyz)          # 그림에서 L=앞손, R=뒷손으로 읽히게 (거리 신호 자체는 영향 없음)
        label = row["class"] if row["class"] in PUNCH_CLASSES else "punch"
        events, sig, dL, dR = detect_punches(dxyz, dt_, dseg, args.fps, label, args.peak_height,
                                             args.peak_prominence, args.peak_distance, args.edge_rel,
                                             args.max_punch)
        # 손 규칙: 잽 = 앞손, 크로스 = 뒷손 (클래스 정의). 잽 영상의 뒷손 펀치·크로스 영상의 앞손 펀치는
        # 그 클래스가 아니므로 라벨을 other 로 둔다 → p2 에서 그 펀치가 걸친 창은 버려진다 (guard 로 잘못 들어가지도 않음).
        # YouTube 강습 구간은 잽 사이에 원투가 끼는 경우가 있어서 넣었다. hand 는 southpaw 반전 뒤라 L = 앞손.
        wrong = {"jab": "R", "cross": "L"}.get(label)
        n_other = 0
        for e in events:
            if wrong and e["hand"] == wrong:
                e["label"] = "other"
                n_other += 1
        write_events(paths["annotations"] / f"{vid}_auto.csv", events)
        manual, src = load_annotations(paths["annotations"], vid)
        info.update({"n_punches_auto": len(events), "n_other_hand": n_other,
                     "n_punches_manual": len(manual) if src == "manual" else "",
                     "annotation_used": "manual" if src == "manual" else "auto"})
        if args.plot:
            plot_detection(paths["annotations"] / "plots" / f"{vid}.png", vid, row["class"], dt_, sig, dL, dR,
                           events, manual if src == "manual" else None, args.peak_height)
    return info


def out_name(args):
    on = [s for s in STEPS if getattr(args, s)]
    return "_".join(on) if on else "none"


def main():
    ap = argparse.ArgumentParser(description="권투 펀치용 키포인트 후처리")
    add_data_arg(ap)
    ap.add_argument("--ids", nargs="+", help="처리할 video_id (생략하면 전부)")
    for s, desc in [("interp", "짧은 미검출 보간 + 긴 구간 자르기"), ("resample", "30fps 리샘플"),
                    ("scale", "크기 정규화"), ("mirror", "southpaw 좌우 반전"), ("yaw", "영상별 yaw 정렬")]:
        ap.add_argument(f"--no-{s}", dest=s, action="store_false", help=f"{desc} 끄기")
    ap.add_argument("--no-annotate", dest="annotate", action="store_false", help="펀치 자동 검출 끄기")
    ap.add_argument("--no-plot", dest="plot", action="store_false", help="검출 그림 저장 안 함")
    ap.add_argument("--out", help="출력 폴더 이름 (생략하면 켠 단계 이름으로)")
    ap.add_argument("--max-gap", type=float, default=0.3, help="보간할 최대 미검출 길이(초). 펀치 한 번 ≈ 0.3초")
    ap.add_argument("--min-seg", type=float, default=1.0, help="남길 최소 구간 길이(초). 창 길이(30프레임=1초)")
    ap.add_argument("--fps", type=float, default=30.0, help="리샘플 목표 fps")
    # 0.45 는 가짜 데이터에서 정한 임시값. 실제 YouTube 영상에서 0.47~0.51 피크는 스텝(STL/STR)이었고
    # (uppercut_yt01 5개), 카메라 쪽으로 뻗은 정면 스트레이트는 0.55~0.64 (cross_yt01, mixed_yt21) → 0.55
    ap.add_argument("--peak-height", type=float, default=0.55, help="피크 최소 높이 (어깨 폭 배수)")
    ap.add_argument("--peak-prominence", type=float, default=0.3, help="피크 최소 돌출도")
    ap.add_argument("--peak-distance", type=float, default=0.35, help="피크 사이 최소 간격(초)")
    ap.add_argument("--edge-rel", type=float, default=0.4, help="시작·끝 = 피크 높이의 이 비율까지 내려간 지점")
    ap.add_argument("--max-punch", type=float, default=0.8, help="펀치 구간 최대 길이(초)")
    ap.add_argument("--viz", metavar="VIDEO_ID", help="처리 결과를 viser 로 재생 (원본 p1_2 의 시각화)")
    args = ap.parse_args()

    paths = get_paths(args.data)
    name = args.out or out_name(args)
    out_dir = paths["processed"] / name
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.viz:
        from utils.viser_test import PoseViser
        z = np.load(out_dir / f"{args.viz}.npz")
        PoseViser(fps=float(z["fps"])).play_sequence(z["pose"])
        return

    sources = load_sources(paths["sources"])
    if args.ids:
        sources = [r for r in sources if r["video_id"] in set(args.ids)]
    print(f"단계: {name}  →  {out_dir}")
    print(f"영상 {len(sources)}개")

    infos = []
    for r in sources:
        if not (paths["raw"] / f"{r['video_id']}.npz").exists():
            print(f"  !! {r['video_id']}: raw_keypoints 없음 (p1 먼저 실행) → 건너뜀")
            continue
        info = process_video(r, paths, out_dir, args)
        infos.append(info)
        print(f"  {info['video_id']:<22} det {info['detection_rate']:.0%}  interp {info.get('n_interp_frames', 0):>3}  "
              f"drop {info.get('n_dropped_frames', 0):>3}  seg {info.get('n_segments', 0)}  "
              f"yaw {info.get('yaw_deg')}  punches(auto) {info.get('n_punches_auto', '-')}"
              + ("  [manual]" if info.get("annotation_used") == "manual" else ""))

    cols = sorted({k for i in infos for k in i}, key=lambda k: list(infos[0]).index(k) if k in infos[0] else 99)
    with open(out_dir / "summary.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(infos)
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)
    print(f"\n요약 → {out_dir / 'summary.csv'}")
    if args.annotate:
        print(f"자동 펀치 구간 → {paths['annotations']}/<id>_auto.csv  (그림: annotations/plots/)")
        print("  틀린 곳은 <id>_auto.csv 를 <id>.csv 로 복사해 고치면 p2·p4 가 그것을 우선 쓴다.")


if __name__ == "__main__":
    main()
