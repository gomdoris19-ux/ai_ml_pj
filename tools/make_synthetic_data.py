"""파이프라인 확인용 가짜 데이터 생성기.

⚠ 여기서 만든 데이터는 코드가 끝까지 도는지 확인하는 용도일 뿐이다. 보고서·실험 결과에 쓰지 않는다.
   모두 data_synthetic/ 에만 쓰고, 이 폴더는 .gitignore 에 들어 있다.

p1 이 만드는 것과 같은 형식의 raw_keypoints/<id>.npz 를 직접 만든다 (MediaPipe 를 거치지 않음).
실제 데이터에서 문제가 될 만한 것들을 일부러 넣었다:
  - 30fps / 60fps 영상 섞임                (→ p1_2 리샘플 확인)
  - 짧은 미검출(2~6프레임), 가끔 긴 미검출(1~2초), 검출률이 낮은 영상 1개   (→ 보간·자르기, 90% 경고 확인)
  - 사람마다 다른 몸 크기, 정면·45°·측면 카메라, southpaw    (→ 크기·yaw·좌우 반전 확인)
  - z(깊이) 잡음을 x·y 보다 크게             (MediaPipe 의 깊이 추정 오차를 흉내)
  - 펀치는 0.25~0.4초, 펀치 사이는 가드 자세   (→ guard 클래스와 창 라벨 규칙 확인)
테스트·데모 영상은 p4 가 영상 위에 그리는 기능을 확인하도록 막대 인형 mp4 도 만든다.

실행:  python tools/make_synthetic_data.py            (기본 출력: data_synthetic/)
       python tools/make_synthetic_data.py --check    (p1_2 자동 펀치 검출을 정답과 비교)
"""
import sys
import csv
import json
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from common import (N_LM, MIRROR_PERM, POSE_CONNECTIONS, PUNCH_CLASSES, read_event_csv,  # noqa: E402
                    L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST, L_HIP, R_HIP,
                    L_KNEE, R_KNEE, L_ANKLE, R_ANKLE, L_HEEL, R_HEEL)

W, H, PX = 320, 240, 110          # 가짜 영상 크기와 m→픽셀 배율
VIEW_DEG = {"front": 0.0, "45": 45.0, "side": 90.0}


def rot_y(v, ang):
    """y 축 둘레 회전. ang>0 이면 (1,0,0) → (cos, 0, -sin): 몸의 왼쪽이 앞(-z, 카메라 쪽)으로 나온다."""
    c, s = np.cos(ang), np.sin(ang)
    v = np.asarray(v, float)
    out = v.copy()
    out[..., 0] = c * v[..., 0] + s * v[..., 2]
    out[..., 2] = -s * v[..., 0] + c * v[..., 2]
    return out


def two_bone(root, target, l1, l2, pole):
    """두 마디(어깨-팔꿈치-손목, 골반-무릎-발목) IK. 가운데 관절과 실제 끝 위치를 돌려준다."""
    d = target - root
    dist = np.linalg.norm(d)
    dist_c = np.clip(dist, 1e-3, (l1 + l2) * 0.995)
    dirv = d / max(dist, 1e-6)
    end = root + dirv * dist_c
    x = (l1 ** 2 - l2 ** 2 + dist_c ** 2) / (2 * dist_c)
    h = np.sqrt(max(l1 ** 2 - x ** 2, 0.0))
    p = pole - np.dot(pole, dirv) * dirv
    p = p / (np.linalg.norm(p) + 1e-9)
    return root + dirv * x + p * h, end


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def punch_state(kind, p):
    """펀치 진행도 p(0~1)에 따른 (손 목표 위치 함수, 어깨 비틀림, 무릎 굽힘, 뒤꿈치 들림)."""
    e = np.sin(np.pi * np.clip(p, 0, 1))             # 뻗었다가 돌아오는 정도
    if kind == "jab":
        return {"hand": "L", "ext": e, "target": np.array([0.03, 0.63, -0.70]),
                "twist": np.radians(6) * e, "drop": 0.0, "heel": 0.0, "pole": np.array([0.3, -1, 0])}
    if kind == "cross":
        return {"hand": "R", "ext": e, "target": np.array([0.02, 0.63, -0.72]),
                "twist": -np.radians(42) * e, "drop": 0.02 * e, "heel": 0.06 * e,
                "pole": np.array([-0.3, -1, 0])}
    if kind == "hook":
        return {"hand": "L", "ext": e, "hook_p": p, "twist": np.radians(12) - np.radians(45) * smoothstep(p),
                "drop": 0.02 * e, "heel": 0.0, "pole": np.array([1.0, 0.6, 0])}
    if kind == "uppercut":
        return {"hand": "R", "ext": e, "upper_p": p, "twist": -np.radians(22) * e,
                "drop": 0.07 * np.sin(np.pi * np.clip(p / 0.55, 0, 1)), "heel": 0.02 * e,
                "pole": np.array([-0.5, -1, 0.2])}
    raise ValueError(kind)


def hook_pos(p):
    """훅: 가드 → 옆으로 → 앞을 가로질러 수평 원호 → 가드."""
    center, r = np.array([0.0, 0.62, -0.08]), 0.42
    ang = np.radians(75 - 90 * smoothstep((p - 0.15) / 0.65))
    return center + r * np.array([np.sin(ang), 0.0, -np.cos(ang)])


def upper_pos(p, guard):
    low = np.array([-0.10, 0.36, -0.22])
    high = np.array([-0.02, 0.72, -0.40])
    if p < 0.35:
        return guard + (low - guard) * smoothstep(p / 0.35)
    if p < 0.7:
        return low + (high - low) * smoothstep((p - 0.35) / 0.35)
    return high + (guard - high) * smoothstep((p - 0.7) / 0.3)


def body_pose(s, t_phase, state):
    """한 프레임의 33개 랜드마크 (orthodox, 카메라를 향해 섬, 골반 중심 원점, y 위쪽 +, 단위 m)."""
    stance = np.radians(32)
    twist = state["twist"] if state else 0.0
    drop = (state["drop"] if state else 0.0) + 0.012 * np.sin(2 * np.pi * 1.6 * t_phase)   # 스텝 바운스
    heel = state["heel"] if state else 0.0
    P = np.zeros((N_LM, 3))

    hip_half = rot_y([0.10 * s, 0, 0], stance)
    P[L_HIP], P[R_HIP] = hip_half, -hip_half
    sh_c = np.array([0, 0.50 * s, -0.03 * s])
    sh_half = rot_y([0.18 * s, 0, 0], stance + twist)
    P[L_SHOULDER], P[R_SHOULDER] = sh_c + sh_half, sh_c - sh_half

    # 머리 (턱을 당기고 정면을 봄)
    head = np.array([0, 0.66 * s, -0.08 * s]) + rot_y([0, 0, 0], 0)
    P[0] = head + [0, 0.02 * s, -0.08 * s]
    for i, dx in zip([1, 2, 3], [0.015, 0.03, 0.045]):
        P[i] = head + [dx * s, 0.05 * s, -0.07 * s]
    for i, dx in zip([4, 5, 6], [0.015, 0.03, 0.045]):
        P[i] = head + [-dx * s, 0.05 * s, -0.07 * s]
    P[7], P[8] = head + [0.07 * s, 0.03 * s, 0], head + [-0.07 * s, 0.03 * s, 0]
    P[9], P[10] = head + [0.02 * s, -0.02 * s, -0.08 * s], head + [-0.02 * s, -0.02 * s, -0.08 * s]

    # 다리 (왼발 앞, 오른발 뒤)
    y_ankle = -0.83 * s + drop
    ankles = {"L": np.array([0.12 * s, y_ankle, -0.25 * s]), "R": np.array([-0.15 * s, y_ankle, 0.25 * s])}
    for side, hip_i, knee_i, ank_i, heel_i, toe_i in [("L", L_HIP, L_KNEE, L_ANKLE, L_HEEL, 31),
                                                       ("R", R_HIP, R_KNEE, R_ANKLE, R_HEEL, 32)]:
        a = ankles[side].copy()
        lift = heel if side == "R" else 0.0
        a[1] += lift * 0.6
        knee, a = two_bone(P[hip_i], a, 0.43 * s, 0.42 * s, np.array([0, 0, -1.0]))
        P[knee_i], P[ank_i] = knee, a
        P[heel_i] = a + [0, -0.04 * s + lift, 0.06 * s]
        P[toe_i] = a + [0, -0.06 * s, -0.14 * s]

    # 팔
    guard = {"L": np.array([0.10, 0.60, -0.30]) * s, "R": np.array([-0.10, 0.58, -0.13]) * s}
    for side, sh_i, el_i, wr_i in [("L", L_SHOULDER, L_ELBOW, L_WRIST), ("R", R_SHOULDER, R_ELBOW, R_WRIST)]:
        target = guard[side].copy()
        pole = np.array([0.6 if side == "L" else -0.6, -1.0, 0.3])
        if state and state["hand"] == side:
            pole = state["pole"]
            if "hook_p" in state:
                p = state["hook_p"]
                arc = hook_pos(p) * s
                w_in = smoothstep(p / 0.15) * (1 - smoothstep((p - 0.85) / 0.15))
                target = guard[side] + (arc - guard[side]) * w_in
            elif "upper_p" in state:
                target = upper_pos(state["upper_p"], guard[side] / s) * s
            else:
                target = guard[side] + (state["target"] * s - guard[side]) * state["ext"]
        elbow, wrist = two_bone(P[sh_i], target, 0.29 * s, 0.27 * s, pole)
        P[el_i], P[wr_i] = elbow, wrist
        fdir = (wrist - elbow) / (np.linalg.norm(wrist - elbow) + 1e-9)
        side_v = np.cross(fdir, [0, 1, 0])
        side_v /= np.linalg.norm(side_v) + 1e-9
        off = 0 if side == "L" else 1
        P[17 + off] = wrist + fdir * 0.07 * s + side_v * 0.02 * s     # pinky
        P[19 + off] = wrist + fdir * 0.08 * s                          # index
        P[21 + off] = wrist + fdir * 0.04 * s - side_v * 0.02 * s      # thumb
    return P


def make_schedule(rng, duration, kinds, gap_range=(0.9, 2.0)):
    """펀치 시작 시각·길이·종류 목록. 펀치 사이에는 가드 자세."""
    events, t = [], rng.uniform(0.8, 1.5)
    while t < duration - 1.0:
        k = kinds[rng.integers(len(kinds))] if isinstance(kinds, list) else kinds
        dur = rng.uniform(0.25, 0.4)
        events.append((t, dur, k))
        t += dur + rng.uniform(*gap_range)
    return events


def make_combo_schedule(rng, duration):
    combos = [["jab", "cross"], ["jab", "cross", "hook"], ["jab", "uppercut"], ["hook", "cross"],
              ["jab", "jab", "cross"], ["uppercut", "hook"], ["cross", "hook", "cross"]]
    events, t = [], 1.0
    while t < duration - 3.0:
        for k in combos[rng.integers(len(combos))]:
            dur = rng.uniform(0.25, 0.38)
            events.append((t, dur, k))
            t += dur + rng.uniform(0.12, 0.25)
        t += rng.uniform(1.2, 2.2)
    return events


def generate_video(rng, spec):
    fps, duration = spec["fps"], spec["duration"]
    T = int(duration * fps)
    times = np.arange(T) / fps
    s = spec["scale"]
    if spec["class"] == "combo":
        sched = make_combo_schedule(rng, duration)
    else:
        sched = make_schedule(rng, duration, spec["class"])

    world = np.zeros((T, N_LM, 3))
    for f, t in enumerate(times):
        state = None
        for (t0, dur, k) in sched:
            if t0 <= t <= t0 + dur:
                state = punch_state(k, (t - t0) / dur)
                break
        world[f] = body_pose(s, t, state)

    if spec["stance"] == "southpaw":          # 거울상: x 뒤집고 좌우 이름 교환
        world = world[:, MIRROR_PERM]
        world[..., 0] *= -1
    view = np.radians(VIEW_DEG[spec["view"]] + rng.uniform(-10, 10)) * spec["view_sign"]
    world = rot_y(world, view)

    # 잡음: 프레임별 잡음 + 느린 흔들림, 깊이(z)는 크게. 측면일수록 깊이 잡음이 몸 앞뒤 방향과 겹친다.
    noise = rng.normal(0, 1, world.shape) * np.array([0.008, 0.008, 0.025])
    drift = np.cumsum(rng.normal(0, 0.002, (T, 1, 3)), axis=0)
    drift -= drift.mean(0)
    world_noisy = world + noise + drift

    # 2D 이미지 좌표 (정사영 + 천천히 좌우로 움직임)
    pan = 18 * np.sin(2 * np.pi * times / rng.uniform(8, 14))[:, None]
    u = W / 2 + PX * world[..., 0] + pan
    v = H * 0.5 - PX * world[..., 1]
    image = np.stack([u, v, np.ones_like(u)], axis=-1)

    # 미검출
    detected = np.ones(T, dtype=bool)
    for _ in range(rng.integers(0, 5)):
        a = rng.integers(0, T - 10)
        detected[a:a + rng.integers(2, 7)] = False
    if rng.random() < 0.3:
        a = rng.integers(int(fps * 3), T - int(fps * 3))
        detected[a:a + int(fps * rng.uniform(1.0, 2.0))] = False
    if spec.get("low_detection"):
        for _ in range(12):
            a = rng.integers(0, T - 10)
            detected[a:a + rng.integers(5, 12)] = False

    vis = np.full((T, N_LM, 1), 0.95)
    w4 = np.concatenate([world_noisy, vis], axis=-1)
    w4[~detected] = np.nan
    img = image.copy()
    img[~detected] = np.nan

    rows = []
    for f in np.flatnonzero(detected):
        for i in range(N_LM):
            x, y, z, vv = w4[f, i]
            rows.append([f, i, x, y, z, vv])
    data = np.asarray(rows, dtype=float)
    events = [{"start": t0, "end": t0 + dur, "peak": t0 + dur / 2, "label": k} for (t0, dur, k) in sched]
    return {"data": data, "world": w4, "image": img, "detected": detected,
            "timestamps_ms": times * 1000.0, "video_frame": np.arange(T), "fps": fps,
            "true_image": image}, events


def write_video(path, image, fps, events, title):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for f in range(len(image)):
        frame = np.full((H, W, 3), 60, np.uint8)
        pts = image[f, :, :2]
        for a, b in POSE_CONNECTIONS:
            cv2.line(frame, tuple(int(x) for x in pts[a]), tuple(int(x) for x in pts[b]), (220, 220, 220), 3)
        cv2.circle(frame, tuple(int(x) for x in pts[0]), 10, (220, 220, 220), 2)
        cv2.putText(frame, title, (4, H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
        vw.write(frame)
    vw.release()


def build_specs(rng):
    """사람·조건 구성. 실제 계획과 같게: 클래스당 학습·검증 9개(YouTube 6 + 나 2 + 친구1 1), 테스트 2개(친구2, 친구3)."""
    specs = []
    views = ["front", "45", "side"]
    for cls in PUNCH_CLASSES:
        for k in range(1, 7):        # YouTube: 영상마다 다른 사람
            specs.append({"video_id": f"{cls}_yt{k:02d}", "class": cls, "person": f"yt_{cls}_{k:02d}",
                          "stance": "southpaw" if rng.random() < 0.25 else "orthodox",
                          "view": views[rng.integers(3)], "place": "gym_youtube", "split": "trainval",
                          "fps": 60 if rng.random() < 0.3 else 30, "url": f"https://example.invalid/{cls}{k}"})
        for k, view in enumerate(["front", "45"], start=1):
            specs.append({"video_id": f"{cls}_me{k:02d}", "class": cls, "person": "me", "stance": "orthodox",
                          "view": view, "place": "home", "split": "trainval", "fps": 30, "url": ""})
        specs.append({"video_id": f"{cls}_f1_01", "class": cls, "person": "friend1", "stance": "orthodox",
                      "view": "side", "place": "fitness_center", "split": "trainval", "fps": 60, "url": ""})
        specs.append({"video_id": f"{cls}_f2_test", "class": cls, "person": "friend2", "stance": "orthodox",
                      "view": "front", "place": "park", "split": "test", "fps": 30, "url": ""})
        specs.append({"video_id": f"{cls}_f3_test", "class": cls, "person": "friend3", "stance": "southpaw",
                      "view": "45", "place": "park", "split": "test", "fps": 30, "url": ""})
    specs.append({"video_id": "combo_f2_demo", "class": "combo", "person": "friend2", "stance": "orthodox",
                  "view": "front", "place": "park", "split": "demo", "fps": 30, "url": ""})
    for sp in specs:
        sp["scale"] = float(rng.uniform(0.85, 1.15)) if sp["person"].startswith("yt") else \
            {"me": 1.0, "friend1": 0.93, "friend2": 1.08, "friend3": 0.9}[sp["person"]]
        sp["duration"] = float(rng.uniform(20, 35)) if sp["class"] != "combo" else 45.0
        sp["view_sign"] = 1 if rng.random() < 0.5 else -1
        sp["date"] = "2026-12-20" if sp["split"] != "trainval" else "2026-12-16"
    specs[3]["low_detection"] = True          # 검출률 90% 미만 경고 확인용
    return specs


def check_detection(out):
    """p1_2 자동 검출 결과를 실제 펀치 시각과 비교 (피크가 실제 펀치 구간 안에 있으면 맞음)."""
    tp = fp = fn = 0
    for true_path in sorted((out / "true_events").glob("*.csv")):
        vid = true_path.stem
        auto = out / "annotations" / f"{vid}_auto.csv"
        if not auto.exists():
            continue
        truth = read_event_csv(true_path)
        det = read_event_csv(auto)
        used = set()
        for d in det:
            hit = [i for i, t in enumerate(truth) if t["start"] - 0.05 <= d["peak"] <= t["end"] + 0.05 and i not in used]
            if hit:
                used.add(hit[0])
                tp += 1
            else:
                fp += 1
        fn += len(truth) - len(used)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    print(f"자동 펀치 검출 (가짜 데이터): precision {prec:.3f}, recall {rec:.3f}  (TP {tp}, FP {fp}, FN {fn})")
    print("※ 미검출 구간 안의 펀치는 원래 찾을 수 없으므로 recall 이 1 보다 조금 낮은 것은 정상")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_synthetic")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="생성 대신 p1_2 자동 검출 정확도 확인")
    args = ap.parse_args()
    out = ROOT / args.out
    if args.check:
        check_detection(out)
        return

    rng = np.random.default_rng(args.seed)
    specs = build_specs(rng)
    for sub in ["raw_keypoints", "videos", "annotations", "true_events"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    with open(out / "sources.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "file", "url", "class", "person", "stance", "view", "place", "date", "split",
                    "t_start", "t_end", "note"])
        for sp in specs:
            w.writerow([sp["video_id"], f"videos/{sp['video_id']}.mp4", sp["url"], sp["class"], sp["person"],
                        sp["stance"], sp["view"], sp["place"], sp["date"], sp["split"], "", "",
                        "SYNTHETIC — 보고서에 쓰지 않음"])

    for sp in specs:
        rec, events = generate_video(rng, sp)
        vid = sp["video_id"]
        save = {k: v for k, v in rec.items() if k != "true_image"}
        T = len(rec["detected"])
        np.savez(out / "raw_keypoints" / f"{vid}.npz", **save, width=W, height=H, n_frames=T,
                 n_detected=int(rec["detected"].sum()))
        with open(out / "raw_keypoints" / f"{vid}_meta.json", "w", encoding="utf-8") as f:
            json.dump({"video_id": vid, "fps": sp["fps"], "n_frames": T, "n_detected": int(rec["detected"].sum()),
                       "detection_rate": float(rec["detected"].mean()), "synthetic": True}, f, indent=2)
        with open(out / "true_events" / f"{vid}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["start", "end", "peak", "label"])
            for e in events:
                w.writerow([f"{e['start']:.3f}", f"{e['end']:.3f}", f"{e['peak']:.3f}", e["label"]])
        if sp["split"] in ("test", "demo"):
            write_video(out / "videos" / f"{vid}.mp4", rec["true_image"], sp["fps"], events, f"SYNTHETIC {vid}")
        if sp["class"] == "combo":
            # 콤비네이션 데모의 수동 정답 (start,end,label) — 실제로는 사람이 영상을 보고 작성
            with open(out / "annotations" / f"{vid}.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["start", "end", "label"])
                for e in events:
                    w.writerow([f"{e['start']:.3f}", f"{e['end']:.3f}", e["label"]])
        print(f"{vid:<18} {sp['class']:<9} {sp['person']:<14} {sp['stance']:<9} {sp['view']:<5} "
              f"{sp['fps']}fps  {T} frames  det {rec['detected'].mean():.0%}  punches {len(events)}")
    print(f"\n가짜 데이터 {len(specs)}개 → {out}")


if __name__ == "__main__":
    main()
