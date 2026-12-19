"""여러 스크립트가 함께 쓰는 정의와 함수.

p2(학습 창 만들기)와 p4(예측)가 같은 함수로 시퀀스를 읽고 특징을 계산해야
학습 때와 예측 때의 입력이 어긋나지 않는다. 그래서 한곳에 모았다.
"""
from pathlib import Path
import csv
import json

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
N_LM = 33

# ---------------------------------------------------------------------------
# MediaPipe Pose 랜드마크 번호
# ---------------------------------------------------------------------------
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28
L_HEEL, R_HEEL = 29, 30

# 좌우 대칭 쌍 (southpaw 좌우 반전 때 서로 바꾼다)
LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
            (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
MIRROR_PERM = np.arange(N_LM)
for _a, _b in LR_PAIRS:
    MIRROR_PERM[_a], MIRROR_PERM[_b] = _b, _a

# 2D 뼈대 그리기용 연결 (utils/viser_test.py 와 같은 연결 + 얼굴 일부)
POSE_CONNECTIONS = [
    (11, 12), (12, 14), (14, 16), (11, 13), (13, 15),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (28, 30), (30, 32),
    (15, 19), (16, 20), (0, 7), (0, 8),
]

PUNCH_CLASSES = ["jab", "cross", "hook", "uppercut"]
GUARD = "guard"
# 라벨 번호를 고정해 실험마다 같은 번호가 같은 클래스를 뜻하게 한다.
LABELS_PUNCH_MODE = [GUARD] + PUNCH_CLASSES      # 5클래스 (E1 이후)
LABELS_VIDEO_MODE = list(PUNCH_CLASSES)           # 4클래스 (E0: 원본처럼 영상 라벨)

# 클래스별 색 (BGR 아님, matplotlib용 RGB 0~1)
CLASS_COLORS = {
    GUARD: (0.75, 0.75, 0.75),
    "jab": (0.84, 0.15, 0.16),
    "cross": (0.12, 0.47, 0.71),
    "hook": (0.17, 0.63, 0.17),
    "uppercut": (1.00, 0.50, 0.05),
    "punch": (0.58, 0.40, 0.74),
}


# ---------------------------------------------------------------------------
# 얼굴 흐림 (테스트·데모 영상을 보여 줄 때만. 키포인트 추출·학습 입력에는 쓰지 않음)
# ---------------------------------------------------------------------------
FACE_IDS = list(range(11))   # MediaPipe Pose 0~10: 코·눈·귀·입


def face_box(pts):
    """pts: (33, 2) 이미지 픽셀 좌표 → 얼굴을 덮는 정사각형 (x0, y0, x1, y1). 못 구하면 None.
    측면에서는 얼굴 점이 한쪽으로 몰려 폭이 작으므로, 코~어깨 중심 높이로 머리 크기를 함께 어림한다."""
    pts = np.asarray(pts, float)
    face = pts[FACE_IDS]
    if not np.isfinite(face).all():
        return None
    cx, cy = face[:, 0].mean(), face[:, 1].mean()
    span = max(np.ptp(face[:, 0]), np.ptp(face[:, 1]))
    size = 1.9 * span
    sh = pts[[L_SHOULDER, R_SHOULDER]]
    if np.isfinite(sh).all():
        size = max(size, 1.1 * abs(sh[:, 1].mean() - pts[NOSE, 1]), 0.45 * np.linalg.norm(sh[0] - sh[1]))
    size = max(size, 20.0)
    cy -= 0.12 * size   # 눈·코보다 머리 윗부분이 더 큼
    return cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2


def blur_face(frame, box):
    """frame 안의 box 를 모자이크 + 흐림으로 가린다 (제자리 수정)."""
    import cv2
    if box is None:
        return frame
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return frame
    roi = frame[y0:y1, x0:x1]
    small = cv2.resize(roi, (8, 8), interpolation=cv2.INTER_LINEAR)
    roi = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
    k = max(3, ((x1 - x0) // 4) | 1)
    frame[y0:y1, x0:x1] = cv2.GaussianBlur(roi, (k, k), 0)
    return frame


# ---------------------------------------------------------------------------
# 경로
# ---------------------------------------------------------------------------
def get_paths(data_dir="data"):
    """데이터 폴더 기준 경로 모음.

    data_dir 가 기본값(data)이면 결과는 프로젝트의 results/, checkpoints/ 에 쓰고,
    그 밖의 폴더(예: 가짜 데이터 data_synthetic)면 그 폴더 안의 results/, checkpoints/ 에 쓴다.
    가짜 데이터 결과가 실제 결과와 섞이지 않게 하기 위해서다.
    """
    d = Path(data_dir)
    if not d.is_absolute():
        d = PROJECT / d
    out_root = PROJECT if d.resolve() == (PROJECT / "data").resolve() else d
    return {
        "data": d,
        "sources": d / "sources.csv",
        "videos": d / "videos",
        "raw": d / "raw_keypoints",
        "processed": d / "processed",
        "annotations": d / "annotations",
        "dataset": d / "dataset",
        "results": out_root / "results",
        "checkpoints": out_root / "checkpoints",
    }


def add_data_arg(ap):
    ap.add_argument("--data", default="data",
                    help="데이터 폴더 (기본 data). 가짜 데이터로 확인할 때는 data_synthetic")


# ---------------------------------------------------------------------------
# sources.csv
# ---------------------------------------------------------------------------
SOURCE_COLUMNS = ["video_id", "file", "url", "class", "person", "stance", "view",
                  "place", "date", "split", "t_start", "t_end", "note"]


def load_sources(path):
    """sources.csv 를 dict 목록으로 읽는다. video_id 가 비었거나 '#'으로 시작하는 줄은 건너뛴다."""
    rows = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            r = {k.strip(): (v or "").strip() for k, v in r.items() if k}
            vid = r.get("video_id", "")
            if not vid or vid.startswith("#"):
                continue
            for c in SOURCE_COLUMNS:
                r.setdefault(c, "")
            r["stance"] = r["stance"].lower() or "orthodox"
            r["split"] = r["split"].lower() or "trainval"
            rows.append(r)
    ids = [r["video_id"] for r in rows]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise ValueError(f"sources.csv 에 video_id 가 중복됨: {sorted(dup)}")
    return rows


# ---------------------------------------------------------------------------
# 펀치 구간 라벨 (annotations)
# ---------------------------------------------------------------------------
def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def read_event_csv(path, default_label=None):
    """start,end[,peak][,label] (초 단위) csv 를 읽는다. start_s 같은 이름도 받는다."""
    events = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            r = {k.strip().lower(): (v or "").strip() for k, v in r.items() if k}
            s = _f(r.get("start", r.get("start_s")))
            e = _f(r.get("end", r.get("end_s")))
            if not (np.isfinite(s) and np.isfinite(e)) or e < s:
                continue
            p = _f(r.get("peak", r.get("peak_s")))
            if not np.isfinite(p):
                p = 0.5 * (s + e)
            label = r.get("label") or default_label or "punch"
            events.append({"start": s, "end": e, "peak": p, "label": label})
    return events


def load_annotations(ann_dir, video_id, default_label=None):
    """사람이 고친 <id>.csv 가 있으면 그것을, 없으면 자동 검출 <id>_auto.csv 를 쓴다.

    반환: (events, 'manual' | 'auto' | None)
    """
    ann_dir = Path(ann_dir)
    manual = ann_dir / f"{video_id}.csv"
    auto = ann_dir / f"{video_id}_auto.csv"
    if manual.exists():
        return read_event_csv(manual, default_label), "manual"
    if auto.exists():
        return read_event_csv(auto, default_label), "auto"
    return [], None


def frame_event_info(times, events):
    """프레임별로 (펀치 구간에 속한 라벨, 펀치 피크 라벨)을 만든다. 없으면 빈 문자열.

    times: (T,) 초. 피크는 가장 가까운 프레임 하나에만 표시한다
    (그 프레임이 피크에서 1.5 프레임 간격 이상 떨어져 있으면 = 미검출 구간이면 표시하지 않음).
    """
    T = len(times)
    in_punch = np.full(T, "", dtype=object)
    peak_label = np.full(T, "", dtype=object)
    if T == 0:
        return in_punch, peak_label
    dt = float(np.median(np.diff(times))) if T > 1 else 1 / 30
    tol = 1.5 * dt
    for ev in events:
        m = (times >= ev["start"]) & (times <= ev["end"])
        in_punch[m] = ev["label"]
        i = int(np.argmin(np.abs(times - ev["peak"])))
        if abs(times[i] - ev["peak"]) <= tol:
            peak_label[i] = ev["label"]
    return in_punch, peak_label


def window_label(in_punch, peak_label, start, length, center_frac=0.5):
    """창 라벨 규칙.

    - 펀치 피크가 창 가운데 영역(center_frac 비율)에 있으면 → 그 펀치의 라벨
    - 창 안에 펀치 프레임이 하나도 없으면 → guard
    - 펀치가 가장자리에 걸쳐만 있으면 → None (애매하므로 버림)

    stride 가 창 길이의 절반이고 center_frac=0.5 이면 창들의 가운데 영역이 시간축을
    빈틈없이 나누므로, 펀치 하나는 정확히 창 하나의 양성 라벨이 된다.
    """
    margin = int(round(length * (1 - center_frac) / 2))
    c0, c1 = start + margin, start + length - margin
    peaks = [p for p in peak_label[c0:c1] if p]
    if peaks:
        if len(set(peaks)) > 1:      # 가운데에 서로 다른 펀치 두 개 → 애매
            return None
        return peaks[0]
    if not any(in_punch[start:start + length]):
        return GUARD
    return None


# ---------------------------------------------------------------------------
# 시퀀스 읽기 (raw 또는 p1_2 처리 결과)
# ---------------------------------------------------------------------------
def sanitize_times(ts_ms, fps, n):
    """OpenCV 타임스탬프가 비었거나 단조 증가가 아니면 frame/fps 로 대신한다."""
    if ts_ms is None or len(ts_ms) != n:
        return np.arange(n) / fps
    t = np.asarray(ts_ms, dtype=float) / 1000.0
    if n > 1 and (not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0)):
        start = t[0] if np.isfinite(t[0]) else 0.0
        return start + np.arange(n) / fps
    return t


def load_raw_npz(path):
    """p1 결과 npz 를 전체 프레임 기준으로 읽는다.

    반환 dict: world (T,33,4, 미검출 NaN), image (T,33,3), detected (T,), times (T,) 초, fps
    원본 형식(data 배열만 있는 파일)도 읽을 수 있게 data 에서 다시 만든다.
    """
    z = np.load(path, allow_pickle=True)
    fps = float(z["fps"]) if "fps" in z else 30.0
    if "world" in z:
        world = z["world"].astype(float)
        image = z["image"].astype(float) if "image" in z else np.full(world.shape[:2] + (3,), np.nan)
        detected = z["detected"].astype(bool) if "detected" in z else np.isfinite(world[:, 0, 0])
        T = len(world)
        times = sanitize_times(z["timestamps_ms"] if "timestamps_ms" in z else None, fps, T)
    else:
        data = z["data"].astype(float)
        frames = data[:, 0].astype(int)
        T = frames.max() + 1
        world = np.full((T, N_LM, 4), np.nan)
        world[frames, data[:, 1].astype(int)] = data[:, 2:6]
        detected = np.isfinite(world[:, 0, 0])
        image = np.full((T, N_LM, 3), np.nan)
        times = np.arange(T) / fps
    return {"world": world, "image": image, "detected": detected, "times": times, "fps": fps}


def load_raw_original_format(path):
    """원본 p2 와 똑같이 data 배열에서 검출된 프레임만 이어 붙인 (T_det,33,3) 을 만든다.

    E0(원본 그대로) 재현용. 미검출 프레임은 빠지고 그 앞뒤가 그냥 이어진다.
    프레임별 영상 시간도 함께 돌려줘서 라벨 규칙(E1)에 쓸 수 있게 한다.
    """
    z = np.load(path, allow_pickle=True)
    data = z["data"].astype(float)
    order = np.lexsort((data[:, 1], data[:, 0]))      # frame, landmark 순 정렬 (원본 groupby 와 같음)
    data = data[order]
    frames = data[::N_LM, 0].astype(int)
    pose = data[:, 2:5].reshape(-1, N_LM, 3)
    fps = float(z["fps"]) if "fps" in z else 30.0
    if "timestamps_ms" in z and len(z["timestamps_ms"]) > frames.max():
        all_t = sanitize_times(z["timestamps_ms"], fps, len(z["timestamps_ms"]))
        times = all_t[frames]
    else:
        times = frames / fps
    image = z["image"][frames].astype(float) if "image" in z and len(z["image"]) > frames.max() else None
    return {"pose": pose, "times": times, "segment": np.zeros(len(pose), dtype=int),
            "image": image, "fps": fps}


def load_sequence(paths, video_id, source, processed_name=None):
    """학습·예측에 넣을 시퀀스를 읽는다.

    source='raw'       → 원본 방식 (검출 프레임 이어 붙임, 전처리 없음)
    source='processed' → p1_2 결과 data/processed/<processed_name>/<id>.npz
    반환 dict: pose (T,33,3), times (T,), segment (T,), image (T,33,2|3) 또는 None, fps
    """
    if source == "raw":
        return load_raw_original_format(paths["raw"] / f"{video_id}.npz")
    p = paths["processed"] / processed_name / f"{video_id}.npz"
    z = np.load(p, allow_pickle=True)
    return {"pose": z["pose"].astype(float), "times": z["time_s"].astype(float),
            "segment": z["segment"].astype(int), "image": z["image"].astype(float),
            "fps": float(z["fps"])}


def segment_windows(segment, length, stride):
    """같은 segment 안에서만 창 시작 위치를 만든다 (잘라 낸 긴 미검출 구간을 넘지 않게)."""
    starts = []
    if len(segment) == 0:
        return starts
    bounds = np.flatnonzero(np.diff(segment) != 0) + 1
    edges = np.concatenate([[0], bounds, [len(segment)]])
    for a, b in zip(edges[:-1], edges[1:]):
        starts.extend(range(a, b - length + 1, stride))
    return starts


# ---------------------------------------------------------------------------
# 특징
# ---------------------------------------------------------------------------
SHOULDER_FEATURE_NAMES = [
    "twist",            # 어깨선과 골반선의 비틀림 각 (x-z 평면, rad)
    "shoulder_width_frontal",  # 정면(x축)에서 보이는 어깨 폭 / 실제 3D 어깨 폭
    "elbow_angle_L", "elbow_angle_R",   # 팔꿈치 각 / pi (1 = 쭉 펴짐)
    "wrist_height_L", "wrist_height_R",  # (손목 y - 어깨 중심 y) / 몸통 길이
    "wrist_speed_L", "wrist_speed_R",    # 프레임당 손목 이동 거리 / 몸통 길이
]
FEATURE_SETS = ["raw", "shoulder"]


def _angle_xz(v):
    return np.arctan2(v[..., 2], v[..., 0])


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def shoulder_features(pose):
    """어깨 회전 단서 특징 (T,8). 손목 z 는 깊이 오차가 크지만 어깨는 안정적이라는 가설을 확인하기 위한 것."""
    eps = 1e-6
    sh = pose[:, L_SHOULDER] - pose[:, R_SHOULDER]
    hp = pose[:, L_HIP] - pose[:, R_HIP]
    twist = _wrap(_angle_xz(sh) - _angle_xz(hp))
    sw3d = np.linalg.norm(sh, axis=1)
    frontal = np.abs(sh[:, 0]) / (sw3d + eps)

    def elbow(s, e, w):
        u = pose[:, s] - pose[:, e]
        v = pose[:, w] - pose[:, e]
        c = np.sum(u * v, 1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + eps)
        return np.arccos(np.clip(c, -1, 1)) / np.pi

    mid_sh = 0.5 * (pose[:, L_SHOULDER] + pose[:, R_SHOULDER])
    mid_hp = 0.5 * (pose[:, L_HIP] + pose[:, R_HIP])
    torso = np.linalg.norm(mid_sh - mid_hp, axis=1)
    torso = np.maximum(torso, np.median(torso) * 0.5 + eps)

    def height(w):
        return (pose[:, w, 1] - mid_sh[:, 1]) / torso

    def speed(w):
        d = np.zeros(len(pose))
        if len(pose) > 1:
            d[1:] = np.linalg.norm(np.diff(pose[:, w], axis=0), axis=1) / torso[1:]
        return d

    return np.stack([twist, frontal,
                     elbow(L_SHOULDER, L_ELBOW, L_WRIST), elbow(R_SHOULDER, R_ELBOW, R_WRIST),
                     height(L_WRIST), height(R_WRIST),
                     speed(L_WRIST), speed(R_WRIST)], axis=1)


def compute_features(pose, kind="raw"):
    """(T,33,3) → (T,D). raw = 99차원 (원본과 같음), shoulder = raw + 어깨 회전 특징 8차원."""
    base = pose.reshape(len(pose), N_LM * 3)
    if kind == "raw":
        return base
    if kind == "shoulder":
        return np.concatenate([base, shoulder_features(pose)], axis=1)
    raise ValueError(f"알 수 없는 특징: {kind} (가능: {FEATURE_SETS})")


# ---------------------------------------------------------------------------
# 평가 (sklearn 없이 numpy)
# ---------------------------------------------------------------------------
def confusion_matrix(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def metrics_from_cm(cm, labels):
    n = len(labels)
    total = cm.sum()
    acc = float(np.trace(cm) / total) if total else float("nan")
    per = {}
    f1s = []
    for i, name in enumerate(labels):
        tp = cm[i, i]
        support = int(cm[i].sum())
        pred_n = int(cm[:, i].sum())
        rec = tp / support if support else float("nan")
        prec = tp / pred_n if pred_n else (0.0 if support else float("nan"))
        f1 = (2 * prec * rec / (prec + rec)) if support and (prec + rec) > 0 else (0.0 if support else float("nan"))
        per[name] = {"precision": float(prec), "recall": float(rec), "f1": float(f1), "support": support}
        if support:
            f1s.append(f1)
    macro_f1 = float(np.mean(f1s)) if f1s else float("nan")
    return {"accuracy": acc, "macro_f1": macro_f1, "per_class": per,
            "confusion": cm.tolist(), "labels": list(labels), "n": int(total),
            "top_confused": top_confused_pair(cm, labels)}


def top_confused_pair(cm, labels):
    """가장 많이 헷갈린 클래스 쌍 (양방향 합). 예: 'jab<->cross (12)'"""
    n = len(labels)
    best, pair = 0, None
    for i in range(n):
        for j in range(i + 1, n):
            c = cm[i, j] + cm[j, i]
            if c > best:
                best, pair = c, (i, j)
    if pair is None:
        return ""
    return f"{labels[pair[0]]}<->{labels[pair[1]]} ({best})"


def group_accuracy(y_true, y_pred, groups):
    out = {}
    y_true, y_pred, groups = map(np.asarray, (y_true, y_pred, groups))
    for g in sorted(set(groups.tolist())):
        m = groups == g
        out[str(g)] = {"accuracy": float(np.mean(y_true[m] == y_pred[m])), "n": int(m.sum())}
    return out


def plot_confusion(cm, labels, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.asarray(cm)
    row = cm.sum(1, keepdims=True)
    norm = np.divide(cm, row, out=np.zeros_like(cm, dtype=float), where=row > 0)
    fig, ax = plt.subplots(figsize=(1.2 * len(labels) + 2, 1.1 * len(labels) + 1.5))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xticks(range(len(labels)), labels, rotation=30)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
