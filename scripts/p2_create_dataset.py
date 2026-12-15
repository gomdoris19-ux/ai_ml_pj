"""p2: 키포인트 시퀀스를 30프레임 창으로 자르고 라벨을 붙여 학습·검증·테스트 데이터를 만든다.

원본에서 그대로 둔 것
  - 창 길이 SEQ_LENGTH=30, STRIDE=15 (바꾸려면 실험으로 근거를 만든다)
  - 입력 raw 특징 = 프레임마다 33×3 = 99차원 → 창 하나 (30, 99)
  - VAL_RATIO=0.2, SEED=42
원본에서 바꾼 것 (이유)
  - 클래스를 폴더 이름이 아니라 sources.csv 에서 읽는다 (사람·각도·손잡이 메타데이터를 함께 쓰기 위해)
  - 영상 단위 → **사람 단위** 분할: 한 사람의 영상은 train / val / test 중 한 곳에만 들어간다.
    같은 사람의 다른 영상이 train·val 에 나뉘면 그 사람 습관을 외워서 검증 점수가 부풀려진다.
  - 테스트(split=test) 영상은 X_test 로 따로 저장만 하고 학습·검증에는 절대 쓰지 않는다 (p4 에서만 평가).
  - 사람 단위 k-fold (--folds): 검증 사람이 적어 분할 하나의 결과가 흔들리므로 fold 평균으로 비교한다.
  - 라벨 규칙 (--labels punch): 펀치는 0.3초인데 창은 1초라 '펀치 영상의 창' 대부분이 실제로는 가드 자세다.
      펀치 피크가 창 가운데 영역에 있으면 → 그 펀치 클래스
      창 안에 펀치 프레임이 하나도 없으면 → guard
      펀치가 가장자리에 걸쳐만 있으면   → 버림 (애매)
    --labels video 는 원본처럼 영상의 모든 창에 영상 클래스를 붙인다 (E0 재현용, 4클래스).
  - 특징 (--features): raw(99) 또는 shoulder(99 + 어깨 회전 특징 8)
  - 창마다 메타데이터(video_id, person, stance, view, 프레임 범위)를 meta_*.csv 로 저장 → 조건별 정확도 계산에 씀

출력: data/dataset/<exp>/
  X_train.npy y_train.npy X_val.npy y_val.npy           (원본 p3 와 같은 이름)
  X_test.npy y_test.npy                                   (p4 평가 전용)
  X_trainval.npy y_trainval.npy meta_trainval.csv         (k-fold 용: fold 열 포함)
  meta_train.csv meta_val.csv meta_test.csv
  labels.json  config.json  splits.json

사용 예
  python scripts/p2_create_dataset.py --exp E0 --source raw --labels video
  python scripts/p2_create_dataset.py --exp E3 --source processed --processed interp_resample_scale_mirror_yaw
"""
import sys
import csv
import json
import argparse
from pathlib import Path
from collections import Counter

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from common import (get_paths, add_data_arg, load_sources, load_annotations, load_sequence,  # noqa: E402
                    frame_event_info, window_label, segment_windows, compute_features, save_json,
                    PUNCH_CLASSES, LABELS_PUNCH_MODE, LABELS_VIDEO_MODE, FEATURE_SETS, SHOULDER_FEATURE_NAMES)

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42
META_COLS = ["video_id", "person", "class", "stance", "view", "place", "split", "start", "end",
             "start_s", "end_s", "label", "fold"]


# ---------------------------------------------------------------------------
# 사람 단위 분할
# ---------------------------------------------------------------------------
MIXED = "mixed"   # 여러 펀치가 섞인 구간 (따라하기·강습 영상). 펀치마다 사람이 확인한 라벨 <id>.csv 를 쓴다


def _row_classes(r):
    """행이 가진 클래스 목록. mixed 행은 그 안의 펀치 라벨들 (분할 때 클래스 균형을 맞추는 데 씀)."""
    return r.get("_classes") or [r["class"]]


def _person_table(rows):
    table = {}
    for r in rows:
        table.setdefault(r["person"], []).extend(_row_classes(r))
    return table


def split_persons(rows, val_ratio, rng, trials=3000):
    """검증 사람을 고른다. 목표: 검증 영상 비율 ≈ val_ratio, 모든 클래스가 train·val 양쪽에 있음.

    사람마다 영상 수와 클래스가 달라 정확히 맞출 수 없으므로 무작위로 여러 번 뽑아 가장 나은 조합을 고른다.
    """
    table = _person_table(rows)
    persons = sorted(table)
    classes = sorted({c for r in rows for c in _row_classes(r)})
    n_total = sum(len(v) for v in table.values())
    best, best_score = None, None
    for _ in range(trials):
        k = rng.integers(1, len(persons))
        val = set(rng.choice(persons, size=k, replace=False).tolist())
        val_cls = Counter(c for p in val for c in table[p])
        tr_cls = Counter(c for p in persons if p not in val for c in table[p])
        missing = sum(1 for c in classes if val_cls[c] == 0) + sum(1 for c in classes if tr_cls[c] == 0)
        frac = sum(len(table[p]) for p in val) / n_total
        score = missing * 10 + abs(frac - val_ratio)
        if best_score is None or score < best_score:
            best, best_score = val, score
    return sorted(best)


def make_folds(rows, k, rng, trials=3000):
    """사람을 k 개 fold 로 나눈다. 각 fold 에 모든 클래스가 들어가고 fold 크기가 비슷하도록 무작위 탐색."""
    table = _person_table(rows)
    persons = sorted(table)
    k = min(k, len(persons))
    classes = sorted({c for r in rows for c in _row_classes(r)})
    best, best_score = None, None
    for _ in range(trials):
        assign = {p: int(rng.integers(k)) for p in persons}
        if len(set(assign.values())) < k:
            continue
        missing, sizes = 0, []
        for f in range(k):
            cls = Counter(c for p in persons if assign[p] == f for c in table[p])
            missing += sum(1 for c in classes if cls[c] == 0)
            sizes.append(sum(cls.values()))
        score = missing * 10 + float(np.std(sizes)) / max(np.mean(sizes), 1)
        if best_score is None or score < best_score:
            best, best_score = assign, score
    return best, k


# ---------------------------------------------------------------------------
# 영상 → 창
# ---------------------------------------------------------------------------
def video_windows(paths, row, args, label_names):
    """영상 한 개의 창 특징과 라벨, 메타데이터. 버린 창 수도 센다."""
    seq = load_sequence(paths, row["video_id"], args.source, args.processed)
    feats = compute_features(seq["pose"], args.features)
    if not np.isfinite(feats).all():
        raise ValueError(f"{row['video_id']}: 특징에 NaN/Inf 가 있음")
    times = seq["times"]
    starts = segment_windows(seq["segment"], args.seq_len, args.stride)

    if args.labels == "punch":
        default = row["class"] if row["class"] in PUNCH_CLASSES else None
        events, ann_src = load_annotations(paths["annotations"], row["video_id"], default)
        if ann_src is None:
            raise FileNotFoundError(f"{row['video_id']}: 펀치 구간 라벨이 없음 (p1_2 를 먼저 실행)")
        in_punch, peak_label = frame_event_info(times, events)

    if args.labels == "video" and row["class"] == MIXED:
        # E0(원본 방식)은 모든 창에 영상 라벨을 준다. 섞인 구간은 영상 라벨이 없으므로
        # 창 가운데에서 가장 가까운 펀치의 라벨을 준다 (guard 없이 모든 창 사용 = 원본 방식에 가장 가까움)
        events, _ = load_annotations(paths["annotations"], row["video_id"], None)
        ev_pk = np.array([e["peak"] for e in events if e["label"] in PUNCH_CLASSES])
        ev_lab = [e["label"] for e in events if e["label"] in PUNCH_CLASSES]

    X, y, meta, n_drop = [], [], [], 0
    for s in starts:
        if args.labels == "video" and row["class"] == MIXED:
            tc = times[s + args.seq_len // 2]
            lab = ev_lab[int(np.argmin(np.abs(ev_pk - tc)))] if len(ev_pk) else None
        elif args.labels == "video":
            lab = row["class"]
        else:
            lab = window_label(in_punch, peak_label, s, args.seq_len, args.center_frac)
        if lab is None or lab not in label_names:
            n_drop += 1
            continue
        X.append(feats[s:s + args.seq_len])
        y.append(label_names.index(lab))
        e = s + args.seq_len - 1
        meta.append({"video_id": row["video_id"], "person": row["person"], "class": row["class"],
                     "stance": row["stance"], "view": row["view"], "place": row["place"], "split": row["split"],
                     "start": s, "end": e, "start_s": f"{times[s]:.3f}", "end_s": f"{times[e]:.3f}",
                     "label": lab, "fold": ""})
    return X, y, meta, n_drop


def write_meta(path, meta):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=META_COLS)
        w.writeheader()
        w.writerows(meta)


def to_arrays(X, y, seq_len, dim):
    if not X:
        return np.zeros((0, seq_len, dim), np.float32), np.zeros(0, np.int64)
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int64)


def build_dataset(args):
    paths = get_paths(args.data)
    if args.source == "processed" and not args.processed:
        raise SystemExit("--source processed 에는 --processed <p1_2 출력 폴더 이름> 이 필요")
    rng = np.random.default_rng(args.seed)
    label_names = LABELS_VIDEO_MODE if args.labels == "video" else LABELS_PUNCH_MODE

    sources = [r for r in load_sources(paths["sources"]) if r["class"] in PUNCH_CLASSES + [MIXED]]
    for r in sources:
        if r["class"] == MIXED:
            events, src = load_annotations(paths["annotations"], r["video_id"], None)
            if src != "manual":
                raise SystemExit(f"{r['video_id']}: mixed 행은 사람이 확인한 펀치별 라벨 annotations/{r['video_id']}.csv 가 필요 "
                                 "(tools/make_punch_labels.py)")
            r["_classes"] = sorted({e["label"] for e in events if e["label"] in PUNCH_CLASSES})
    trainval = [r for r in sources if r["split"] == "trainval"]
    test = [r for r in sources if r["split"] == "test"]

    # --- 독립성 확인: 테스트 사람은 학습·검증에 없어야 한다
    overlap = {r["person"] for r in trainval} & {r["person"] for r in test}
    if overlap:
        raise SystemExit(f"테스트 사람이 학습·검증에도 있음: {sorted(overlap)} → sources.csv 의 split 을 고칠 것")

    val_persons = split_persons(trainval, args.val_ratio, rng)
    fold_of, k = make_folds(trainval, args.folds, rng) if args.folds > 1 else ({}, 0)

    out = paths["dataset"] / args.exp
    out.mkdir(parents=True, exist_ok=True)

    parts = {"train": ([], [], []), "val": ([], [], []), "test": ([], [], [])}
    dropped = Counter()
    for r in trainval + test:
        part = "test" if r["split"] == "test" else ("val" if r["person"] in val_persons else "train")
        X, y, meta, n_drop = video_windows(paths, r, args, label_names)
        if not X:
            print(f"  창 없음 (너무 짧음): {r['video_id']}")
        for m in meta:
            m["fold"] = fold_of.get(r["person"], "") if part != "test" else ""
        parts[part][0].extend(X)
        parts[part][1].extend(y)
        parts[part][2].extend(meta)
        dropped[part] += n_drop

    dim = compute_features(np.zeros((2, 33, 3)), args.features).shape[1]
    arrays = {p: to_arrays(parts[p][0], parts[p][1], args.seq_len, dim) for p in parts}
    for p in ["train", "val", "test"]:
        np.save(out / f"X_{p}.npy", arrays[p][0])
        np.save(out / f"y_{p}.npy", arrays[p][1])
        write_meta(out / f"meta_{p}.csv", parts[p][2])
    # k-fold 용: train+val 을 합친 것 (fold 열로 나눔)
    Xtv = np.concatenate([arrays["train"][0], arrays["val"][0]])
    ytv = np.concatenate([arrays["train"][1], arrays["val"][1]])
    np.save(out / "X_trainval.npy", Xtv)
    np.save(out / "y_trainval.npy", ytv)
    write_meta(out / "meta_trainval.csv", parts["train"][2] + parts["val"][2])

    labels = {name: i for i, name in enumerate(label_names)}
    with open(out / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)
    persons_by = {"train": sorted({m["person"] for m in parts["train"][2]}), "val": val_persons,
                  "test": sorted({r["person"] for r in test})}
    save_json({"val_persons": val_persons, "persons": persons_by, "folds": fold_of, "k": k},
              out / "splits.json")
    feature_names = [f"{a}{i}" for i in range(33) for a in "xyz"]
    if args.features == "shoulder":
        feature_names += SHOULDER_FEATURE_NAMES
    save_json({"exp": args.exp, "source": args.source, "processed": args.processed, "labels": args.labels,
               "label_names": label_names, "features": args.features, "feat_dim": dim,
               "feature_names": feature_names, "seq_len": args.seq_len, "stride": args.stride,
               "center_frac": args.center_frac, "val_ratio": args.val_ratio, "folds": k, "seed": args.seed,
               "data": str(args.data)}, out / "config.json")

    # --- 요약 출력
    print(f"\n[{args.exp}] source={args.source} {args.processed or ''} labels={args.labels} features={args.features} "
          f"→ {out}")
    print(f"사람: train {len(persons_by['train'])}명, val {len(val_persons)}명 {val_persons}, "
          f"test {len(persons_by['test'])}명 {persons_by['test']}")
    if k:
        print(f"k-fold: {k} folds (사람 단위)")
    header = "split   " + " ".join(f"{n:>9}" for n in label_names) + "     합계  버린 창"
    print(header)
    for p in ["train", "val", "test"]:
        cnt = Counter(arrays[p][1].tolist())
        print(f"{p:<7} " + " ".join(f"{cnt.get(i, 0):>9}" for i in range(len(label_names)))
              + f" {len(arrays[p][1]):>8} {dropped[p]:>8}")
    print("X_train:", arrays["train"][0].shape, " X_val:", arrays["val"][0].shape,
          " X_test:", arrays["test"][0].shape)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="창 데이터셋 만들기")
    add_data_arg(ap)
    ap.add_argument("--exp", default="main", help="실험 이름 (출력 폴더 data/dataset/<exp>)")
    ap.add_argument("--source", choices=["raw", "processed"], default="processed",
                    help="raw = 원본처럼 p1 결과를 그대로 / processed = p1_2 결과")
    ap.add_argument("--processed", help="p1_2 출력 폴더 이름 (예: interp_resample_scale_mirror_yaw)")
    ap.add_argument("--labels", choices=["video", "punch"], default="punch",
                    help="video = 원본처럼 영상 라벨 (4클래스) / punch = 펀치 구간 규칙 + guard (5클래스)")
    ap.add_argument("--features", choices=FEATURE_SETS, default="raw")
    ap.add_argument("--seq-len", type=int, default=SEQ_LENGTH)
    ap.add_argument("--stride", type=int, default=STRIDE)
    ap.add_argument("--center-frac", type=float, default=0.5, help="펀치 피크가 있어야 하는 창 가운데 영역 비율")
    ap.add_argument("--val-ratio", type=float, default=VAL_RATIO)
    ap.add_argument("--folds", type=int, default=5, help="사람 단위 k-fold 수 (1 이면 안 만듦)")
    ap.add_argument("--seed", type=int, default=SEED)
    return ap.parse_args(argv)


if __name__ == "__main__":
    build_dataset(parse_args())
