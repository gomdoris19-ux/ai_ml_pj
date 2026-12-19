"""p4: 테스트 영상 예측과 시각화.

원본은 영상 전체 창의 확률을 평균해 영상당 라벨 하나를 냈다. 권투에서는 한 영상 안에 펀치와 가드가
번갈아 나오고, 데모(콤비네이션)에서는 펀치 종류도 바뀌므로 **프레임별 라벨**을 만든다.
  1. 작은 stride(기본 3프레임)로 창을 촘촘히 잘라 창마다 확률을 낸다.
  2. 이웃한 창 확률을 이동평균(기본 5개 창 ≈ 0.5초)해 창마다 라벨이 깜빡이는 것을 줄인다.
  3. 각 프레임은 가운데가 가장 가까운 창의 확률을 받는다.

출력 (results/<exp>/test/)
  <id>_overlay.mp4      원본 영상 + 2D 뼈대 + 예측 라벨 + 클래스별 확신도 막대 + 펀치 횟수. 정답과 다르면 빨간 테두리
  <id>_timeline.png     정답 / 예측 / 확신도를 시간축으로 (틀린 구간 빨간색 표시)
  <id>_frames.csv       프레임별 시간, 정답, 예측, 클래스별 확률
  test_metrics.json     테스트 전체: 창 단위(p2 와 같은 라벨 규칙), 프레임 단위, 펀치(이벤트) 단위 정확도, 조건별 정확도
  confusion_window.png  창 단위 혼동 행렬 (검증과 같은 기준이라 비교 가능)
  confusion_frame.png   프레임 단위 혼동 행렬
  confusion_event.png   펀치 하나하나를 맞혔는지 (구간 안 예측의 다수결. 펀치를 못 찾으면 guard)
  per_video.csv         영상별 정확도와 펀치 횟수 (정답 vs 예측)

사용 예
  python scripts/p4_predict.py --exp E5                                  # sources.csv 의 split=test 영상 전부
  python scripts/p4_predict.py --exp E5 --ids combo_demo --gt data/annotations/combo_demo.csv
  python scripts/p4_predict.py --exp E5 --no-video                       # 영상 없이 지표·그림만
테스트 결과로 모델을 고르면 테스트가 검증 데이터가 되어 버린다. 실험 비교는 p3 의 검증(k-fold)으로 하고,
p4 는 최종 모델과 베이스라인에만 돌린다.
"""
import sys
import csv
import json
import argparse
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import torch
from scipy.ndimage import uniform_filter1d

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from importlib import import_module  # noqa: E402
from common import (get_paths, add_data_arg, load_sources, load_annotations, read_event_csv,  # noqa: E402
                    load_sequence, load_raw_npz, compute_features, segment_windows, frame_event_info, window_label,
                    confusion_matrix, metrics_from_cm, group_accuracy, plot_confusion, save_json,
                    POSE_CONNECTIONS, CLASS_COLORS, PUNCH_CLASSES, GUARD, face_box, blur_face)

# 원본처럼 학습에 쓴 모델 코드를 p3 에서 가져온다
p3 = import_module("p3_train_mlp")


# ---------------------------------------------------------------------------
# 예측
# ---------------------------------------------------------------------------
def predict_frames(model, ckpt, seq, stride, smooth, device):
    """프레임별 확률 (T, C). 창을 만들 수 없는 프레임(짧은 구간)은 NaN."""
    L = ckpt["seq_len"]
    feats = compute_features(seq["pose"], ckpt["dataset_config"]["features"])
    seg = seq["segment"]
    T, C = len(feats), len(ckpt["labels"])
    frame_prob = np.full((T, C), np.nan)
    starts = np.array(segment_windows(seg, L, stride), dtype=int)
    if len(starts) == 0:
        return frame_prob
    X = np.stack([feats[s:s + L] for s in starts]).astype(np.float32)
    prob = p3.predict_proba(model, X, device, ckpt.get("mean"), ckpt.get("std"))
    centers = starts + L // 2
    seg_w = seg[starts]
    for k in np.unique(seg_w):
        wi = np.flatnonzero(seg_w == k)
        if smooth > 1:
            prob[wi] = uniform_filter1d(prob[wi], size=smooth, axis=0, mode="nearest")
        fi = np.flatnonzero(seg == k)
        c = centers[wi]
        pos = np.clip(np.searchsorted(c, fi), 1, len(c) - 1) if len(c) > 1 else np.zeros(len(fi), int)
        if len(c) > 1:
            left = c[pos - 1]
            right = c[pos]
            pos = np.where(np.abs(fi - left) <= np.abs(right - fi), pos - 1, pos)
        frame_prob[fi] = prob[wi[pos]]
    return frame_prob


def frame_ground_truth(times, events, label_names, video_class, label_mode, seq_len, center_frac):
    """프레임별 정답 번호 (애매하거나 모르면 -1).

    punch 모드: 프레임 f 의 정답 = f 를 가운데로 하는 창의 정답 (p2 의 창 라벨 규칙과 똑같이).
      모델은 '펀치 피크가 창 가운데 영역에 있으면 펀치'로 배웠으므로, 펀치 구간(0.3초)만 정답으로 두면
      펀치 앞뒤에서 맞게 예측한 프레임까지 틀린 것으로 세게 된다. 규칙상 애매한 프레임은 채점에서 뺀다.
    video 모드(E0): 영상 클래스 (콤비네이션이면 펀치 구간만 정답, 나머지는 모름)
    """
    in_punch, peak_label = frame_event_info(times, events)
    T = len(times)
    gt = np.full(T, -1, dtype=int)
    if label_mode == "punch":
        half = seq_len // 2
        pad_in = np.concatenate([np.full(half, "", object), in_punch, np.full(seq_len, "", object)])
        pad_pk = np.concatenate([np.full(half, "", object), peak_label, np.full(seq_len, "", object)])
        for f in range(T):
            lab = window_label(pad_in, pad_pk, f, seq_len, center_frac)   # 패딩 때문에 f 가 곧 창 시작
            if lab in label_names:
                gt[f] = label_names.index(lab)
        return gt
    for i, lab in enumerate(in_punch):
        if not lab:
            lab = video_class if video_class in label_names else ""
        if lab in label_names:
            gt[i] = label_names.index(lab)
    return gt


def predicted_runs(times, pred, label_names, min_frames=3):
    """예측 라벨이 같은 펀치로 min_frames 이상 이어지는 구간 = 펀치 한 번. [(start_t, end_t, label)]"""
    runs, i, T = [], 0, len(pred)
    while i < T:
        j = i
        while j + 1 < T and pred[j + 1] == pred[i]:
            j += 1
        if pred[i] >= 0 and label_names[pred[i]] != GUARD and j - i + 1 >= min_frames:
            runs.append((times[i], times[j], label_names[pred[i]]))
        i = j + 1
    return runs


def event_predictions(times, pred, events, label_names):
    """정답 펀치마다 구간 안 예측의 다수결 (guard 제외). 펀치로 예측한 프레임이 없으면 guard(놓침)."""
    out = []
    for ev in events:
        m = (times >= ev["start"]) & (times <= ev["end"]) & (pred >= 0)
        labs = [label_names[p] for p in pred[m] if label_names[p] != GUARD]
        out.append(Counter(labs).most_common(1)[0][0] if labs else GUARD)
    return out


# ---------------------------------------------------------------------------
# 시각화
# ---------------------------------------------------------------------------
def plot_timeline(path, vid, times, gt, pred, frame_prob, label_names, events, runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 1 / 30
    fig, ax = plt.subplots(3, 1, figsize=(14, 5.2), sharex=True,
                           gridspec_kw={"height_ratios": [1, 1, 2.2]})

    def bar_row(a, lab_idx, name):
        cols = [CLASS_COLORS.get(label_names[i], (1, 1, 1)) if i >= 0 else (1, 1, 1) for i in lab_idx]
        a.bar(times, 1, width=dt * 1.05, color=cols, align="center", linewidth=0)
        a.set_yticks([])
        a.set_ylabel(name, rotation=0, ha="right", va="center")

    bar_row(ax[0], gt, "truth")
    for ev in events:      # 실제 펀치 구간 (검은 띠). 흰색 = 규칙상 애매해 채점하지 않는 프레임
        ax[0].axvspan(ev["start"], ev["end"], ymin=0.85, ymax=1.0, color="k")
    bar_row(ax[1], pred, "prediction")
    wrong = (gt >= 0) & (pred >= 0) & (gt != pred)
    for a in ax[:2]:
        a.set_ylim(0, 1)
    ax[1].bar(times[wrong], 0.25, bottom=0.75, width=dt * 1.05, color="red", linewidth=0)

    for i, name in enumerate(label_names):
        ax[2].plot(times, frame_prob[:, i], color=CLASS_COLORS.get(name, "k"), lw=1, label=name)
    conf = np.nanmax(frame_prob, axis=1)
    ax[2].plot(times, conf, color="k", lw=0.6, ls=":", label="confidence")
    ymax = 1.05
    ax[2].bar(times[wrong], ymax, width=dt * 1.05, color="red", alpha=0.12, linewidth=0)
    ax[2].set_ylim(0, ymax)
    ax[2].set_ylabel("probability")
    ax[2].set_xlabel("video time (s)")
    ax[2].legend(loc="upper right", ncol=len(label_names) + 1, fontsize=7)
    n_true = Counter(e["label"] for e in events)
    n_pred = Counter(r[2] for r in runs)
    cnt = "  ".join(f"{c}: {n_true.get(c, 0)}/{n_pred.get(c, 0)}" for c in PUNCH_CLASSES)
    acc = np.mean(gt[(gt >= 0) & (pred >= 0)] == pred[(gt >= 0) & (pred >= 0)]) if np.any((gt >= 0) & (pred >= 0)) else float("nan")
    ax[0].set_title(f"{vid}   frame acc {acc:.2f}   punches (truth/pred) {cnt}   red = wrong")
    handles = [Patch(color=CLASS_COLORS[n], label=n) for n in label_names if n in CLASS_COLORS]
    ax[0].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _bgr(name):
    r, g, b = CLASS_COLORS.get(name, (0.8, 0.8, 0.8))
    return int(b * 255), int(g * 255), int(r * 255)


def render_overlay(out_path, video_path, raw, times, gt, pred, frame_prob, label_names, runs, max_width=960,
                   blur=False):
    """원본 영상 위에 뼈대·예측·확신도를 그린다. 영상 파일이 없으면 검은 배경에 뼈대만 그린다.
    blur 면 p1 의 얼굴 좌표(0~10)로 얼굴을 흐린다 (화면 표시만 바뀌고 예측에는 영향 없음)."""
    last_box, last_ri = None, -999
    cap = cv2.VideoCapture(str(video_path)) if video_path and Path(video_path).exists() else None
    if cap is not None and cap.isOpened():
        fps = cap.get(cv2.CAP_PROP_FPS) or raw["fps"]
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n_frames = None
    else:
        cap = None
        fps = raw["fps"]
        img = raw["image"]
        W = int(np.nanmax(img[..., 0])) + 40 if np.isfinite(img[..., 0]).any() else 640
        H = int(np.nanmax(img[..., 1])) + 40 if np.isfinite(img[..., 1]).any() else 480
        n_frames = len(raw["times"])
    scale = min(1.0, max_width / W)
    out_w, out_h = int(W * scale) // 2 * 2, int(H * scale) // 2 * 2
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 1 / 30
    run_starts = [(r[0], r[2]) for r in runs]
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = max(0.4, out_h / 720)
    idx = -1
    while True:
        if cap is not None:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if not (t > 0 or idx == 0):
                t = idx / fps
            # p1 에서 t_start 로 앞을 잘랐으면 그 전 프레임은 그리지 않고 넘김
        else:
            idx += 1
            if idx >= n_frames:
                break
            frame = np.zeros((H, W, 3), np.uint8)
            t = raw["times"][idx]
        # p1 의 t_start·t_end 밖(키포인트를 뽑지 않은 프레임)은 그리지 않음 (반 프레임 여유)
        if raw["times"].size and (t < raw["times"][0] - 0.5 / fps or t > raw["times"][-1] + 0.5 / fps):
            continue
        frame = cv2.resize(frame, (out_w, out_h)) if scale != 1.0 else frame

        # 2D 뼈대 (p1 의 이미지 좌표, 가장 가까운 프레임)
        ri = int(np.argmin(np.abs(raw["times"] - t)))
        pts = raw["image"][ri, :, :2] * scale
        if blur:
            box = face_box(pts)
            if box is not None:
                last_box, last_ri = box, ri
            elif ri - last_ri > 30:   # 1초 넘게 못 찾으면 화면 위쪽 전체를 가림 (얼굴이 드러나지 않게)
                last_box = (0, 0, out_w, out_h * 0.35)
            blur_face(frame, last_box)
        if np.isfinite(pts).all():
            for a, b in POSE_CONNECTIONS:
                cv2.line(frame, tuple(pts[a].astype(int)), tuple(pts[b].astype(int)), (0, 255, 255), 2)
            for p in pts[11:33]:
                cv2.circle(frame, tuple(p.astype(int)), 3, (0, 200, 255), -1)

        # 예측 (가장 가까운 처리 프레임. 1.5 프레임보다 멀면 = 잘라 낸 구간 → 예측 없음)
        pi = int(np.argmin(np.abs(times - t))) if len(times) else -1
        has = pi >= 0 and abs(times[pi] - t) <= 1.5 * dt and pred[pi] >= 0
        if has:
            p_lab = label_names[pred[pi]]
            g_lab = label_names[gt[pi]] if gt[pi] >= 0 else "- (edge of punch, not scored)"
            probs = frame_prob[pi]
            wrong = gt[pi] >= 0 and gt[pi] != pred[pi]
            cv2.rectangle(frame, (0, 0), (out_w, int(70 * fs)), (0, 0, 0), -1)
            cv2.putText(frame, f"PRED: {p_lab.upper()} {probs[pred[pi]]:.0%}", (10, int(30 * fs)), font,
                        1.0 * fs, _bgr(p_lab), 2, cv2.LINE_AA)
            cv2.putText(frame, f"TRUE: {g_lab}", (10, int(60 * fs)), font, 0.7 * fs, (230, 230, 230), 1, cv2.LINE_AA)
            # 클래스별 확신도 막대
            bx, bw, bh = out_w - int(260 * fs), int(150 * fs), int(16 * fs)
            for i, name in enumerate(label_names):
                y = int(90 * fs) + i * (bh + 6)
                cv2.rectangle(frame, (bx, y), (bx + bw, y + bh), (40, 40, 40), -1)
                cv2.rectangle(frame, (bx, y), (bx + int(bw * probs[i]), y + bh), _bgr(name), -1)
                cv2.putText(frame, name, (bx + bw + 6, y + bh - 3), font, 0.5 * fs, (255, 255, 255), 1, cv2.LINE_AA)
            if wrong:
                cv2.rectangle(frame, (0, 0), (out_w - 1, out_h - 1), (0, 0, 255), max(4, int(10 * fs)))
                cv2.putText(frame, "WRONG", (out_w // 2 - int(50 * fs), int(30 * fs)), font, 0.9 * fs,
                            (0, 0, 255), 2, cv2.LINE_AA)
        else:
            cv2.putText(frame, "no prediction (pose lost)", (10, int(30 * fs)), font, 0.7 * fs, (0, 0, 255), 2)
        # 펀치 횟수 (지금까지 예측한 펀치)
        cnt = Counter(lab for (s, lab) in run_starts if s <= t)
        txt = "  ".join(f"{c} {cnt.get(c, 0)}" for c in PUNCH_CLASSES)
        cv2.rectangle(frame, (0, out_h - int(30 * fs)), (out_w, out_h), (0, 0, 0), -1)
        cv2.putText(frame, f"count  {txt}   t={t:.1f}s", (10, out_h - int(9 * fs)), font, 0.55 * fs,
                    (255, 255, 255), 1, cv2.LINE_AA)
        writer.write(frame)
    writer.release()
    if cap is not None:
        cap.release()


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="테스트 영상 예측과 시각화")
    add_data_arg(ap)
    ap.add_argument("--exp", default="main", help="checkpoints/<exp>.pth 와 data/dataset/<exp> 를 씀")
    ap.add_argument("--ids", nargs="+", help="예측할 video_id (생략하면 --split 의 영상 전부)")
    ap.add_argument("--split", default="test", help="--ids 가 없을 때 예측할 split (test 또는 demo)")
    ap.add_argument("--gt", help="정답 csv (start,end,label; 초 단위). --ids 로 영상 하나만 줄 때. "
                                 "없으면 annotations/<id>.csv 또는 <id>_auto.csv")
    ap.add_argument("--stride", type=int, default=3, help="예측 창 간격 (프레임)")
    ap.add_argument("--smooth", type=int, default=5, help="확률 이동평균에 쓰는 창 개수")
    ap.add_argument("--min-punch-frames", type=int, default=3, help="펀치 한 번으로 셀 최소 연속 프레임")
    ap.add_argument("--no-video", action="store_true", help="오버레이 mp4 를 만들지 않음 (빠름)")
    ap.add_argument("--max-width", type=int, default=960)
    ap.add_argument("--blur-face", action="store_true", help="오버레이 영상에서 얼굴을 흐림 (내 테스트·데모 영상용)")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--final", action="store_true",
                    help="p3 --final 로 trainval 전체 재학습한 checkpoints/<exp>_final.pth 를 씀 (출력 폴더 이름 끝에 _final)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    paths = get_paths(args.data)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = p3.load_checkpoint(paths["checkpoints"] / f"{args.exp}{'_final' if args.final else ''}.pth", device)
    ds_cfg = ckpt["dataset_config"]
    labels = ckpt["labels"]
    out_dir = paths["results"] / args.exp / (("test" if not args.ids and args.split == "test" else "predict")
                                             + ("_final" if args.final else ""))
    out_dir.mkdir(parents=True, exist_ok=True)

    sources = load_sources(paths["sources"])
    rows = [r for r in sources if r["video_id"] in set(args.ids)] if args.ids else \
        [r for r in sources if r["split"] == args.split]
    if args.gt and len(rows) != 1:
        raise SystemExit("--gt 는 --ids 로 영상 하나를 줄 때만 쓸 수 있음")
    print(f"모델 {args.exp} ({ckpt['model']}, {ds_cfg['features']}, labels={labels}) → 영상 {len(rows)}개")

    all_gt, all_pred, all_view, all_stance = [], [], [], []
    ev_true, ev_pred = [], []
    per_video = []
    for r in rows:
        vid = r["video_id"]
        seq = load_sequence(paths, vid, ds_cfg["source"], ds_cfg.get("processed"))
        frame_prob = predict_frames(model, ckpt, seq, args.stride, args.smooth, device)
        pred = np.where(np.isfinite(frame_prob[:, 0]), np.nan_to_num(frame_prob, nan=-1).argmax(1), -1)

        default = r["class"] if r["class"] in PUNCH_CLASSES else None
        if args.gt:
            events, src = read_event_csv(args.gt, default), "gt"
        else:
            events, src = load_annotations(paths["annotations"], vid, default)
        gt = frame_ground_truth(seq["times"], events, labels, r["class"], ds_cfg["labels"],
                                ckpt["seq_len"], ds_cfg.get("center_frac", 0.5))
        runs = predicted_runs(seq["times"], pred, labels, args.min_punch_frames)
        # 펀치 단위 채점은 진짜 펀치만. 'other'(손짓·준비동작)는 창·프레임 라벨에만 쓰고 여기선 뺀다
        events = [e for e in events if e["label"] in PUNCH_CLASSES]
        ev_lab = event_predictions(seq["times"], pred, events, labels)

        m = (gt >= 0) & (pred >= 0)
        all_gt.extend(gt[m].tolist())
        all_pred.extend(pred[m].tolist())
        all_view.extend([r["view"]] * int(m.sum()))
        all_stance.extend([r["stance"]] * int(m.sum()))
        ev_true.extend(e["label"] for e in events)
        ev_pred.extend(ev_lab)

        frame_acc = float(np.mean(gt[m] == pred[m])) if m.any() else float("nan")
        ev_acc = float(np.mean([e["label"] == p for e, p in zip(events, ev_lab)])) if events else float("nan")
        n_true = Counter(e["label"] for e in events)
        n_pred = Counter(x[2] for x in runs)
        per_video.append({"video_id": vid, "class": r["class"], "person": r["person"], "view": r["view"],
                          "stance": r["stance"], "frame_acc": round(frame_acc, 3), "event_acc": round(ev_acc, 3),
                          "n_events_true": len(events), "gt_source": src,
                          **{f"true_{c}": n_true.get(c, 0) for c in PUNCH_CLASSES},
                          **{f"pred_{c}": n_pred.get(c, 0) for c in PUNCH_CLASSES}})
        print(f"  {vid:<20} frame acc {frame_acc:.3f}  punch acc {ev_acc:.3f}  "
              f"count(true/pred) " + " ".join(f"{c[:3]} {n_true.get(c, 0)}/{n_pred.get(c, 0)}" for c in PUNCH_CLASSES))

        with open(out_dir / f"{vid}_frames.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_s", "true", "pred"] + [f"p_{l}" for l in labels])
            for i in range(len(pred)):
                w.writerow([f"{seq['times'][i]:.3f}", labels[gt[i]] if gt[i] >= 0 else "",
                            labels[pred[i]] if pred[i] >= 0 else ""]
                           + [f"{v:.3f}" if np.isfinite(v) else "" for v in frame_prob[i]])
        plot_timeline(out_dir / f"{vid}_timeline.png", vid, seq["times"], gt, pred, frame_prob, labels, events, runs)
        if not args.no_video:
            raw = load_raw_npz(paths["raw"] / f"{vid}.npz")
            video_path = paths["data"] / r["file"] if r["file"] else paths["videos"] / f"{vid}.mp4"
            render_overlay(out_dir / f"{vid}_overlay.mp4", video_path, raw, seq["times"], gt, pred, frame_prob,
                           labels, runs, args.max_width, blur=args.blur_face)

    # --- 전체 지표
    result = {"exp": args.exp, "model": ckpt["model"], "features": ds_cfg["features"], "labels": labels,
              "stride": args.stride, "smooth": args.smooth, "videos": [r["video_id"] for r in rows]}
    cm_f = confusion_matrix(all_gt, all_pred, len(labels))
    result["frame"] = metrics_from_cm(cm_f, labels)
    result["frame"]["by_view"] = group_accuracy(all_gt, all_pred, all_view)
    result["frame"]["by_stance"] = group_accuracy(all_gt, all_pred, all_stance)
    plot_confusion(cm_f, labels, out_dir / "confusion_frame.png",
                   f"{args.exp} test frames (acc {result['frame']['accuracy']:.2f}, F1 {result['frame']['macro_f1']:.2f})")
    if ev_true:
        ev_labels = [GUARD] + PUNCH_CLASSES
        idx = {n: i for i, n in enumerate(ev_labels)}
        cm_e = confusion_matrix([idx.get(x, 0) for x in ev_true], [idx.get(x, 0) for x in ev_pred], len(ev_labels))
        result["event"] = metrics_from_cm(cm_e, ev_labels)
        plot_confusion(cm_e, ev_labels, out_dir / "confusion_event.png",
                       f"{args.exp} test punches (acc {result['event']['accuracy']:.2f}; guard = missed)")
    # 창 단위: p2 가 만든 X_test (검증과 같은 라벨 규칙)
    ds_dir = paths["dataset"] / ds_cfg["exp"]
    if not args.ids and args.split == "test" and (ds_dir / "X_test.npy").exists():
        Xt, yt = np.load(ds_dir / "X_test.npy"), np.load(ds_dir / "y_test.npy")
        if len(yt):
            meta_t = p3.read_meta(ds_dir / "meta_test.csv")
            mw, _, _ = p3.evaluate(model, Xt, yt, meta_t, labels, device, ckpt.get("mean"), ckpt.get("std"))
            result["window"] = mw
            plot_confusion(mw["confusion"], labels, out_dir / "confusion_window.png",
                           f"{args.exp} test windows (acc {mw['accuracy']:.2f}, F1 {mw['macro_f1']:.2f})")
    result["per_video"] = per_video
    save_json(result, out_dir / "test_metrics.json")
    if per_video:
        with open(out_dir / "per_video.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_video[0]))
            w.writeheader()
            w.writerows(per_video)

    print(f"\n프레임 단위: acc {result['frame']['accuracy']:.3f}, macro-F1 {result['frame']['macro_f1']:.3f}, "
          f"헷갈린 쌍 {result['frame']['top_confused']}")
    if "event" in result:
        print(f"펀치 단위: acc {result['event']['accuracy']:.3f} (펀치 {len(ev_true)}개)")
    if "window" in result:
        print(f"창 단위 (p2 규칙): acc {result['window']['accuracy']:.3f}, macro-F1 {result['window']['macro_f1']:.3f}")
        print(f"  view별: { {k: round(v['accuracy'], 3) for k, v in result['window']['by_view'].items()} }")
        print(f"  stance별: { {k: round(v['accuracy'], 3) for k, v in result['window']['by_stance'].items()} }")
    print(f"저장 → {out_dir}")


if __name__ == "__main__":
    main()
