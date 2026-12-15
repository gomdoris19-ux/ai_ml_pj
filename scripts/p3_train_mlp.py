"""p3: 모델 학습과 검증 평가.

원본에서 그대로 둔 것
  - ActionMLP 구조 (Flatten → 128 → 64 → num_classes). num_classes 만 클래스 수에 맞춘다.
    input_size 는 창 길이 × 특징 차원 (raw 특징이면 원본과 같은 30×99).
  - BATCH_SIZE=16, EPOCHS=30, LEARNING_RATE=0.001, Adam, CrossEntropyLoss, seed 42
  - 검증 정확도가 가장 높은 epoch 의 가중치를 저장
더한 것
  - 시계열 모델 2개 (--model cnn | gru). 펀치가 창 안 어디에 있든 같은 특징을 잡도록
    (MLP 는 펀치 시점이 창 안에서 밀리면 다른 입력으로 본다)
  - --cv: 사람 단위 k-fold (p2 의 fold 열). 검증 사람이 적어 분할 하나의 결과가 흔들리므로 평균±표준편차로 비교
          fold 마다 epoch 는 고정(마지막)으로 쓴다. 검증 fold 로 최고 epoch 를 고르면 CV 점수가 부풀려지기 때문
  - --final: trainval 전체로 다시 학습한 최종 모델 checkpoints/<exp>_final.pth (테스트 평가는 이 모델로)
  - --class-weight: guard 창이 많아 펀치 recall 이 낮을 때 쓰는 클래스 가중치 (실험용, 기본 꺼짐)
  - --standardize: 학습 데이터 평균·표준편차로 특징 표준화 (실험용, 기본 꺼짐)
  - --augment: 학습 때 무작위 회전(±20°)·크기(±10%)·좌표 잡음 증강 (실험용, 기본 꺼짐. --standardize 와 함께 쓰지 않음)
  - 출력: results/<exp>/metrics.json, confusion_matrix.png, learning_curve.png, val_predictions.csv
          checkpoints/<exp>.pth (모델 이름·입력 크기·라벨·표준화 값을 함께 저장해 p4 가 그대로 불러옴)

사용 예
  python scripts/p3_train_mlp.py --exp E0
  python scripts/p3_train_mlp.py --exp E7 --model gru --cv
"""
import sys
import csv
import json
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from common import (get_paths, add_data_arg, confusion_matrix, metrics_from_cm, group_accuracy,  # noqa: E402
                    plot_confusion, save_json)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001


# ---------------------------------------------------------------------------
# 모델
# ---------------------------------------------------------------------------
class ActionMLP(nn.Module):
    """원본 베이스라인 그대로 (num_classes 만 바꿔서 씀)."""

    def __init__(self, input_size=30 * 99, num_classes=2):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


class ActionCNN1D(nn.Module):
    """시간축 1D 합성곱. 커널(5프레임≈0.17초)이 창 전체를 훑고 global max pooling 으로
    '창 안 어딘가에 펀치 모양이 있는가'를 본다 → 펀치 시점이 창 안에서 밀려도 같은 출력."""

    def __init__(self, feat_dim=99, num_classes=5, hidden=64, dropout=0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(feat_dim, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, x):                 # x: (B, T, D)
        h = self.conv(x.transpose(1, 2))  # (B, H, T)
        return self.head(h.amax(dim=2))


class ActionGRU(nn.Module):
    """양방향 GRU. 프레임 순서(뻗고 → 돌아옴, 내려갔다 → 올라감)를 차례로 읽는다."""

    def __init__(self, feat_dim=99, num_classes=5, hidden=64, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(feat_dim, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, num_classes))

    def forward(self, x):
        out, _ = self.gru(x)              # (B, T, 2H)
        return self.head(out.amax(dim=1))


MODELS = ["mlp", "cnn", "gru"]


def build_model(name, seq_len, feat_dim, num_classes):
    if name == "mlp":
        return ActionMLP(input_size=seq_len * feat_dim, num_classes=num_classes)
    if name == "cnn":
        return ActionCNN1D(feat_dim=feat_dim, num_classes=num_classes)
    if name == "gru":
        return ActionGRU(feat_dim=feat_dim, num_classes=num_classes)
    raise ValueError(name)


def load_checkpoint(path, device="cpu"):
    """p4 에서 쓰는 체크포인트 읽기. (model, ckpt dict) 를 돌려준다."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model"], ckpt["seq_len"], ckpt["feat_dim"], len(ckpt["labels"])).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


# ---------------------------------------------------------------------------
# 학습
# ---------------------------------------------------------------------------
def standardize_stats(X):
    flat = X.reshape(-1, X.shape[-1])
    mean = flat.mean(0)
    std = flat.std(0)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def predict_proba(model, X, device, mean=None, std=None, batch=256):
    if mean is not None:
        X = (X - mean) / std
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.tensor(X[i:i + batch], dtype=torch.float32, device=device)
            out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0))


def augment_batch(X, rot_deg=20.0, scale=0.1, noise=0.01):
    """학습 때만 쓰는 데이터 증강 (--augment). 창마다 무작위로
      - 세로축(y) 둘레 회전 ±rot_deg°: yaw 정렬 뒤에도 남는 카메라 각도·몸 방향 차이
      - 크기 ×(1±scale): 몸통 길이로 정규화한 뒤에도 남는 팔·다리 비율 차이
      - 좌표 잡음 N(0, noise): MediaPipe 깊이(z) 떨림
    좌표 99차원(33관절 × xyz, 골반 중심 원점)에만 적용. 어깨 특징(107차원) 중 회전으로 바뀌는 것은
    '정면에서 보이는 어깨 폭' 하나라 다시 계산한다 (비틀림·팔꿈치 각·손목 높이·속도는 회전·크기에 불변)."""
    B, T, D = X.shape
    P = X[..., :99].reshape(B, T, 33, 3)
    th = (torch.rand(B, device=X.device) * 2 - 1) * np.deg2rad(rot_deg)
    c, s_ = torch.cos(th)[:, None, None], torch.sin(th)[:, None, None]
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    P2 = torch.stack([c * x + s_ * z, y, -s_ * x + c * z], dim=-1)
    P2 = P2 * (1 + (torch.rand(B, device=X.device) * 2 - 1) * scale)[:, None, None, None]
    P2 = P2 + torch.randn_like(P2) * noise
    out = X.clone()
    out[..., :99] = P2.reshape(B, T, 99)
    if D == 107:
        sh = P2[:, :, 11] - P2[:, :, 12]
        out[..., 100] = sh[..., 0].abs() / (sh.norm(dim=-1) + 1e-6)
    return out


def train_one(X_train, y_train, X_val, y_val, args, n_classes, device, log_prefix="", select="best"):
    """원본 p3 학습 루프 + 기록. 반환: (model, history, 쓴 epoch, mean, std)

    select="best": 원본처럼 검증 정확도가 가장 높은 epoch 의 가중치 (기본 분할 학습, p4 용 모델)
    select="last": 마지막 epoch 의 가중치. k-fold 에서 쓴다 — 점수를 매길 검증 fold 로 epoch 까지 고르면
                   그 fold 를 학습 결정에 한 번 쓴 셈이라 CV 점수가 실제보다 높게 나온다.
    X_val 이 None 이면 검증 없이 학습만 한다 (trainval 전체 재학습)."""
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    mean = std = None
    if X_val is None:
        X_val, y_val = X_train[:0], y_train[:0]
    if args.standardize and args.augment:
        raise SystemExit('--augment 는 좌표 단위에서 증강하므로 --standardize 와 함께 쓰지 않는다')
    if args.standardize:
        mean, std = standardize_stats(X_train)
        X_train = (X_train - mean) / std
        X_val = (X_val - mean) / std

    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long))
    g = torch.Generator()
    g.manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=args.batch)

    model = build_model(args.model, X_train.shape[1], X_train.shape[2], n_classes).to(device)
    weight = None
    if args.class_weight:
        cnt = np.bincount(y_train, minlength=n_classes).astype(float)
        w = cnt.sum() / (n_classes * np.maximum(cnt, 1))      # 적은 클래스일수록 큰 가중치 (sklearn 'balanced' 와 같은 식)
        weight = torch.tensor(w, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc, best_state, best_epoch = -1.0, None, -1
    for epoch in range(args.epochs):
        model.train()
        tl, tc = 0.0, 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            if args.augment:
                X = augment_batch(X)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tl += loss.item() * len(y)
            tc += (logits.argmax(1) == y).sum().item()
        model.eval()
        vl, vc = 0.0, 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                logits = model(X)
                vl += criterion(logits, y).item() * len(y)
                vc += (logits.argmax(1) == y).sum().item()
        tl /= len(train_ds)
        vl /= max(len(val_ds), 1)
        ta = tc / len(train_ds)
        va = vc / max(len(val_ds), 1)
        for k, v in zip(hist, [tl, ta, vl, va]):
            hist[k].append(v)
        if not args.quiet:
            print(f"{log_prefix}Epoch {epoch + 1:02d}/{args.epochs} | Train Loss: {tl:.4f} | Train Acc: {ta:.3f} | "
                  f"Val Loss: {vl:.4f} | Val Acc: {va:.3f}")
        if select == "best" and len(val_ds) and va > best_val_acc:
            best_val_acc, best_epoch = va, epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = args.epochs
    return model, hist, best_epoch, mean, std


def evaluate(model, X, y, meta, labels, device, mean, std):
    prob = predict_proba(model, X, device, mean, std)
    pred = prob.argmax(1)
    cm = confusion_matrix(y, pred, len(labels))
    m = metrics_from_cm(cm, labels)
    m["by_view"] = group_accuracy(y, pred, [r["view"] for r in meta])
    m["by_stance"] = group_accuracy(y, pred, [r["stance"] for r in meta])
    m["by_video"] = group_accuracy(y, pred, [r["video_id"] for r in meta])
    return m, prob, pred


def plot_curves(hist, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = np.arange(1, len(hist["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(ep, hist["train_loss"], label="train")
    ax[0].plot(ep, hist["val_loss"], label="val")
    ax[0].set_title("loss")
    ax[1].plot(ep, hist["train_acc"], label="train")
    ax[1].plot(ep, hist["val_acc"], label="val")
    ax[1].set_title("accuracy")
    for a in ax:
        a.set_xlabel("epoch")
        a.legend()
        a.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def read_meta(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_predictions(path, meta, y, pred, prob, labels):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "person", "view", "stance", "start", "end", "start_s", "end_s", "true", "pred",
                    "correct"] + [f"p_{l}" for l in labels])
        for m, t, p, pr in zip(meta, y, pred, prob):
            w.writerow([m["video_id"], m["person"], m["view"], m["stance"], m["start"], m["end"], m["start_s"],
                        m["end_s"], labels[t], labels[p], int(t == p)] + [f"{v:.3f}" for v in pr])


def main(argv=None):
    ap = argparse.ArgumentParser(description="모델 학습")
    add_data_arg(ap)
    ap.add_argument("--exp", default="main", help="실험 이름 (data/dataset/<exp> 를 읽고 results/<exp> 에 씀)")
    ap.add_argument("--dataset", help="데이터셋 이름 (생략하면 --exp 와 같음)")
    ap.add_argument("--model", choices=MODELS, default="mlp")
    ap.add_argument("--features", help="확인용: p2 에서 만든 특징과 다르면 오류 (특징은 p2 에서 정함)")
    ap.add_argument("--cv", action="store_true", help="사람 단위 k-fold 교차검증도 실행")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    ap.add_argument("--class-weight", action="store_true")
    ap.add_argument("--augment", action="store_true", help="학습 때 무작위 회전·크기·잡음 증강 (augment_batch)")
    ap.add_argument("--standardize", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quiet", action="store_true", help="epoch 별 출력 생략")
    ap.add_argument("--final", action="store_true",
                    help="trainval 전체로 다시 학습해 checkpoints/<exp>_final.pth 저장 (테스트 평가용 최종 모델)")
    ap.add_argument("--threads", type=int, default=1,
                    help="CPU 스레드 수. 모델·배치가 작아 1 이 가장 빠름 (6 스레드는 동기화 비용으로 약 3배 느렸음)")
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)

    paths = get_paths(args.data)
    ds_dir = paths["dataset"] / (args.dataset or args.exp)
    with open(ds_dir / "config.json", encoding="utf-8") as f:
        ds_cfg = json.load(f)
    if args.features and args.features != ds_cfg["features"]:
        raise SystemExit(f"--features {args.features} 인데 데이터셋은 {ds_cfg['features']} → p2 를 다시 실행")
    labels = ds_cfg["label_names"]
    res_dir = paths["results"] / args.exp
    res_dir.mkdir(parents=True, exist_ok=True)
    paths["checkpoints"].mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    X_train, y_train = np.load(ds_dir / "X_train.npy"), np.load(ds_dir / "y_train.npy")
    X_val, y_val = np.load(ds_dir / "X_val.npy"), np.load(ds_dir / "y_val.npy")
    meta_val = read_meta(ds_dir / "meta_val.csv")
    print(f"X_train {X_train.shape}, X_val {X_val.shape}, model={args.model}, classes={labels}")

    # --- 기본 분할 학습 (p4 가 쓰는 모델)
    model, hist, best_epoch, mean, std = train_one(X_train, y_train, X_val, y_val, args, len(labels), device)
    val_m, prob, pred = evaluate(model, X_val, y_val, meta_val, labels, device, mean, std)
    print(f"\nBest epoch {best_epoch}: val acc {val_m['accuracy']:.3f}, macro-F1 {val_m['macro_f1']:.3f}, "
          f"가장 많이 헷갈린 쌍: {val_m['top_confused']}")

    ckpt_path = paths["checkpoints"] / f"{args.exp}.pth"
    torch.save({"state_dict": model.state_dict(), "model": args.model, "seq_len": X_train.shape[1],
                "feat_dim": X_train.shape[2], "labels": labels, "mean": mean, "std": std,
                "dataset_config": ds_cfg, "train_args": vars(args), "best_epoch": best_epoch}, ckpt_path)
    plot_confusion(val_m["confusion"], labels, res_dir / "confusion_matrix.png",
                   f"{args.exp} val (acc {val_m['accuracy']:.2f}, F1 {val_m['macro_f1']:.2f})")
    plot_curves(hist, res_dir / "learning_curve.png", f"{args.exp} ({args.model}, {ds_cfg['features']})")
    write_predictions(res_dir / "val_predictions.csv", meta_val, y_val, pred, prob, labels)

    n_params = sum(p.numel() for p in model.parameters())
    metrics = {"exp": args.exp, "model": args.model, "n_params": n_params, "dataset": ds_cfg,
               "train_args": vars(args), "input_shape": list(X_train.shape[1:]),
               "n_train": int(len(y_train)), "n_val": int(len(y_val)),
               "class_counts_train": {l: int((y_train == i).sum()) for i, l in enumerate(labels)},
               "best_epoch": best_epoch, "final_train_acc": hist["train_acc"][best_epoch - 1],
               "val": val_m, "history": hist}

    # --- 사람 단위 k-fold
    if args.cv:
        Xtv, ytv = np.load(ds_dir / "X_trainval.npy"), np.load(ds_dir / "y_trainval.npy")
        meta_tv = read_meta(ds_dir / "meta_trainval.csv")
        folds = np.array([int(m["fold"]) for m in meta_tv])
        k = ds_cfg["folds"]
        fold_ms, all_true, all_pred, all_meta, all_prob = [], [], [], [], []
        for f in range(k):
            tr, va = folds != f, folds == f
            if va.sum() == 0:
                continue
            mf, h, be, mu, sd = train_one(Xtv[tr], ytv[tr], Xtv[va], ytv[va], args, len(labels), device,
                                          select="last")
            mv = [meta_tv[i] for i in np.flatnonzero(va)]
            m, pr, pd_ = evaluate(mf, Xtv[va], ytv[va], mv, labels, device, mu, sd)
            fold_ms.append({"fold": f, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "n_val": int(va.sum()),
                            "best_epoch": be, "train_acc": h["train_acc"][be - 1],
                            "val_acc_best_epoch": float(max(h["val_acc"])),      # 참고용 (epoch 를 fold 로 골랐다면)
                            "persons": sorted({r["person"] for r in mv})})
            all_true.extend(ytv[va].tolist())
            all_pred.extend(pd_.tolist())
            all_prob.extend(pr.tolist())
            all_meta.extend(mv)
            print(f"  fold {f}: acc {m['accuracy']:.3f}, macro-F1 {m['macro_f1']:.3f} (n={int(va.sum())}, "
                  f"epoch {be}, 참고: fold 로 고른 최고 epoch acc {max(h['val_acc']):.3f})")
        cm = confusion_matrix(all_true, all_pred, len(labels))
        pooled = metrics_from_cm(cm, labels)
        pooled["by_view"] = group_accuracy(all_true, all_pred, [r["view"] for r in all_meta])
        pooled["by_stance"] = group_accuracy(all_true, all_pred, [r["stance"] for r in all_meta])
        accs = [m["accuracy"] for m in fold_ms]
        f1s = [m["macro_f1"] for m in fold_ms]
        metrics["cv"] = {"k": len(fold_ms), "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
                         "f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s)), "folds": fold_ms,
                         "pooled": pooled}
        plot_confusion(cm, labels, res_dir / "confusion_matrix_cv.png",
                       f"{args.exp} {len(fold_ms)}-fold pooled (acc {pooled['accuracy']:.2f}, F1 {pooled['macro_f1']:.2f})")
        write_predictions(res_dir / "cv_predictions.csv", all_meta, all_true, all_pred, np.array(all_prob), labels)
        print(f"CV: acc {np.mean(accs):.3f}±{np.std(accs):.3f}, macro-F1 {np.mean(f1s):.3f}±{np.std(f1s):.3f}, "
              f"가장 많이 헷갈린 쌍: {pooled['top_confused']}")

    # --- trainval 전체로 다시 학습 (테스트 평가용 최종 모델). 검증 데이터가 없으므로 epoch 는 고정 (--epochs 의 마지막)
    if args.final:
        Xtv, ytv = np.load(ds_dir / "X_trainval.npy"), np.load(ds_dir / "y_trainval.npy")
        mf, h, be, mu, sd = train_one(Xtv, ytv, None, None, args, len(labels), device, select="last")
        fpath = paths["checkpoints"] / f"{args.exp}_final.pth"
        torch.save({"state_dict": mf.state_dict(), "model": args.model, "seq_len": Xtv.shape[1],
                    "feat_dim": Xtv.shape[2], "labels": labels, "mean": mu, "std": sd,
                    "dataset_config": ds_cfg, "train_args": vars(args), "best_epoch": be,
                    "trained_on": "trainval"}, fpath)
        metrics["final"] = {"n_trainval": int(len(ytv)), "epochs": be, "train_acc": h["train_acc"][-1],
                            "checkpoint": str(fpath.relative_to(ROOT)).replace("\\", "/")}
        print(f"trainval 전체 재학습 ({len(ytv)}창, {be} epoch, train acc {h['train_acc'][-1]:.3f}) → {fpath}")

    # --cv 없이 --final 만 다시 돌렸으면 전에 계산한 k-fold 결과를 지우지 않고 넘겨받는다 (같은 데이터셋일 때만)
    old_path = res_dir / "metrics.json"
    if not args.cv and old_path.exists():
        with open(old_path, encoding="utf-8") as f:
            old = json.load(f)
        if "cv" in old and old.get("dataset") == ds_cfg:
            metrics["cv"] = old["cv"]
    save_json(metrics, res_dir / "metrics.json")
    print(f"\n저장: {res_dir / 'metrics.json'}, {ckpt_path}")
    return metrics


if __name__ == "__main__":
    main()
