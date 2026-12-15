"""실험 목록(E0, E1, …)을 차례로 실행하고 results/experiments.csv 의 결과 열을 채운다.

실험 하나 = 진단 → 바꾼 것(한 가지) → 결과 → 해석·다음 (가이드의 실험 인정 기준).
각 실험은 바로 앞 실험에서 **한 가지만** 바꾸도록 설정을 적었다.
결과 열(정확도, macro-F1, 가장 많이 헷갈린 쌍, view·stance 별 정확도)만 자동으로 채우고,
'진단', '바꾼 것', '해석·다음' 열은 결과를 보고 직접 쓰도록 비워 둔다. 다시 실행해도 직접 쓴 내용은 지우지 않는다.

비교 기준은 검증 결과(기본: 사람 단위 5-fold 평균)다. 테스트 결과로 실험을 고르면 테스트가 검증이 되어 버리므로,
--with-test 는 최종 모델과 베이스라인(E0)을 비교할 때만 쓴다.

사용 예
  python run_experiments.py                          # 전부
  python run_experiments.py --only E0 E1             # 일부만
  python run_experiments.py --data data_synthetic    # 가짜 데이터로 흐름 확인
  python run_experiments.py --only E0 E6 --with-test # 최종 비교 때 테스트까지
  python run_experiments.py --list                   # 실험 목록만 보기
"""
import sys
import csv
import json
import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
from common import get_paths  # noqa: E402

PY = sys.executable
STEPS = ["interp", "resample", "scale", "mirror", "yaw"]

# 기본 설정. 실험마다 바뀐 것만 덮어쓴다.
BASE = {"steps": [], "source": "raw", "labels": "video", "features": "raw", "model": "mlp",
        "class_weight": False, "standardize": False, "augment": False, "seq_len": 30, "stride": 15}


def exp(name, prev, change, **kw):
    cfg = dict(prev["cfg"] if prev else BASE)
    cfg.update(kw)
    return {"name": name, "change": change, "cfg": cfg, "base": prev["name"] if prev else None}


E0 = exp("E0", None, "원본 그대로: MLP, raw 99, 4클래스, 모든 창에 영상 라벨")
E1 = exp("E1", E0, "guard 클래스 + 펀치 구간 라벨 규칙 (5클래스)", labels="punch")
E2 = exp("E2", E1, "p1_2 보간·자르기 + 30fps 리샘플", source="processed", steps=["interp", "resample"])
E3 = exp("E3", E2, "크기 정규화 (몸통 길이)", steps=["interp", "resample", "scale"])
E4 = exp("E4", E3, "영상별 yaw 정렬 (한 번만 회전)", steps=["interp", "resample", "scale", "yaw"])
E5 = exp("E5", E4, "southpaw 좌우 반전", steps=STEPS)
E6 = exp("E6", E5, "어깨 회전 특징 추가 (99 → 107차원)", features="shoulder")
E7 = exp("E7", E6, "MLP → GRU", model="gru")
E8 = exp("E8", E6, "MLP → 1D-CNN", model="cnn")
E9 = exp("E9", E6, "클래스 가중치 (guard 불균형 대응)", class_weight=True)

# E0~E9 결과를 보고 추가 (2026-12-15): 가장 좋은 E8(1D-CNN)에서 남은 문제를 하나씩 (진단은 experiments.csv)
E10 = exp("E10", E8, "CNN + 클래스 가중치", class_weight=True)
E11 = exp("E11", E8, "CNN + 학습 때 데이터 증강 (회전 ±20°·크기 ±10%·잡음)", augment=True)
E12 = exp("E12", E8, "CNN 에서 yaw 정렬 빼기", steps=["interp", "resample", "scale", "mirror"])
E13 = exp("E13", E12, "yaw 없이 + 학습 때 데이터 증강", augment=True)

EXPERIMENTS = [E0, E1, E2, E3, E4, E5, E6, E7, E8, E9, E10, E11, E12, E13]
DEFAULT_RUN = None      # None = EXPERIMENTS 전부

MANUAL_COLS = ["진단", "바꾼 것", "해석·다음"]
AUTO_COLS = ["설정", "val_acc", "val_macro_f1", "cv_acc", "cv_macro_f1", "train_acc", "top_confused",
             "acc_by_view", "acc_by_stance", "recall_by_class", "n_train", "n_val"]
TEST_COLS = ["test_window_acc", "test_window_f1", "test_frame_acc", "test_frame_f1", "test_punch_acc"]
COLUMNS = ["exp", "진단", "바꾼 것"] + AUTO_COLS + ["해석·다음"] + TEST_COLS


def processed_name(steps):
    on = [s for s in STEPS if s in steps]
    return "_".join(on) if on else "none"


def run(cmd, log):
    print("  $ " + " ".join(str(c) for c in cmd[1:]))
    with open(log, "a", encoding="utf-8") as f:
        f.write("\n$ " + " ".join(str(c) for c in cmd) + "\n")
        f.flush()
        r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                           env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    if r.returncode != 0:
        raise RuntimeError(f"실패 (exit {r.returncode}). 로그: {log}")


def describe(cfg):
    parts = [f"src={cfg['source']}"]
    if cfg["source"] == "processed":
        parts.append("p1_2=" + "+".join(cfg["steps"]))
    parts += [f"labels={cfg['labels']}", f"feat={cfg['features']}", f"model={cfg['model']}"]
    if cfg["class_weight"]:
        parts.append("class_weight")
    if cfg["standardize"]:
        parts.append("standardize")
    if cfg.get("augment"):
        parts.append("augment")
    if (cfg["seq_len"], cfg["stride"]) != (30, 15):
        parts.append(f"win={cfg['seq_len']}/{cfg['stride']}")
    return " ".join(parts)


def fmt_groups(g):
    return "; ".join(f"{k} {v['accuracy']:.2f}(n={v['n']})" for k, v in g.items())


def run_experiment(e, args, paths, done_p12):
    name, cfg = e["name"], e["cfg"]
    log = paths["results"] / name / "log.txt"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(f"# {name}: {e['change']}\n# {describe(cfg)}\n", encoding="utf-8")
    print(f"\n=== {name}: {e['change']}   [{describe(cfg)}]")

    pname = processed_name(cfg["steps"])
    if cfg["source"] == "processed" and pname not in done_p12:
        if args.force_p12 or not (paths["processed"] / pname / "summary.csv").exists():
            cmd = [PY, "scripts/p1_2_post_processing.py", "--data", args.data, "--out", pname, "--no-plot"]
            cmd += [f"--no-{s}" for s in STEPS if s not in cfg["steps"]]
            run(cmd, log)
        done_p12.add(pname)

    cmd = [PY, "scripts/p2_create_dataset.py", "--data", args.data, "--exp", name, "--source", cfg["source"],
           "--labels", cfg["labels"], "--features", cfg["features"], "--seq-len", str(cfg["seq_len"]),
           "--stride", str(cfg["stride"])]
    if cfg["source"] == "processed":
        cmd += ["--processed", pname]
    run(cmd, log)

    cmd = [PY, "scripts/p3_train_mlp.py", "--data", args.data, "--exp", name, "--model", cfg["model"], "--quiet"]
    if not args.no_cv:
        cmd.append("--cv")
    if cfg["class_weight"]:
        cmd.append("--class-weight")
    if cfg["standardize"]:
        cmd.append("--standardize")
    if cfg.get("augment"):
        cmd.append("--augment")
    run(cmd, log)

    if args.with_test:
        run([PY, "scripts/p4_predict.py", "--data", args.data, "--exp", name, "--no-video"], log)
    return make_row(e, args, paths)


def make_row(e, args, paths):
    """results/<exp>/metrics.json → 결과 표 한 줄."""
    name, cfg = e["name"], e["cfg"]
    with open(paths["results"] / name / "metrics.json", encoding="utf-8") as f:
        m = json.load(f)
    v = m["val"]
    src = m["cv"]["pooled"] if "cv" in m else v      # 조건별·헷갈린 쌍은 k-fold 전체 예측으로 (표본이 더 많음)
    row = {"exp": name, "바꾼 것": e["change"], "설정": describe(cfg),
           "val_acc": f"{v['accuracy']:.3f}", "val_macro_f1": f"{v['macro_f1']:.3f}",
           # k-fold 가 있으면 fold 마지막 epoch 의 학습 정확도 평균 (검증 정확도와 같은 기준 → 일반화 격차를 봄)
           "train_acc": f"{sum(f['train_acc'] for f in m['cv']['folds']) / len(m['cv']['folds']):.3f}" if "cv" in m
                        else f"{m['final_train_acc']:.3f}",
           "top_confused": src["top_confused"], "acc_by_view": fmt_groups(src["by_view"]),
           "acc_by_stance": fmt_groups(src["by_stance"]),
           "recall_by_class": "; ".join(f"{k} {p['recall']:.2f}" for k, p in src["per_class"].items()),
           "n_train": m["n_train"], "n_val": m["n_val"]}
    if "cv" in m:
        c = m["cv"]
        row["cv_acc"] = f"{c['acc_mean']:.3f}±{c['acc_std']:.3f}"
        row["cv_macro_f1"] = f"{c['f1_mean']:.3f}±{c['f1_std']:.3f}"
    if args.with_test:
        with open(paths["results"] / name / "test" / "test_metrics.json", encoding="utf-8") as f:
            t = json.load(f)
        if "window" in t:
            row["test_window_acc"] = f"{t['window']['accuracy']:.3f}"
            row["test_window_f1"] = f"{t['window']['macro_f1']:.3f}"
        row["test_frame_acc"] = f"{t['frame']['accuracy']:.3f}"
        row["test_frame_f1"] = f"{t['frame']['macro_f1']:.3f}"
        if "event" in t:
            row["test_punch_acc"] = f"{t['event']['accuracy']:.3f}"
    print(f"  → val acc {row['val_acc']}, F1 {row['val_macro_f1']}"
          + (f", CV acc {row.get('cv_acc')}, F1 {row.get('cv_macro_f1')}" if "cv" in m else "")
          + f", 헷갈린 쌍 {row['top_confused']}")
    return row


def merge_csv(path, new_rows):
    """직접 쓴 열(진단·바꾼 것·해석·다음)은 지우지 않고 자동 열만 갱신."""
    rows = {}
    if path.exists():
        with open(path, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                rows[r["exp"]] = r
    for r in new_rows:
        old = rows.get(r["exp"], {})
        merged = {c: old.get(c, "") for c in COLUMNS}
        for k, v in r.items():
            if k in MANUAL_COLS and old.get(k):      # 직접 쓴 내용 우선
                continue
            merged[k] = v
        rows[r["exp"]] = merged
    order = [e["name"] for e in EXPERIMENTS]
    keys = sorted(rows, key=lambda k: (order.index(k) if k in order else 99, k))
    with open(path, "w", encoding="utf-8-sig", newline="") as f:      # utf-8-sig: 엑셀에서 한글이 안 깨지게
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for k in keys:
            w.writerow(rows[k])


def main():
    sys.stdout.reconfigure(line_buffering=True)      # 파이프·리디렉션 중에도 진행 상황이 바로 보이게
    ap = argparse.ArgumentParser(description="실험 일괄 실행")
    ap.add_argument("--data", default="data")
    ap.add_argument("--only", nargs="+", help="실행할 실험 이름")
    ap.add_argument("--no-cv", action="store_true", help="k-fold 생략 (빠르게 확인할 때)")
    ap.add_argument("--with-test", action="store_true", help="p4 로 테스트 지표도 계산 (최종 비교 때만)")
    ap.add_argument("--force-p12", action="store_true", help="p1_2 결과가 있어도 다시 처리")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--table-only", action="store_true",
                    help="학습하지 않고 results/<exp>/metrics.json 으로 결과 표만 다시 만듦 (여러 실험을 따로 돌린 뒤)")
    args = ap.parse_args()

    if args.list:
        for e in EXPERIMENTS:
            print(f"{e['name']:<4} {e['change']:<40} {describe(e['cfg'])}")
        return

    paths = get_paths(args.data)
    names = args.only or DEFAULT_RUN or [e["name"] for e in EXPERIMENTS]
    todo = [e for e in EXPERIMENTS if e["name"] in names]
    unknown = set(names) - {e["name"] for e in EXPERIMENTS}
    if unknown:
        raise SystemExit(f"없는 실험: {sorted(unknown)}  (--list 로 확인)")

    done_p12, rows = set(), []
    out_csv = paths["results"] / "experiments.csv"
    if args.table_only:
        for e in todo:
            if (paths["results"] / e["name"] / "metrics.json").exists():
                rows.append(make_row(e, args, paths))
        merge_csv(out_csv, rows)
        print(f"\n결과 표 → {out_csv}")
        return
    for e in todo:
        try:
            rows.append(run_experiment(e, args, paths, done_p12))
        except RuntimeError as err:
            print(f"  !! {e['name']} {err}")
            continue
        merge_csv(out_csv, rows)       # 하나 끝날 때마다 저장 (중간에 멈춰도 결과가 남게)
    print(f"\n결과 표 → {out_csv}")


if __name__ == "__main__":
    main()
