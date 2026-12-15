"""보고서에 넣을 수치를 한 파일(report/stats.json)로 모은다. 프로젝트 .venv 로 실행.

  python report/make_stats.py --final E6

보고서 빌드(report/build_report.py)는 이 파일만 읽는다 → 수치를 손으로 옮겨 적다 틀리는 일을 막는다.
"""
import sys
import csv
import json
import argparse
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PUNCH = ["jab", "cross", "hook", "uppercut"]


def dataset_stats():
    rows = [r for r in csv.DictReader(open(ROOT / "data/sources.csv", encoding="utf-8-sig"))
            if not r["video_id"].startswith("#") and r["split"] == "trainval"]
    yt = lambda u: u.split("v=")[-1]   # noqa: E731
    punches = {c: Counter() for c in PUNCH}       # c -> {1차, 2차}
    vids, persons = defaultdict(set), defaultdict(set)
    for r in rows:
        rnd = "2차" if r["video_id"].startswith("mixed_yt") and int(r["video_id"][8:]) >= 47 else "1차"
        ann = ROOT / "data/annotations" / (f"{r['video_id']}.csv" if r["class"] == "mixed" else f"{r['video_id']}_auto.csv")
        for a in csv.DictReader(open(ann, encoding="utf-8")):
            lab = a["label"]
            if r["class"] != "mixed" and lab != r["class"]:
                continue
            if lab in PUNCH:
                punches[lab][rnd] += 1
                vids[lab].add(yt(r["url"]))
                persons[lab].add(r["person"])
    return {
        "n_segments": len(rows), "n_videos": len({yt(r["url"]) for r in rows}),
        "n_persons": len({r["person"] for r in rows}),
        "view": dict(Counter(r["view"] for r in rows)), "stance": dict(Counter(r["stance"] for r in rows)),
        "place": dict(Counter(r["place"] for r in rows)),
        "southpaw_persons": sorted({r["person"] for r in rows if r["stance"] == "southpaw"}),
        "per_class": {c: {"punch_r1": punches[c]["1차"], "punch_r2": punches[c]["2차"],
                          "punches": sum(punches[c].values()), "videos": len(vids[c]), "persons": len(persons[c])}
                      for c in PUNCH},
    }


def windows(exp):
    d = ROOT / "data/dataset" / exp
    cfg = json.load(open(d / "config.json", encoding="utf-8"))
    y = np.concatenate([np.load(d / "y_train.npy"), np.load(d / "y_val.npy")])
    names = cfg["label_names"]
    return {names[i]: int((y == i).sum()) for i in range(len(names))} | {"_total": int(len(y))}


def model_layers(model, shape, n_cls):
    T, D = (shape or [30, 99])[-2:]
    if model == "cnn":
        return "1D-CNN (합성곱 2층 + max pool)", [
            ("Conv1d k=5", f"{D}→64 채널\nBatchNorm·ReLU"), ("Conv1d k=5", "64→64 채널\nBatchNorm·ReLU"),
            ("Global max pool", "시간축 30→1\n펀치 위치에 무관"), ("Dropout 0.3", "→ Linear 64→" + str(n_cls)),
            ("Softmax", f"{n_cls}클래스 확률")]
    if model == "gru":
        return "양방향 GRU (hidden 64) + max pool", [
            ("BiGRU", f"{D}→2×64"), ("Max pool", "시간축"), ("Dropout 0.3", f"Linear 128→{n_cls}"), ("Softmax", f"{n_cls}클래스")]
    return "ActionMLP (원본)", [
        ("Flatten", f"{T}×{D}={T * D}"), ("Linear·ReLU", f"{T * D}→128"), ("Linear·ReLU", "128→64"),
        ("Linear", f"64→{n_cls}"), ("Softmax", f"{n_cls}클래스")]


def exp_stats():
    sys.path.insert(0, str(ROOT))
    import run_experiments as RE
    base = {e["name"]: e["base"] for e in RE.EXPERIMENTS}
    out = {}
    for r in csv.DictReader(open(ROOT / "results/experiments.csv", encoding="utf-8-sig")):
        e = r["exp"]
        mp = ROOT / "results" / e / "metrics.json"
        if not mp.exists():
            continue
        m = json.load(open(mp, encoding="utf-8"))
        cv = m.get("cv", {})
        pooled = cv.get("pooled", {})
        out[e] = {
            "change": r["바꾼 것"], "setting": r["설정"], "compare_to": base.get(e),
            "diag": r.get("진단", ""), "interp": r.get("해석·다음", ""),
            "cv_f1": cv.get("f1_mean"), "cv_f1_std": cv.get("f1_std"),
            "cv_acc": cv.get("acc_mean"), "cv_acc_std": cv.get("acc_std"),
            "fold_f1": [f["macro_f1"] for f in cv.get("folds", [])],
            "fold_detail": [{"fold": f["fold"], "n_persons": len(f["persons"]), "persons": f["persons"],
                             "best": f.get("val_acc_best_epoch"), "last": f["accuracy"], "f1": f["macro_f1"]}
                            for f in cv.get("folds", [])],
            "recall": {k: v["recall"] for k, v in pooled.get("per_class", {}).items()},
            "f1": {k: v.get("f1") for k, v in pooled.get("per_class", {}).items()},
            "by_view": {k: v["accuracy"] for k, v in pooled.get("by_view", {}).items()},
            "by_stance": {k: v["accuracy"] for k, v in pooled.get("by_stance", {}).items()},
            "top_confused": pooled.get("top_confused"),
            "train_acc": m.get("final_train_acc"), "n_params": m.get("n_params"),
            "model": m.get("model"), "input_shape": m.get("input_shape"), "train_args": m.get("train_args"),
            "model_desc": model_layers(m.get("model"), m.get("input_shape"), len(pooled.get("per_class", {})) or 5)[0],
            "layers": model_layers(m.get("model"), m.get("input_shape"), len(pooled.get("per_class", {})) or 5)[1],
            "windows": windows(e) if (ROOT / "data/dataset" / e / "y_train.npy").exists() else None,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", required=True, help="최종 모델 실험 이름")
    a = ap.parse_args()
    s = {"final": a.final, "dataset": dataset_stats(), "exps": exp_stats()}
    fa = ROOT / "results/failure_analysis/summary.json"
    if fa.exists():
        s["failure_summary"] = json.load(open(fa, encoding="utf-8"))
    out = ROOT / "report/stats.json"
    json.dump(s, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(s["dataset"], ensure_ascii=False, indent=1))
    for e, v in s["exps"].items():
        print(e, f"CV F1 {v['cv_f1']:.3f}±{v['cv_f1_std']:.3f}" if v["cv_f1"] is not None else "-", v["windows"])
    print("→", out)


if __name__ == "__main__":
    main()
