"""내가 찍은 테스트(R1~R4)·데모(R5) 영상을 명령 두 번으로 처리해 최종 모델과 베이스라인(E0)을 평가한다.

촬영 → data/videos/ 에 파일 넣기(docs/촬영목록.md 의 파일 이름) 까지 한 뒤:

  1) prep  : 손뼉으로 클립 경계 찾기 → sources.csv 채우기 → p1 → p1_2(모델마다 필요한 전처리) → 라벨 초안·확인 그림
       python tools/run_test_demo.py prep --date 2026-12-20
     끝나면 확인할 그림 목록을 보여 준다:
       data/annotations/plots/<클립>_punches.jpg   테스트 클립의 자동 검출 펀치 (클립 클래스로 라벨)
       data/annotations/plots/combo_demo_punches.jpg  데모의 순서표 정렬 결과
       results/screening/frames/<녹화>_claps.jpg    손뼉 위치
     틀린 것만 고친다:
       python tools/make_punch_labels.py --set jab_me_s1_front 3=skip      # 펀치가 아닌 검출(손짓 등)
       python tools/make_punch_labels.py --set combo_demo 12=hook          # 데모 라벨 수정
       python tools/find_clips.py videos/R1_s1_home_front.mp4 --claps 41.2 83.0 130.5 178.9 --write --date ...  # 손뼉을 잘못 찾았을 때 (그 뒤 prep 다시)

  2) eval  : 라벨 확정 → p2(테스트 창) → p4 --final (최종 모델, E0) → 요약표
       python tools/run_test_demo.py eval --exps E6 E0
     결과: results/test_summary.md (보고서에 옮길 표), results/<exp>/test_final/, results/<exp>/predict_final/ (데모 오버레이 mp4)

--exps 의 첫 번째가 최종 모델이다. 생략하면 results/final_model.txt 에 적힌 모델 + E0.
모델은 p3 --final 로 trainval 전체에서 다시 학습한 checkpoints/<exp>_final.pth 를 쓴다.
"""
import sys
import csv
import json
import argparse
import subprocess
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from common import get_paths, load_sources  # noqa: E402

PY = sys.executable
STEPS = ["interp", "resample", "scale", "mirror", "yaw"]
FULL = "interp_resample_scale_mirror_yaw"   # 펀치 자동 검출(_auto.csv)은 이 전처리 결과로 만든다


def run(cmd, check=True):
    print("\n$ " + " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=ROOT, env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    if check and r.returncode != 0:
        raise SystemExit(f"실패 (exit {r.returncode}): {' '.join(str(c) for c in cmd)}")
    return r.returncode


def all_rows(paths):
    """sources.csv 의 쓰는 줄 중 키포인트(p1 결과)가 있는 것 = p1_2 가 처리하는 영상."""
    return [r for r in load_sources(paths["sources"]) if (paths["raw"] / f"{r['video_id']}.npz").exists()]


def my_rows(paths, include_commented=False):
    """sources.csv 의 test·demo 줄. include_commented 면 # 으로 막힌 줄도 (find_clips 가 채우기 전)."""
    rows = []
    with open(paths["sources"], encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            vid = r["video_id"]
            if vid.startswith("#"):
                if not include_commented:
                    continue
                vid = vid.lstrip("#")
            if r["split"] in ("test", "demo") and "_r0" not in vid:
                rows.append({**r, "video_id": vid})
    return rows


def default_exps(paths):
    f = paths["results"] / "final_model.txt"
    if f.exists():
        name = f.read_text(encoding="utf-8").split()[0]
        return [name, "E0"] if name != "E0" else ["E0"]
    raise SystemExit("--exps 를 주거나 results/final_model.txt 에 최종 모델 이름을 적을 것")


def ckpt_config(paths, exp):
    p = paths["checkpoints"] / f"{exp}_final.pth"
    if not p.exists():
        raise SystemExit(f"{p} 없음 → python scripts/p3_train_mlp.py --exp {exp} --final ... 먼저")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    return ck["dataset_config"]


def p12_args(name):
    steps = name.split("_") if name != "none" else []
    return ["--out", name] + [f"--no-{s}" for s in STEPS if s not in steps]


# ---------------------------------------------------------------------------
def prep(args, paths):
    # 1) 손뼉으로 클립 경계 (테스트 녹화 R1~R4). 데모는 녹화 전체가 한 클립
    rows = my_rows(paths, include_commented=True)
    recs = sorted({r["file"] for r in rows if r["split"] == "test"})
    for rec in recs:
        if not (paths["data"] / rec).exists():
            print(f"[건너뜀] {rec} 없음")
            continue
        code = run([PY, "tools/find_clips.py", rec, "--data", args.data, "--write", "--date", args.date], check=False)
        if code != 0:
            print(f"[확인 필요] {rec}: 손뼉을 4개 찾지 못함 → results/screening/frames/ 의 그림을 보고 --claps 로 직접 줄 것")
    demo = [r for r in rows if r["video_id"] == args.demo_id]
    if demo and (paths["data"] / demo[0]["file"]).exists():
        _uncomment(paths, args.demo_id, args.date)

    active = [r for r in my_rows(paths) if (paths["data"] / r["file"]).exists()]
    if not active:
        raise SystemExit("처리할 테스트·데모 줄이 없음 (영상 파일 이름과 sources.csv 의 file 열을 확인)")
    ids = [r["video_id"] for r in active]
    test_ids = [r["video_id"] for r in active if r["split"] == "test"]
    print(f"\n처리할 클립 {len(ids)}개: {' '.join(ids)}")

    # 2) p1 키포인트
    run([PY, "scripts/p1_create_raw_keypoints.py", "--data", args.data, "--ids", *ids])

    # 3) p1_2: 평가할 모델들이 쓰는 전처리 + 펀치 자동 검출용 전체 전처리(마지막에, _auto.csv 를 씀)
    names = set()
    for exp in args.exps:
        cfg = ckpt_config(paths, exp)
        if cfg["source"] == "processed":
            names.add(cfg["processed"])
    # p2 는 trainval 창도 다시 만들므로, 그 전처리 폴더에 학습 영상이 없으면 (새로 clone 한 경우 등) 전부 처리한다
    def id_args(name):
        missing = [r["video_id"] for r in all_rows(paths)
                   if not (paths["processed"] / name / f"{r['video_id']}.npz").exists()]
        if set(missing) - set(ids):
            print(f"  {name}: 학습 영상 {len(set(missing) - set(ids))}개도 아직 없음 → 전부 처리")
            return []
        return ["--ids", *ids]

    for name in sorted(names - {FULL}):
        run([PY, "scripts/p1_2_post_processing.py", "--data", args.data, *id_args(name), "--no-annotate", "--no-plot",
             *p12_args(name)])
    run([PY, "scripts/p1_2_post_processing.py", "--data", args.data, *id_args(FULL), *p12_args(FULL)])

    # 4) 라벨 초안 + 확인 그림
    if test_ids:
        run([PY, "tools/make_punch_labels.py", "--data", args.data, "--draft", *test_ids])
    if args.demo_id in ids:
        run([PY, "tools/make_demo_gt.py", "--data", args.data, "--id", args.demo_id])

    print("\n=== prep 끝. 확인할 그림 ===")
    for v in ids:
        print(f"  data/annotations/plots/{v}_punches.jpg")
    for rec in recs:
        print(f"  results/screening/frames/{Path(rec).stem}_claps.jpg")
    print("틀린 피크만 make_punch_labels.py --set 으로 고친 뒤:  python tools/run_test_demo.py eval")


def _uncomment(paths, vid, date):
    """데모 줄: 녹화 전체를 쓰므로 # 만 지우고 날짜를 채운다."""
    p = paths["sources"]
    text = p.read_text(encoding="utf-8-sig").splitlines()
    out, changed = [], False
    header = text[0].split(",")
    for line in text:
        if line.startswith(f"#{vid},"):
            cells = line[1:].split(",")
            if date and "date" in header:
                cells[header.index("date")] = date
            line, changed = ",".join(cells), True
        out.append(line)
    if changed:
        p.write_text("﻿" + "\n".join(out) + "\n", encoding="utf-8")
        print(f"sources.csv: {vid} 줄 # 지움")


# ---------------------------------------------------------------------------
def evaluate(args, paths):
    active = [r for r in my_rows(paths) if (paths["data"] / r["file"]).exists()]
    test_ids = [r["video_id"] for r in active if r["split"] == "test"]
    has_demo = any(r["video_id"] == args.demo_id for r in active)
    if not test_ids:
        raise SystemExit("테스트 클립이 없음 → prep 먼저")

    # 1) 라벨 확정 (draft → <id>.csv). 이미 확정했어도 draft 기준으로 다시 씀
    run([PY, "tools/make_punch_labels.py", "--data", args.data, "--final", *test_ids])
    if has_demo:
        run([PY, "tools/make_demo_gt.py", "--data", args.data, "--id", args.demo_id, "--final"])

    summary = []
    for exp in args.exps:
        cfg = ckpt_config(paths, exp)
        # 2) p2: 학습 때와 같은 설정으로 다시 만들면 trainval 창은 그대로(같은 seed), 테스트 창(X_test)이 추가된다
        cmd = [PY, "scripts/p2_create_dataset.py", "--data", args.data, "--exp", cfg["exp"], "--source", cfg["source"],
               "--labels", cfg["labels"], "--features", cfg["features"], "--seq-len", cfg["seq_len"],
               "--stride", cfg["stride"], "--center-frac", cfg.get("center_frac", 0.5)]
        if cfg["source"] == "processed":
            cmd += ["--processed", cfg["processed"]]
        run(cmd)
        # 3) p4: 테스트 전체 (오버레이 영상은 데모만 만들어 시간을 아낌)
        run([PY, "scripts/p4_predict.py", "--data", args.data, "--exp", exp, "--final", "--split", "test", "--no-video"])
        t = json.loads((paths["results"] / exp / "test_final" / "test_metrics.json").read_text(encoding="utf-8"))
        d = None
        if has_demo:
            run([PY, "scripts/p4_predict.py", "--data", args.data, "--exp", exp, "--final", "--ids", args.demo_id,
                 "--gt", str(paths["annotations"] / f"{args.demo_id}.csv"), "--blur-face"])
            d = json.loads((paths["results"] / exp / "predict_final" / "test_metrics.json").read_text(encoding="utf-8"))
        summary.append((exp, t, d))

    write_summary(paths, summary)


def _g(m, *keys, fmt="{:.3f}"):
    for k in keys:
        if not isinstance(m, dict) or k not in m:
            return "–"
        m = m[k]
    return fmt.format(m) if isinstance(m, (int, float)) else str(m)


def write_summary(paths, summary):
    lines = ["# 테스트·데모 결과 (내 영상, 학습에 쓰지 않음)", "",
             "모델은 trainval 전체로 다시 학습한 `_final` 체크포인트. 창 단위는 검증과 같은 라벨 규칙.", "",
             "| 모델 | 창 acc | 창 macro-F1 | 프레임 acc | 프레임 macro-F1 | 펀치 단위 acc | 데모 프레임 acc | 데모 펀치 acc |",
             "|---|---|---|---|---|---|---|---|"]
    for exp, t, d in summary:
        lines.append(f"| {exp} | {_g(t, 'window', 'accuracy')} | {_g(t, 'window', 'macro_f1')} | "
                     f"{_g(t, 'frame', 'accuracy')} | {_g(t, 'frame', 'macro_f1')} | {_g(t, 'event', 'accuracy')} | "
                     f"{_g(d, 'frame', 'accuracy')} | {_g(d, 'event', 'accuracy')} |")
    lines += ["", "## 클래스별 recall (창 단위)", ""]
    for exp, t, _ in summary:
        pc = t.get("window", {}).get("per_class", {})
        lines.append(f"- {exp}: " + ", ".join(f"{k} {v['recall']:.2f}" for k, v in pc.items()))
    lines += ["", "## 조건별 정확도 (창 단위)", ""]
    for exp, t, _ in summary:
        w = t.get("window", {})
        lines.append(f"- {exp} view: " + ", ".join(f"{k} {v['accuracy']:.2f}" for k, v in w.get("by_view", {}).items())
                     + " / stance: " + ", ".join(f"{k} {v['accuracy']:.2f}" for k, v in w.get("by_stance", {}).items()))
    out = paths["results"] / "test_summary.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\n→ {out}")


def main():
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description="테스트·데모 영상 한 번에 처리")
    ap.add_argument("stage", choices=["prep", "eval"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--date", help="촬영 날짜 YYYY-MM-DD (prep)")
    ap.add_argument("--demo-id", default="combo_demo", help="데모 줄의 video_id")
    ap.add_argument("--exps", nargs="+", help="평가할 모델 (첫 번째가 최종 모델). 생략하면 results/final_model.txt + E0")
    args = ap.parse_args()
    paths = get_paths(args.data)
    if not args.exps:
        args.exps = default_exps(paths)
    if args.stage == "prep":
        if not args.date:
            raise SystemExit("prep 에는 --date 가 필요")
        prep(args, paths)
    else:
        evaluate(args, paths)


if __name__ == "__main__":
    main()
