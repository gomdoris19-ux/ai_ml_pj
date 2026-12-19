# 권투 펀치 분류 (Boxing Punch Recognition)

카메라 하나로 찍은 섀도복싱 영상에서 MediaPipe 3D 키포인트를 뽑아 펀치 종류를 분류하고,
펀치별 횟수와 콤비네이션을 기록한다. (인공지능과 머신러닝 기말 프로젝트, 20195340 김민)

저장소: https://github.com/gomdoris19-ux/ai_ml_pj

| 클래스 | 정답 기준 (오른손잡이 orthodox 기준) |
|---|---|
| `jab` | 앞손을 곧게 뻗고 바로 돌아옴. 어깨는 거의 안 돎 |
| `cross` | 뒷손을 곧게 뻗음. 허리와 뒷어깨가 크게 돌고 뒷발 뒤꿈치가 들림 |
| `hook` | 팔꿈치를 90° 정도 굽힌 채 옆에서 수평으로 휘두름 |
| `uppercut` | 무릎을 굽혔다 펴며 아래에서 위로 올려 침 |
| `guard` | 펀치 사이의 가드 자세 (펀치는 약 0.3초인데 창은 1초라, 창 대부분이 가드 자세이기 때문에 추가) |

## 1. 설치 (Python 3.10)

```bash
# mediapipe 0.10.21 은 Python 3.13 이상을 지원하지 않으므로 3.10 을 쓴다
uv venv .venv --python 3.10
uv pip install -r requirements.txt --python .venv
# 또는: python -m venv .venv  →  .venv\Scripts\activate  →  pip install -r requirements.txt
```

아래 명령은 모두 프로젝트 폴더에서 가상환경의 python 으로 실행한다 (Windows: `.venv\Scripts\python.exe`).

## 2. 재실행 순서 (p1 → p1_2 → p2 → p3 → p4)

GitHub 에는 영상이 없고 키포인트(`data/raw_keypoints/`)와 라벨(`data/annotations/`, `data/sources.csv`)이 있으므로
**p1_2 부터** 다시 실행하면 결과를 재현할 수 있다. (p1 은 영상이 있을 때만)

```bash
python scripts/p1_create_raw_keypoints.py         # (영상이 있을 때만) sources.csv 의 영상 → data/raw_keypoints/*.npz
# 최종 모델(E12) 전처리: 보간·30fps·크기 정규화·좌우반전 (yaw 정렬은 쓰지 않음 → 5절) + 펀치 구간 자동 검출
python scripts/p1_2_post_processing.py --no-yaw --out interp_resample_scale_mirror
python scripts/p2_create_dataset.py --exp E12 --processed interp_resample_scale_mirror --features shoulder
python scripts/p3_train_mlp.py --exp E12 --model cnn --cv --final   # 사람 단위 5-fold + trainval 전체 재학습
python scripts/p4_predict.py --exp E12 --final                      # 테스트 영상 예측 (영상이 없으면 오버레이 mp4 없이 지표·그림만)
```

실험 전체(E0~E13)를 한 번에 다시 돌리려면 (CPU 로 실험 하나에 5~15분):

```bash
python run_experiments.py              # results/experiments.csv 갱신 (진단·해석 열은 지우지 않음)
python run_experiments.py --list       # 실험 목록과 설정 보기
python tools/seed_runs.py --exps E8 E11 E12 --seeds 1 2   # seed 를 바꿔 다시 학습 → results/seed_summary.md
python tools/compare_folds.py E12:E8   # 같은 fold 끼리 짝지어 비교 → results/fold_compare.md
```

학습은 CPU 1스레드·seed 42 로 고정이라 같은 명령은 같은 수치를 낸다.

## 3. 학습 명령

```bash
# 베이스라인 E0 (원본 ActionMLP, raw 99차원 × 30프레임, 4클래스, 영상 라벨) — 최종 모델과 비교용
python scripts/p2_create_dataset.py --exp E0 --source raw --labels video
python scripts/p3_train_mlp.py --exp E0 --model mlp --cv --final

# 최종 모델 E12 (1D-CNN, 입력 30 × 107 = 33관절 xyz + 어깨·팔 특징 8, 5클래스)
python scripts/p2_create_dataset.py --exp E12 --processed interp_resample_scale_mirror --features shoulder
python scripts/p3_train_mlp.py --exp E12 --model cnn --cv --final
```

- 하이퍼파라미터: Adam, lr 0.001, batch 16, 30 epoch, CrossEntropy, seed 42 (원본과 같음. 바꾼 것은 실험 표에 하나씩)
- 창: 30프레임(1초) / stride 15. 라벨: 창 가운데 절반에 펀치 피크가 있으면 그 펀치, 펀치가 없으면 guard, 그 밖은 버림
- 주요 옵션: `p3 --model mlp|cnn|gru`, `--cv`, `--final`, `--class-weight`, `--augment`, `p2 --features raw|shoulder`, `--labels video|punch`
- 결과 `results/<exp>/` (metrics.json, confusion_matrix_cv.png, cv_predictions.csv, learning_curve.png),
  모델 `checkpoints/<exp>.pth` (기본 분할), `checkpoints/<exp>_final.pth` (trainval 전체, 테스트·데모용)

## 4. 데모 실행

내 테스트·데모 영상(`data/videos/`, GitHub 에는 없음)을 처리하고 최종 모델과 베이스라인을 평가하는 명령은 두 번이다
(촬영 방법과 파일 이름은 [docs/촬영목록.md](docs/촬영목록.md)).

```bash
python tools/run_test_demo.py prep --date 2026-12-19   # 손뼉으로 클립 경계 → p1 → p1_2 → 라벨 초안·확인 그림
# (그림을 보고 틀린 피크만 tools/make_punch_labels.py --set 으로 고침)
python tools/run_test_demo.py eval                     # 라벨 확정 → p2 → p4 --final (최종 모델 + E0) → results/test_summary.md
python tools/join_demos.py                             # 데모 두 개(정면·45°)를 이어 붙인 제출용 H.264 MP4 (pip install imageio-ffmpeg)
```

데모는 `sources.csv` 에서 `split=demo` 인 줄 전부 (`combo_demo` 정면, `combo_demo_45` 45°). 녹화 앞뒤의 카메라 놓는 장면은 그 줄의
`t_start, t_end` 로 자른다 (p1 이 그 구간만 키포인트를 뽑고 오버레이도 그 구간만 그림). 데모마다 지표는
`predict_final/<데모>_metrics.json`, 이미 고친 라벨 초안(`<데모>_draft.csv`)은 prep 이 덮어쓰지 않는다.

**영상 없이 (GitHub 에서 받은 그대로) 테스트·데모 수치 재현**: 테스트·데모의 키포인트(`data/raw_keypoints/`)와
확정 라벨(`data/annotations/`)이 저장소에 있으므로 `eval` 만 실행하면 된다 (prep 은 영상이 필요). 오버레이 mp4 만 빠지고
`results/test_summary.md`, 지표, 타임라인 그림은 그대로 나온다. 2절의 p1_2 와 3절의 E0·E12 학습을 먼저 해 두면 된다
(저장소의 `checkpoints/E12_final.pth`, `E0_final.pth` 를 그대로 써도 됨).

```bash
python tools/run_test_demo.py eval        # 최종 모델 E12 + 베이스라인 E0 → results/test_summary.md
```

p4 를 직접 부를 때 (`--no-video` 를 주면 영상 없이 지표·그림만):

```bash
# 테스트 영상 전체 (split=test). --final = trainval 전체로 다시 학습한 checkpoints/<exp>_final.pth
python scripts/p4_predict.py --exp E12 --final --no-video
# 콤비네이션 데모: 정답(start,end,label 초 단위)을 주면 틀린 순간을 빨간 테두리로 표시
python scripts/p4_predict.py --exp E12 --final --ids combo_demo --gt data/annotations/combo_demo.csv --no-video
python scripts/p4_predict.py --exp E12 --final --ids combo_demo_45 --gt data/annotations/combo_demo_45.csv --no-video
```

GitHub 에서 받은 저장소를 새 가상환경(Python 3.10, requirements.txt)에서 위 순서대로 다시 실행해 확인했다 (2026-12-19):
E12·E0 의 CV 지표, `E12_final.pth` 가중치, 테스트·두 데모 지표, `results/test_summary.md` 가 저장소와 모두 같았다.
(p1_2 를 다시 돌리면 테스트·데모의 `<id>_auto.csv` 는 기본 검출 기준으로 다시 써지지만, 채점은 확정 라벨 `<id>.csv` 로 하므로 결과는 같다.)

출력 (`results/<exp>/test_final/`, 데모는 `predict_final/`): `<id>_overlay.mp4`(원본 영상 + 2D 뼈대 + 예측 라벨 + 확신도 막대 + 펀치 횟수,
틀리면 빨간 테두리), `<id>_timeline.png`(정답·예측·확신도), `confusion_*.png`, `test_metrics.json`, `per_video.csv`.
오버레이 영상은 원본 영상이 있어야 만들어진다 (영상은 GitHub 에 올리지 않음). `--blur-face` 를 주면 키포인트의 얼굴 좌표로 얼굴을 흐린다 (eval 의 데모는 기본으로 켬, 예측에는 영향 없음).
원본 영상의 소리는 `tools/strip_audio.py <영상> --inplace` 로 지운다 (오디오 바이트만 0 으로, 화면 프레임은 그대로).

## 5. 결과 요약

평가: **사람 단위 5-fold 교차검증** (한 사람의 창은 한 fold 에만, 18명), 지표는 5클래스 **macro-F1** (guard 창이 절반이라 정확도만으로는 부족).
각 fold 는 고정 30 epoch 의 마지막 모델로 채점한다 (검증 fold 로 epoch 를 고르면 정확도가 실험 14개 평균 0.07, 0.02~0.12 낙관적으로 나옴).
모델 선택은 CV 로만 했다 (테스트는 최종 모델과 E0 에 한 번만). 진단·해석은 `results/experiments.csv`, 기록은 `docs/진행기록.md`.

| 실험 | 바꾼 것 (한 가지) | CV 정확도 | CV macro-F1 | seed 3개 평균 F1 | 테스트 창 macro-F1 |
|---|---|---|---|---|---|
| E0 | 원본 그대로: MLP, raw 99, 4클래스, 모든 창에 영상 라벨 | 0.321±0.057 | 0.255±0.034 |  | 0.207 |
| E1 | guard 클래스 + 펀치 구간 라벨 규칙 (5클래스) | 0.512±0.145 | 0.313±0.066 |  |  |
| E2 | p1_2 보간·자르기 + 30fps 리샘플 | 0.546±0.099 | 0.323±0.071 | 0.327 |  |
| E3 | 크기 정규화 (몸통 길이) | 0.590±0.120 | 0.362±0.056 | 0.342 |  |
| E4 | 영상별 yaw 정렬 (한 번만 회전) | 0.536±0.080 | 0.332±0.037 | 0.319 |  |
| E5 | southpaw 좌우 반전 | 0.523±0.078 | 0.301±0.054 | 0.311 |  |
| E6 | 어깨 회전 특징 추가 (99 → 107차원) | 0.567±0.050 | 0.358±0.040 | 0.352 |  |
| E7 | MLP → GRU | 0.619±0.086 | 0.393±0.030 |  |  |
| E8 | MLP → 1D-CNN | 0.650±0.108 | 0.439±0.047 | 0.435 |  |
| E9 | 클래스 가중치 (guard 불균형 대응) | 0.467±0.087 | 0.326±0.032 |  |  |
| E10 | CNN + 클래스 가중치 | 0.635±0.072 | 0.423±0.039 |  |  |
| E11 | CNN + 학습 때 데이터 증강 (회전 ±20°·크기 ±10%·잡음) | 0.666±0.080 | 0.462±0.040 | 0.444 |  |
| **E12 (최종)** | CNN에서 yaw 정렬 빼기 | 0.661±0.119 | 0.451±0.076 | 0.446 | **0.546** |
| E13 | yaw 없이 + 학습 때 데이터 증강 | 0.618±0.135 | 0.432±0.087 | 0.409 |  |

- E0 은 4클래스(guard 없음)라 macro-F1 을 그대로 비교하기 어렵다. 펀치 클래스별 F1: jab 0.56→0.59, cross 0.08→0.23, hook 0.12→0.33, uppercut 0.30→0.50 (E0→E12)
- 같은 설정을 seed 만 바꿔 다시 학습하면 CV macro-F1 이 0.003~0.023 달라진다 → 그보다 작은 차이는 개선으로 보지 않았다.
  최종 모델은 seed 3개 평균이 가장 높은 E12 (E11 과 차이 0.002 → 더 단순한 E12)
- 가장 큰 개선: guard 클래스·펀치 구간 라벨 (E1), 1D-CNN (E8, 5개 fold 모두 상승). yaw 정렬은 오히려 낮춤 (회전각을 깊이 z 로 정하는데 z 가 부정확)
- 남은 실패 (`results/failure_analysis/E12.md`): uppercut→hook·guard, cross recall 0.21. 클래스마다 한 사람에게 몰린 데이터
  (uppercut 창의 61% IRON BOY, hook 창의 47% tbohu) → hook 은 tbohu 0.69, 다른 사람은 0~0.18. 각도별 정확도 정면 0.71 > 45° 0.57 > 측면 0.52
### 테스트·데모 (평가 이후 추가, 2026-12-19 촬영)

본인 영상 (학습에 없는 사람·장소·날짜). 테스트 클립은 정면 orthodox 1조건만 촬영 (계획의 측면·45°·southpaw 는 촬영하지 못함).
데모는 같은 콤비 순서표를 정면, 그리고 카메라를 오른쪽 앞 45° 에 두고 한 번 더 찍었다 (정면 jab 을 놓치는 원인 확인용).
모델은 CV 로 고른 뒤 그대로 실행 (45° 데모도 같은 E12, 다시 학습하지 않음). 전체 표: `results/test_summary.md`

| 모델 | 테스트 창 acc | 테스트 창 macro-F1 | 테스트 프레임 acc | 테스트 펀치 acc (64개) | 정면 데모 프레임 / 펀치 acc (44개) | 45° 데모 프레임 / 펀치 acc (40개) |
|---|---|---|---|---|---|---|
| E0 | 0.267 | 0.207 | 0.276 | 0.297 | 0.223 / 0.182 | 0.203 / 0.175 |
| **E12** | 0.760 | 0.546 | 0.759 | 0.469 | 0.630 / 0.273 | 0.679 / 0.500 |

| 맞힌 펀치 (E12) | 테스트 (정면) | 정면 데모 | 45° 데모 |
|---|---|---|---|
| jab | 5/15 | 0/14 | **10/11** |
| cross | 0/13 | 1/14 | 4/11 |
| hook | 15/18 | 7/8 | 1/6 |
| uppercut | 10/18 | 4/8 | 5/12 |

- 놓친 펀치는 거의 모두 guard 로 예측. 정면에서는 jab 이 카메라 쪽(깊이)으로 뻗어 2D 로 거의 안 보이고, 깊이 z 는 부정확하다.
  손목이 가드에서 벗어난 거리(÷어깨 폭) 중앙값: 내 정면 jab 0.31~0.40, 학습 YouTube 정면 jab 1.20 → 45° 로 찍으니 0.99 이고 jab 10/11
- 대신 45° 에서는 hook 이 jab 으로 (1/6). k-fold 에서도 45° hook recall 0.14 → 각도마다 잘 보이는 펀치가 다르다
- 45° 데모는 중간에 순서표와 다르게 친 부분(5-6 반복, 1-2-3 생략)이 있어 0.1초 간격 프레임을 보고 실제 친 대로 라벨 (40펀치)
- 창 정확도 0.76 은 guard 창(recall 1.00)이 대부분이라 높게 나온다 → 펀치 단위 정확도를 같이 본다
- 라벨: 잽 클립은 정면 신호가 약해 검출 기준을 낮춰(`--peak-height 0.22 --peak-prominence 0.12`) 다시 찾고 1개를 직접 추가.
  데모는 순서표 초안을 프레임으로 확인해 고침 (정면 0.25초, 45° 0.1초 간격). 손뼉 4개는 자동 기준에 안 걸려 `find_clips.py --claps` 로 직접 지정
- 펀치 단위 채점에서 'other'(펀치 아닌 손짓) 구간을 빼도록 p4 를 고침 (전에는 guard 정답으로 세어 테스트 68개·데모 57개로 채점됨)

## 데이터

- `data/sources.csv`: 영상별 메타데이터 `video_id, file, url, class, person, stance, view, place, date, split, t_start, t_end, note`
  - `split`: `trainval`(학습·검증) / `test`(학습에 없는 사람·장소·날짜) / `demo`(콤비네이션 데모)
  - `t_start, t_end`: 영상에서 쓸 구간 (초). YouTube 강습의 섀도복싱 구간, 내 녹화의 클립 경계·데모 앞뒤 자르기
- 학습·검증: YouTube 강습·섀도복싱 영상만 (영상마다 다른 사람, 출처 URL 기록)
- 테스트: 본인을 집에서 직접 촬영 (2026-12-19, 정면 1조건 4클립 + 데모 2개: 정면·45°). 학습에 없는 사람·장소·날짜라 독립적이다. 본인 영상은 학습에 넣지 않는다
- **사람 단위 분할**: 한 사람의 영상은 train / val / test 중 한 곳에만 들어간다 (p2 가 겹치면 오류로 멈춤).
- 펀치 구간 라벨: p1_2 가 `data/annotations/<id>_auto.csv` 를 자동으로 만들고, 사람이 고친 `<id>.csv` 가 있으면 그것을 쓴다.

## 전처리 (p1_2) — 각 단계가 해결하는 문제

| 단계 | 문제 | 해결 | 끄는 플래그 |
|---|---|---|---|
| 보간·자르기 | 빠른 팔 동작에서 몇 프레임씩 미검출. 원본은 빠진 프레임을 그냥 이어 붙여 창 안에서 시간이 튐 | 0.3초 이하 미검출은 선형 보간, 그보다 길면 잘라서 구간을 나눔 (창은 구간 안에서만) | `--no-interp` |
| 30fps 리샘플 | 30fps·24fps 영상이 섞여 같은 30프레임 창이 1초/1.25초로 달라짐 | 타임스탬프로 1/30초 간격 재샘플링 | `--no-resample` |
| 크기 정규화 | 키·카메라 거리에 따라 좌표 크기가 다름 | 골반 중심 원점, 몸통 길이로 나눔 (어깨 폭은 펀치 때 변하므로 쓰지 않음) | `--no-scale` |
| southpaw 반전 | 왼손잡이는 앞손·뒷손이 거울처럼 바뀜 | x 반전 + 좌우 랜드마크 교환 | `--no-mirror` |
| yaw 정렬 | 정면·45°·측면에 따라 좌표가 돌아감 | 영상별 골반선 방향 중앙값으로 **한 번만** 회전 (프레임마다 돌리면 어깨 회전 단서가 사라짐) | `--no-yaw` (최종 모델은 끔: E4·E12) |
| 펀치 구간 검출 | 창 라벨을 붙이려면 펀치 시점이 필요 | 손목이 가드 위치에서 벗어난 거리/어깨 폭 신호의 피크 (`find_peaks`) | `--no-annotate` |

## 폴더 구조

```
scripts/   p1_create_raw_keypoints.py  p1_2_post_processing.py  p2_create_dataset.py
           p3_train_mlp.py  p4_predict.py  common.py(공통 함수)
utils/     viser_test.py (원본 3D 시각화)
tools/     screen_candidates.py  YouTube 후보 영상에서 쓸 구간 자동 제안 → results/screening/
           grab_frames.py        후보 영상의 확인용 프레임 (git 제외)
           check_stance.py       키포인트로 stance 확인 (몸 기준 앞쪽에 있는 발)
           make_punch_labels.py  섞인 구간의 펀치별 라벨 (draft → --set 으로 고침 → --final)
           punch_label_rules.csv 행마다 근거가 분명한 사전 라벨 규칙 (강습 제목·화면 글자)
           find_clips.py         내 녹화에서 손뼉으로 클립 경계 찾기 → sources.csv
           make_demo_gt.py       데모 콤비네이션 순서표와 검출 펀치를 맞춰 정답 초안
           run_test_demo.py      테스트·데모 영상 처리와 평가를 명령 두 번으로 (prep / eval)
           join_demos.py         데모 두 개(정면·45°)를 제목 카드와 이어 붙여 제출용 H.264 MP4 로
           strip_audio.py        mp4 의 소리 트랙만 지움 (화면은 바이트 그대로)
           blur_faces.py         보여 주기용 얼굴 흐림 사본 (_blur.mp4, 키포인트는 원본에서)
           analyze_failures.py   k-fold 검증 예측으로 실패 분석 → results/failure_analysis/
           compare_folds.py      같은 fold 끼리 두 실험 비교 → results/fold_compare.md
           seed_runs.py          seed 를 바꿔 다시 학습 → results/seed_summary.md
           make_synthetic_data.py 파이프라인 확인용 가짜 데이터 (보고서에 쓰지 않음)
data/      sources.csv  raw_keypoints/  annotations/   (videos/, processed/, dataset/ 는 올리지 않음)
results/   experiments.csv  <exp>/...
checkpoints/  <exp>.pth  <exp>_final.pth (최종 모델 E12, 베이스라인 E0)
report/    보고서 만들기 (make_stats.py → build_report.py), Final_Report_draft.pptx / .pdf
           (과제 보고서 템플릿을 report/template/ 에 두면 그 위에 만든다. 템플릿은 수업 자료라 git 제외)
docs/      진행기록.md (실험·결정 기록)
```

## 파이프라인 확인 (가짜 데이터)

실제 영상 없이 코드가 끝까지 도는지 확인하는 용도. 결과는 `data_synthetic/` 에만 쓰고 보고서에 쓰지 않는다.

```bash
python tools/make_synthetic_data.py
python run_experiments.py --data data_synthetic --no-cv --with-test
```
