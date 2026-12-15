"""보고서 02~03 절의 해석 문장. 수치는 stats.json·seed_summary.json 에서 읽고, 문장은 실험 결과를 보고 직접 썼다.

build_report.py 가 add_story(S) 를 불러 S 에 'story' 와 메시지들을 넣는다.
표에 들어가는 진단·해석은 experiments.csv 의 긴 문장을 슬라이드 폭에 맞게 줄인 것이다 (뜻은 같음).
"""
import json
from pathlib import Path

from pptx_helpers import BLUE, MUTED

ROOT = Path(__file__).resolve().parents[1]

# 실험 표용 짧은 진단 / 해석 (긴 버전: results/experiments.csv)
SHORT = {
    "E0": ("기준점 (원본 그대로)", "펀치 recall 0.09~0.65. 영상 라벨이라 가드 창까지 펀치로 학습 → E1"),
    "E1": ("영상 라벨이 가드 창까지 펀치로 표시", "guard recall 0.79. 미검출 프레임·24fps 영상 36개로 창 길이가 다름 → E2"),
    "E2": ("미검출(0 좌표)·fps 가 섞여 창의 시간 길이가 다름", "+0.011, 4/5 fold ↑. 사람마다 좌표 크기 다름 → E3"),
    "E3": ("키·카메라 거리로 좌표 크기가 다름", "+0.039, 5/5 fold ↑. 각도별 차이 (정면 0.62·측면 0.47) → E4"),
    "E4": ("각도별 정확도 차이", "−0.030, 4/5 fold ↓. 회전각을 부정확한 깊이 z 로 정함 (측면 −138°~+71°) → E12 에서 되돌림"),
    "E5": ("southpaw 는 앞손·뒷손이 반대", "−0.031 (seed 평균 −0.008, 잡음 수준). 클래스 정의 때문에 유지"),
    "E6": ("hook↔uppercut 혼동, 손목 z 는 부정확", "+0.058, 4/5 fold ↑. uppercut recall 0.22→0.39, hook 그대로 → 시간 모델"),
    "E7": ("MLP 는 시간 순서를 직접 못 봄", "+0.035, 4/5 fold ↑. 학습 0.93 vs 검증 0.62"),
    "E8": ("같은 진단. 펀치는 0.2~0.5초 → 짧은 커널 + max pool", "+0.080, 5/5 fold ↑ (가장 큰 개선). hook recall 0.10"),
    "E9": ("guard 창이 절반 → 불균형 때문?", "−0.032, 0/5. guard 만 내려감 → 불균형이 원인이 아님"),
    "E10": ("CNN 에서도 cross·hook recall 낮음", "−0.015, 1/5. hook 0.10→0.19 지만 다른 클래스 하락"),
    "E11": ("학습 0.92 vs 검증 0.65 (새 사람·각도)", "+0.023, 4/5. seed 평균 0.444 로 잡음(±0.02) 안"),
    "E12": ("yaw 정렬이 F1 을 낮춤 (E4)", "+0.013, seed 평균 0.446 최고·가장 안정. hook 0.10→0.37 → 최종"),
    "E13": ("E11·E12 를 합치면?", "−0.019 (seed 평균 0.409). 증강은 yaw 정렬 좌표에서만 의미"),
}


def add_story(S):
    E = S["exps"]
    F = S["final"]
    seeds = json.loads((ROOT / "results/seed_summary.json").read_text(encoding="utf-8"))
    S["seeds"] = seeds
    for k, (d, i) in SHORT.items():
        if k in E:
            E[k]["diag"], E[k]["interp"] = d, i
    S["story"] = {"table1": ["E0", "E1", "E2", "E3", "E4", "E5", "E6"],
                  "table2": ["E7", "E8", "E9", "E10", "E11", "E12", "E13"]}

    def sm(e):
        return seeds[e]["mean"] if e in seeds else None

    sd = [v["std"] for v in seeds.values()]
    S["chart_msg"] = [
        (f"가장 큰 개선은 1D-CNN (E8): 5개 fold 모두 상승, E6 대비 +{E['E8']['cv_f1'] - E['E6']['cv_f1']:.3f}. "
         "yaw 정렬(E4)·클래스 가중치(E9·E10)는 fold 대부분에서 하락", {"size": 12}),
        (f"seed 만 바꿔도 CV macro-F1 이 {min(sd):.3f}~{max(sd):.3f} 흔들린다 → E8·E11·E12 의 차이(≤0.02)는 잡음 수준", {"size": 12}),
        (f"→ seed 3개 평균으로 선택: E12 {sm('E12'):.3f} ≥ E11 {sm('E11'):.3f} > E8 {sm('E8'):.3f}. "
         "차이가 없으면 더 단순한 E12 (증강 없음, 전처리 한 단계 적음)", {"size": 12, "bold": True, "color": BLUE}),
    ]

    def view(e, c):
        return e["by_view"].get(c)

    def rec(e, c):
        return e["recall"].get(c)

    S["shrank_title"] = "바꾼 뒤 그 문제가 줄었나: 문제를 직접 재는 지표로 확인"
    S["shrank_pairs"] = [
        {"a": "E3", "b": "E4", "cats": ["front", "45", "side"], "get": view, "title": "yaw 정렬: 각도별 정확도",
         "msg": "각도 차이를 줄이려 했지만 세 각도 모두 내려감 (측면 0.47→0.38). 회전각을 깊이 z 로 정하는데, "
                "측면 영상 5개의 회전각이 −138°~+71° 로 제각각 → 문제가 줄지 않았다"},
        {"a": "E6", "b": "E8", "cats": ["jab", "cross", "hook", "uppercut"], "get": rec,
         "title": "1D-CNN: 펀치 클래스별 recall",
         "msg": "시간 모델로 바꾸자 uppercut 0.39→0.67, jab·cross 도 오름. hook 은 0.08→0.10 그대로 → 남은 문제"},
        {"a": "E8", "b": "E12", "cats": ["front", "45", "side"], "get": view, "title": "yaw 빼기: 각도별 정확도",
         "msg": "yaw 를 빼자 측면 0.41→0.52, 정면 0.65→0.71 로 오름. 대신 45° 는 내려감 (0.67→0.57). hook recall 0.10→0.37"},
    ]

    e0, ef = E["E0"], E[F]
    S["base_msg"] = [
        ("펀치 4클래스 모두 F1 이 올랐다", {"bold": True, "color": BLUE, "size": 13}),
        (f"cross {e0['f1']['cross']:.2f}→{ef['f1']['cross']:.2f}, hook {e0['f1']['hook']:.2f}→{ef['f1']['hook']:.2f}, "
         f"uppercut {e0['f1']['uppercut']:.2f}→{ef['f1']['uppercut']:.2f}. 가장 큰 몫: guard 클래스·펀치 구간 라벨(E1)과 1D-CNN(E8)", {"size": 12}),
        ("E0 은 guard 가 없는 4클래스라 macro-F1 을 그대로 비교하면 E0 에 유리 → 펀치 클래스별 F1 로 비교", {"size": 11, "color": MUTED}),
    ]
    S["final_input"] = "정규화 좌표 99 + 어깨·팔 특징 8 = 107 × 30 (yaw 정렬 없음)"
    S["loss_reason"] = "클래스 가중치는 E9·E10 에서 효과 없음 → 쓰지 않음"

    S["cm_title"] = "혼동 행렬 (k-fold 검증 전체 2053창): uppercut 과 cross 가 약하다"
    S["cm_msg"] = [
        ("가장 많이 틀린 쌍", {"bold": True, "color": BLUE, "size": 14}),
        ("uppercut → hook 110창 (24%), uppercut → guard 101창 (22%)", {"bullet": True}),
        ("cross → guard 32%, → jab 23%: cross 는 recall 0.21 로 가장 낮다. 창 103개로 가장 적은 클래스", {"bullet": True}),
        ("hook ↔ uppercut: 둘 다 팔을 굽힌 채 휘두름. 다른 점은 궤적 방향(옆 / 아래→위)인데 깊이 z 가 부정확해 옆으로 휘는 궤적이 잘 안 보임", {"bullet": True}),
        ("확신도", {"bold": True, "color": BLUE, "size": 14}),
        ("틀린 창 중 확신도 0.99 이상이 많다 (상위 15개 모두) → 모델이 '모르는 것'을 모른다. 데모에서 확률 막대로 보이게 했다", {"bullet": True}),
    ]

    S["where_title"] = "어디서 실패하나: 사람 · 각도 · 클래스가 한 사람에게 몰린 데이터"
    S["where_msg"] = [
        ("사람: 0.12 ~ 1.00", {"bold": True, "color": BLUE, "size": 14}),
        ("IRON BOY 0.41: uppercut 창의 61% 가 이 사람. 이 사람이 검증일 때 학습에 uppercut 이 적어 uppercut→hook 99창", {"bullet": True}),
        ("hook: tbohu 0.69 (hook 창의 47%), 다른 사람은 0~0.18 → hook 을 'tbohu 의 hook' 으로 배웠다", {"bullet": True}),
        ("각도: 정면 0.71 > 45° 0.57 > 측면 0.52", {"bold": True, "color": BLUE, "size": 14}),
        ("어깨선이 영상 평균 방향과 뒤집힌 프레임: 정면 0.6%, 45° 4.1%, 측면 8.5% → 몸이 비스듬할수록 MediaPipe 가 좌우를 바꿔 잡는다 (앞손↔뒷손)", {"bullet": True}),
        ("stance: southpaw 0.79 > orthodox 0.61 — southpaw 는 tbohu 한 사람(정면, 큰 동작)이라 stance 효과로 보기 어렵다", {"bullet": True}),
    ]

    S["rewatch_title"] = "틀린 창 다시 보기: 데이터 쪽 원인 vs 모델 쪽 원인"
    S["rewatch_figs"] = [
        ("report/figures/fail_E12_3.png", [
            ("정답 cross → 예측 jab (확신도 1.00)", {"bold": True, "size": 12}),
            ("창 안에 잽(빨강, 0.5초)과 크로스가 함께 있다. 라벨은 창 가운데 피크(크로스)를 따르지만 모델이 본 잽도 실제로 있다", {"size": 11}),
            ("→ 데이터(라벨 규칙) 쪽: 콤비네이션 창. 다른 펀치가 섞인 창 47개의 정확도 0.30 (펀치 하나 창 0.44)", {"size": 11, "bold": True}),
        ]),
        ("report/figures/fail_E12_6.png", [
            ("정답 uppercut → 예측 hook (확신도 1.00), 45°", {"bold": True, "size": 12}),
            ("위에서 본 그림(아래 줄)에서 몸통 사각형이 꼬이고 앞발·뒷발 색이 바뀐다 → MediaPipe 가 좌우를 바꿔 잡은 프레임", {"size": 11}),
            ("→ 입력(키포인트) 쪽: 45°·측면의 좌우 뒤바뀜. 모델 쪽으로는 30프레임 안에서 이런 튐을 걸러 내지 못함", {"size": 11, "bold": True}),
        ]),
    ]

    S["predict_msg"] = [
        ("테스트 = 나 (학습에 없는 사람·집·날짜·옷)", {"bold": True, "color": BLUE, "size": 14}),
        ("정면 클립이 가장 잘 맞고 45°·측면은 낮을 것: k-fold 에서 각도별 0.71 / 0.57 / 0.52, 좌우 뒤바뀜이 측면에서 가장 많음", {"bullet": True}),
        ("hook·cross 가 가장 약할 것: hook 은 tbohu 가 아닌 사람에서 0~0.18, cross 는 k-fold recall 이 0.21", {"bullet": True}),
        ("southpaw 클립: 반전으로 orthodox 와 같은 꼴이 되지만, 나는 원래 orthodox 라 southpaw 동작이 어색 → 사람 차이로 낮을 수 있음", {"bullet": True}),
        ("집(좁은 방, 가까운 카메라): 크기 정규화로 거리는 맞추지만 몸 일부가 잘리면 검출률이 떨어진다", {"bullet": True}),
        ("데모 (콤비네이션): 펀치가 이어져 창마다 펀치 두 개 → 위의 콤비네이션 창 문제가 그대로 나타날 것", {"bullet": True}),
    ]

    S["fix_rows"] = [
        ["클래스가 한 사람에게 몰림", "uppercut 창 61% IRON BOY, hook 47% tbohu → hook 은 다른 사람에서 0~0.18",
         "클래스마다 사람 수를 맞춰 수집 (사람당 창 수 상한), 친구 여러 명을 직접 촬영"],
        ["45°·측면에서 좌우 뒤바뀜", "어깨선 뒤집힘 정면 0.6% / 45° 4.1% / 측면 8.5%, 정확도 0.71 / 0.57 / 0.52",
         "앞 프레임과 비교해 좌우 랜드마크 교환을 바로잡는 후처리, 두 각도 동시 촬영, 다른 3D 포즈 모델 비교"],
        ["콤비네이션 창에 펀치 두 개", "다른 펀치가 섞인 창 정확도 0.30 (단일 0.44)",
         "검출된 펀치 피크를 중심으로 한 창으로 펀치 하나씩 분류, 프레임 단위 라벨 + 구간 분할 모델"],
        ["cross 데이터 부족", "cross 창 103개 (가장 적음), recall 0.21, 32% 가 guard 로",
         "cross 영상 추가, 뒷어깨가 앞으로 나오는 정도 같은 뒷손 전용 특징"],
        ["확신하고 틀림", "틀린 창 상위 15개 확신도 모두 0.99 이상",
         "확률 보정 (temperature scaling), 여러 seed 모델 평균으로 불확실성 표시"],
    ]
    return S
