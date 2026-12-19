"""보고서 02~04 절 (실험·분석·재현성). build_report.py 가 부른다.

실험 이야기(진단·해석)는 results/experiments.csv 의 직접 쓴 열에서 읽는다 → 표와 문서가 같은 내용을 갖는다.
"""
from pathlib import Path

from pptx.dml.color import RGBColor
from pptx_helpers import (text, box, arrow, image, table, bar_chart, todo, notes, after_exam, load_test,
                          BLUE, ACCENT, INK, SOFT, TEXT, MUTED, LIGHT, WARN, GOOD, GREY_BG, WHITE, LEFT, WIDTH, CONTENT_TOP)
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.util import Pt

SEC2, SEC3, SEC4 = ("02  모델과 실험  Model & Experiments", "03  분석과 시각화  Analysis & Visualization",
                    "04  재현성  Reproducibility")
CLS = ["guard", "jab", "cross", "hook", "uppercut"]
ORDER = ["E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10", "E11", "E12", "E13"]


def f3(x):
    return "–" if x is None else f"{x:.3f}"


def f2(x):
    return "–" if x is None or x != x else f"{x:.2f}"


def _dig(m, *keys):
    for k in keys:
        if not isinstance(m, dict) or k not in m:
            return None
        m = m[k]
    return m


def cv(e):
    return f"{e['cv_f1']:.3f} ± {e['cv_f1_std']:.3f}" if e.get("cv_f1") is not None else "–"


# ---------------------------------------------------------------------------
def s_eval(deck, S):
    E, F = S["exps"], S["final"]
    sl = deck.slide(SEC2, "평가 기준: 처음 보는 사람에 대한 macro-F1 (사람 단위 5-fold)")
    text(sl, LEFT, CONTENT_TOP, 430, 300, [
        ("무엇으로 비교하나", {"bold": True, "color": BLUE, "size": 15}),
        ("사람 단위 5-fold: 한 사람의 모든 창은 한 fold 에만. 같은 사람이 학습·검증에 나뉘면 그 사람의 습관을 외워 점수가 부풀려진다", {"bullet": True}),
        ("macro-F1 (5클래스 평균): guard 창이 절반이라 정확도는 '전부 guard' 만으로도 높게 나온다. 펀치 클래스를 똑같이 본다", {"bullet": True}),
        ("모든 실험이 같은 fold(같은 사람 묶음)를 써서 fold 별로 짝지어 비교할 수 있다", {"bullet": True}),
        ("테스트(내 영상)는 최종 모델과 베이스라인에만 한 번 쓴다. 테스트로 고르면 테스트가 검증이 된다", {"bullet": True}),
    ], size=13)
    # 평가 기준을 바꾼 근거: best-epoch 낙관
    rows = [["fold", "검증 사람", "최고 epoch acc (낙관)", "마지막 epoch acc (사용)"]]
    e = E.get(F, {})
    folds = e.get("fold_detail") or []
    for f in folds:
        rows.append([str(f["fold"]), str(f["n_persons"]), f2(f["best"]), f2(f["last"])])
    if folds:
        gap = sum(f["best"] - f["last"] for f in folds) / len(folds)
        table(sl, rows, 500, CONTENT_TOP + 4, 420, col_w=[0.6, 1.1, 1.9, 1.7], size=11, row_h=24,
              align=["c", "c", "c", "c"])
        text(sl, 500, CONTENT_TOP + 160, 420, 150, [
            ("평가 기준 수정 (실험 중 발견)", {"bold": True, "color": WARN, "size": 13}),
            (f"처음 코드는 fold 마다 검증 점수가 가장 높은 epoch 를 골랐다 → 검증 사람을 보고 고른 셈. 최종 모델 기준 평균 {gap:+.2f} 낙관.", {"size": 12}),
            ("→ CV 는 고정 30 epoch 의 마지막 모델로 채점. 최종 모델도 같은 epoch 수로 trainval 전체에서 다시 학습 (p3 --final)", {"size": 12}),
        ])
    text(sl, LEFT, 430, WIDTH, 60,
         "학습 설정은 원본 그대로: Adam, lr 0.001, batch 16, 30 epoch, CrossEntropy, seed 42. 바꾼 것은 실험 표에 하나씩만.",
         size=11, color=MUTED)


def _exp_rows(E, names):
    rows = [["실험", "진단 (앞 실험에서 찾은 문제)", "바꾼 것 (한 가지)", "CV macro-F1", "해석 · 다음"]]
    for n in names:
        e = E.get(n)
        if not e:
            continue
        rows.append([n, e.get("diag") or "", e.get("change") or "", cv(e), e.get("interp") or ""])
    return rows


def s_exp_table(deck, S, names, part):
    E, F = S["exps"], S["final"]
    sl = deck.slide(SEC2, f"실험 표 ({part}): 진단 → 바꾼 것 → 결과 → 해석")
    rows = _exp_rows(E, names)
    hl = tuple(i for i, r in enumerate(rows) if r[0] == F)
    colors = {}
    for i, r in enumerate(rows[1:], 1):
        e = E[r[0]]
        prev = E.get(e.get("compare_to") or "")
        if prev and e.get("cv_f1") is not None and prev.get("cv_f1") is not None:
            d = e["cv_f1"] - prev["cv_f1"]
            colors[(i, 3)] = GOOD if d > 0.01 else (WARN if d < -0.01 else TEXT)
    rh = min(52, int(368 / len(rows)))
    table(sl, rows, LEFT, CONTENT_TOP + 2, WIDTH, col_w=[0.55, 3.1, 2.0, 1.15, 3.4], size=10, row_h=rh,
          bold_first_col=True, highlight_rows=hl, cell_colors=colors, align=["c", "l", "l", "c", "l"])
    text(sl, LEFT, 498, WIDTH, 24,
         "CV macro-F1 = 5-fold 평균 ± 표준편차. 초록/빨강 = 비교 기준 실험보다 0.01 넘게 오름/내림. 파란 줄 = 최종 모델",
         size=10, color=MUTED)


def s_exp_chart(deck, S):
    E, F = S["exps"], S["final"]
    names = [n for n in ORDER if n in E and E[n].get("cv_f1") is not None]
    sl = deck.slide(SEC2, "결과: 실험별 CV macro-F1 과 fold 별 변화")
    pc = {i: (BLUE if n == F else (MUTED if n == "E0" else SOFT)) for i, n in enumerate(names)}
    bar_chart(sl, LEFT, CONTENT_TOP, 470, 300, names, [("CV macro-F1", [E[n]["cv_f1"] for n in names])],
              title="5-fold 평균 macro-F1", number_format="0.000", point_colors=pc, gap=40)
    # fold 별 선 그래프
    cd = CategoryChartData()
    cd.categories = names
    k = max(len(E[n].get("fold_f1") or []) for n in names)
    for j in range(k):
        cd.add_series(f"fold {j + 1}", [(E[n]["fold_f1"][j] if len(E[n].get("fold_f1") or []) > j else None) for n in names])
    gf = sl.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Pt(530), Pt(CONTENT_TOP), Pt(390), Pt(300), cd)
    ch = gf.chart
    ch.has_title = True
    ch.chart_title.text_frame.text = "fold 별 macro-F1 (같은 사람 묶음)"
    for p in ch.chart_title.text_frame.paragraphs:
        for r in p.runs:
            r.font.size = Pt(12)
            r.font.bold = True
            r.font.color.rgb = TEXT
    ch.font.size = Pt(9)
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.BOTTOM
    ch.legend.include_in_layout = False
    ch.value_axis.major_gridlines.format.line.color.rgb = RGBColor(0xDD, 0xDD, 0xDD)
    ch.value_axis.tick_labels.font.color.rgb = MUTED
    cols = [ACCENT, INK, SOFT, MUTED, WARN]
    for j, s in enumerate(ch.plots[0].series):
        s.format.line.color.rgb = cols[j % 5]
        s.format.line.width = Pt(1.5)
        s.smooth = False
    msg = S.get("chart_msg", "")
    text(sl, LEFT, 425, WIDTH, 80, msg, size=12)


def s_problem_shrank(deck, S):
    """바꾼 뒤 문제가 줄었는지: 실험 쌍마다 그 문제를 직접 재는 지표."""
    E = S["exps"]
    sl = deck.slide(SEC2, S.get("shrank_title", "바꾼 뒤 그 문제가 실제로 줄었나"))
    pairs = S.get("shrank_pairs", [])
    n = len(pairs)
    if not n:
        return
    w = (WIDTH - 20 * (n - 1)) / n
    for i, p in enumerate(pairs):
        x = LEFT + i * (w + 20)
        a, b = p["a"], p["b"]
        cats = p["cats"]
        va = [p["get"](E[a], c) for c in cats]
        vb = [p["get"](E[b], c) for c in cats]
        bar_chart(sl, x, CONTENT_TOP, w, 260, cats, [(a, va), (b, vb)], title=p["title"], number_format="0.00",
                  colors=[RGBColor(0xC3, 0xC9, 0xD1), BLUE], max_val=p.get("max", 1.0), label_size=9)
        text(sl, x, CONTENT_TOP + 268, w, 120, p["msg"], size=11)


def s_final_vs_base(deck, S, root):
    E, F = S["exps"], S["final"]
    e0, ef = E["E0"], E[F]
    sl = deck.slide(SEC2, f"최종 모델 {F} vs 베이스라인 MLP (E0)")
    rows = [["", "E0 베이스라인", f"{F} 최종"],
            ["입력", "raw 좌표 99 × 30프레임", S.get("final_input", ef["setting"])],
            ["라벨", "4클래스, 모든 창에 영상 라벨", "5클래스 (guard + 펀치 구간 규칙)"],
            ["모델", "ActionMLP", ef["model_desc"]],
            ["CV macro-F1", cv(e0), cv(ef)],
            ["CV 정확도", f"{e0['cv_acc']:.3f}", f"{ef['cv_acc']:.3f}"]]
    table(sl, rows, LEFT, CONTENT_TOP + 4, 470, col_w=[1.1, 2.1, 2.6], size=11, row_h=34, bold_first_col=True,
          highlight_rows=(4,))
    cats = ["jab", "cross", "hook", "uppercut"]
    bar_chart(sl, 540, CONTENT_TOP, 380, 230, cats,
              [("E0", [e0["f1"].get(c) or 0 for c in cats]), (F, [ef["f1"].get(c) or 0 for c in cats])],
              title="펀치 클래스별 F1 (k-fold 전체 예측)", colors=[RGBColor(0xC3, 0xC9, 0xD1), BLUE], max_val=1.0)
    text(sl, LEFT, 330, 470, 80, S.get("base_msg", ""), size=12)
    T = load_test(root)
    if T is None:
        todo(sl, 540, 360, 380, 140, "테스트(내 영상) 비교: 창·프레임·펀치 단위 정확도, macro-F1\n(tools/run_test_demo.py eval → results/test_summary.md)")
    else:
        after_exam(sl)
        t0, tf = T["E0"]["test"], T[F]["test"]
        d0, df = T["E0"]["demo"] or {}, T[F]["demo"] or {}
        q0, qf = T["E0"]["demo45"] or {}, T[F]["demo45"] or {}
        n_t, n_d = sum(int(r["n_events_true"]) for r in T["per_video"]), sum(int(r["n_events_true"]) for r in T["demo_video"])
        n_q = sum(int(r["n_events_true"]) for r in T["demo45_video"])
        g = lambda m, *k: f2(_dig(m, *k))  # noqa: E731
        rows = [["테스트 (내 영상, 처음 봄)", "E0", F],
                ["창 macro-F1 (R1 정면)", g(t0, "window", "macro_f1"), g(tf, "window", "macro_f1")],
                ["프레임 정확도", g(t0, "frame", "accuracy"), g(tf, "frame", "accuracy")],
                [f"펀치 단위 정확도 ({n_t}개)", g(t0, "event", "accuracy"), g(tf, "event", "accuracy")],
                [f"데모 정면 펀치 단위 ({n_d}개, 콤비)", g(d0, "event", "accuracy"), g(df, "event", "accuracy")]]
        if T["demo45_video"]:
            rows.append([f"데모 45° 펀치 단위 ({n_q}개, 콤비)", g(q0, "event", "accuracy"), g(qf, "event", "accuracy")])
        table(sl, rows, 540, 350, 380, col_w=[2.4, 0.8, 0.8], size=10, row_h=21, bold_first_col=True,
              highlight_rows=(1,), align=["l", "c", "c"])
        text(sl, 540, 480, 380, 40, "모델은 CV 로만 골랐고 테스트는 고른 뒤 한 번 실행. 창 정확도는 guard 가 대부분이라 펀치 단위를 같이 본다",
             size=9, color=MUTED)
    notes(sl, "E0 은 영상 라벨이라 guard 가 없는 4클래스다. 클래스 수가 달라 macro-F1 을 그대로 비교하면 E0 에 유리할 수 있어 펀치 클래스별 F1 도 함께 보였다.")


def s_model(deck, S):
    E, F = S["exps"], S["final"]
    e = E[F]
    sl = deck.slide(SEC2, "최종 모델의 입력 텐서 · 구조 · 하이퍼파라미터")
    shp = e.get("input_shape") or []
    T, Dd = (shp[-2], shp[-1]) if len(shp) >= 2 else (30, 107)
    # 입력 그림
    box(sl, LEFT, CONTENT_TOP + 4, 200, 120, fill=LIGHT)
    text(sl, LEFT + 6, CONTENT_TOP + 10, 188, 110, [
        ("입력 (B, T, D)", {"bold": True, "color": BLUE, "size": 13}),
        (f"T = {T} 프레임 (1초, 30fps)", {"size": 12}),
        (f"D = {Dd} = 33관절×xyz" + (" + 8" if Dd == 107 else ""), {"size": 12}),
        ("p1_2 정규화 뒤 좌표 (골반 원점, 몸통 길이 1)", {"size": 10, "color": MUTED}),
    ])
    arrow(sl, LEFT + 206, CONTENT_TOP + 56, 18, 16)
    layers = e.get("layers") or []
    x = LEFT + 230
    lw = (WIDTH - 230 - 18 * (len(layers) - 1)) / max(1, len(layers))
    for i, (h, sub) in enumerate(layers):
        box(sl, x, CONTENT_TOP + 4, lw, 120, fill=BLUE if i == len(layers) - 1 else GREY_BG)
        text(sl, x + 4, CONTENT_TOP + 10, lw - 8, 110, [
            (h, {"bold": True, "size": 12, "color": WHITE if i == len(layers) - 1 else BLUE}),
            (sub, {"size": 10, "color": WHITE if i == len(layers) - 1 else TEXT})])
        if i < len(layers) - 1:
            arrow(sl, x + lw + 2, CONTENT_TOP + 56, 14, 16)
        x += lw + 18
    ta = e.get("train_args") or {}
    rows = [["하이퍼파라미터", "값", "근거"],
            ["optimizer / lr", f"Adam / {ta.get('lr', 0.001)}", "원본 베이스라인과 같게 (바꾼 것만 비교)"],
            ["batch / epoch", f"{ta.get('batch', 16)} / {ta.get('epochs', 30)}", "고정 epoch, 마지막 모델 사용 (검증으로 고르지 않음)"],
            ["loss", "CrossEntropy" + (" + 클래스 가중치" if ta.get("class_weight") else ""), S.get("loss_reason", "")],
            ["파라미터 수", f"{e.get('n_params', 0):,}", "학습 창 약 2천 개 → 작은 모델"],
            ["창 / stride", "30 / 15 프레임", "stride = 창/2 → 창 가운데 영역이 시간축을 빈틈없이 나눔"]]
    table(sl, rows, LEFT, 268, WIDTH, col_w=[1.3, 1.6, 4.5], size=11, row_h=34, bold_first_col=True)


# ---------------------------------------------------------------------------
def s_confusion(deck, S, root):
    F = S["final"]
    sl = deck.slide(SEC3, S.get("cm_title", "혼동 행렬: 가장 많이 헷갈린 쌍"))
    image(sl, root / f"results/failure_analysis/{F}_confusion_norm.png", LEFT, CONTENT_TOP - 4, h=330)
    text(sl, 450, CONTENT_TOP, 470, 400, S.get("cm_msg", []), size=12)


def s_where(deck, S, root):
    F = S["final"]
    sl = deck.slide(SEC3, S.get("where_title", "어디서 실패하나: 사람 · 각도 · 자세"))
    image(sl, root / f"results/failure_analysis/{F}_by_person.png", LEFT, CONTENT_TOP - 4, w=470)
    text(sl, 530, CONTENT_TOP, 390, 400, S.get("where_msg", []), size=12)


def s_rewatch(deck, S, root):
    sl = deck.slide(SEC3, S.get("rewatch_title", "틀린 창을 다시 보기: 데이터 쪽 원인 vs 모델 쪽 원인"))
    figs = S.get("rewatch_figs", [])
    for i, (fig, cap) in enumerate(figs[:2]):
        y = CONTENT_TOP - 8 + i * 200
        image(sl, root / fig, LEFT - 10, y, w=470)
        text(sl, 520, y + 14, 400, 186, cap, size=11)


def s_other_conditions(deck, S, root):
    sl = deck.slide(SEC3, "다른 사람 · 각도 · 환경에서는 어디서 실패할까")
    T = load_test(root)
    if T is None:
        text(sl, LEFT, CONTENT_TOP, 450, 400, S.get("predict_msg", []), size=12)
        todo(sl, 520, CONTENT_TOP + 4, 400, 180, "테스트 조건별 정확도 (front / side / 45 / southpaw)\n예측이 맞았는지 확인 → results/test_summary.md")
        todo(sl, 520, 310, 400, 190, "테스트 혼동 행렬 + 펀치 횟수 (정답 vs 예측)\nresults/<final>/test_final/confusion_window.png, per_video.csv")
        return
    after_exam(sl)
    F = T["final"]
    tf, df, qf = T[F]["test"], T[F]["demo"] or {}, T[F]["demo45"] or {}
    pc = _dig(tf, "window", "per_class") or {}
    rec = lambda c: f2(_dig(pc, c, "recall"))  # noqa: E731
    pv = {r["class"]: r for r in T["per_video"]}
    hit = lambda c: (round(float(pv[c]["event_acc"]) * int(pv[c]["n_events_true"])), int(pv[c]["n_events_true"]))  # noqa: E731
    det_min = min(float(r["detection_rate"]) for v, r in T["det"].items() if "_me_" in v)
    dd = (T["demo_video"] or [None])[0], _dig(T[F]["demo"], "event", "per_class") or {}
    qd = (T["demo45_video"] or [None])[0], _dig(T[F]["demo45"], "event", "per_class") or {}

    def dh(d, c):   # 데모 펀치 단위 맞힘 수 (recall × 정답 수)
        v, pc_ = d
        if not v:
            return "–"
        n = int(v["true_" + c])
        return f"{round((_dig(pc_, c, 'recall') or 0) * n)}/{n}"
    # 왼쪽: 평가 전에 쓴 예측 (그대로) → 테스트로 확인
    msg = S.get("predict_msg", [])[:1] + [
        ("평가 전 예측 → 테스트로 확인 (R1 정면만 촬영)", {"bold": True, "color": BLUE, "size": 12}),
        (f"정면이 가장 잘 맞을 것 → 정면 창 정확도 {f2(_dig(tf, 'window', 'by_view', 'front', 'accuracy'))}. "
         "측면·45°·southpaw 는 촬영하지 못해 k-fold 결과(0.71 / 0.57 / 0.52)로만 남음", {"bullet": True, "size": 11}),
        (f"cross 가 약할 것 → 맞음: 창 recall {rec('cross')}, 펀치 {hit('cross')[0]}/{hit('cross')[1]}. "
         f"jab 도 {hit('jab')[0]}/{hit('jab')[1]}: 정면에서는 팔이 카메라 쪽(깊이)으로 뻗어 2D 로 거의 안 보임", {"bullet": True, "size": 11}),
        (f"hook 이 약할 것 → 틀림: 펀치 {hit('hook')[0]}/{hit('hook')[1]} (팔이 옆으로 움직여 정면에서 잘 보임)", {"bullet": True, "size": 11}),
        (f"집에서 검출률이 떨어질 것 → 틀림: 세로 전신 촬영으로 {det_min * 100:.0f}%", {"bullet": True, "size": 11}),
        (f"데모(콤비)는 더 낮을 것 → 맞음: 정면 펀치 단위 {f2(_dig(df, 'event', 'accuracy'))} "
         f"(테스트 {f2(_dig(tf, 'event', 'accuracy'))})", {"bullet": True, "size": 11}),
        ("정면 jab 을 놓치는 게 각도 때문인지 확인 (45° 데모)", {"bold": True, "color": BLUE, "size": 12}),
        (f"손목이 가드에서 벗어난 거리(÷어깨 폭) 중앙값: 내 정면 jab {S.get('amp_front', '0.31~0.40')} vs 학습 YouTube 정면 "
         f"{S.get('amp_yt', '1.20')}. 같은 콤비를 45°로 찍으니 {S.get('amp_45', '0.99')} → jab {dh(qd, 'jab')}"
         f" (정면 {dh(dd, 'jab')}), 펀치 단위 {f2(_dig(qf, 'event', 'accuracy'))}", {"bullet": True, "size": 11}),
        (f"대신 hook 은 {dh(qd, 'hook')} (정면 {dh(dd, 'hook')}) 로 떨어짐 = k-fold 에서도 45° hook recall 0.14. "
         "각도마다 잘 보이는 펀치가 다르다", {"bullet": True, "size": 11}),
    ]
    text(sl, LEFT, CONTENT_TOP - 4, 470, 420, msg, size=11, spacing=2)
    image(sl, root / f"results/{F}/test_final/confusion_window.png", 540, CONTENT_TOP - 2, h=200)
    rows = [["맞힌 펀치", "R1 테스트", "데모 정면", "데모 45°"]] + [
        [c, f"{hit(c)[0]}/{hit(c)[1]}", dh(dd, c), dh(qd, c)] for c in ["jab", "cross", "hook", "uppercut"] if c in pv]
    table(sl, rows, 520, 318, 400, col_w=[1.2, 1, 1, 1], size=10, row_h=22, align=["l", "r", "r", "r"])
    text(sl, 520, 432, 400, 80, "테스트·정면 데모에서 놓친 펀치는 거의 모두 guard 로 예측 = '펀치가 있는지'를 못 잡음. "
         "45° 에서는 펀치는 잡지만 hook 을 jab 으로 (손이 화면 옆으로 뻗어 보임). 모델은 그대로, 촬영 각도만 바꿈",
         size=10, color=MUTED)


def s_fix(deck, S, root):
    sl = deck.slide(SEC3, "시간이 더 있다면: 실패 원인별 해결 방안")
    rows = [["실패 원인", "근거", "해결 방안"]] + S.get("fix_rows", [])
    T = load_test(root)
    hl = ()
    if T is not None:
        after_exam(sl)
        pv = {r["class"]: r for r in T["per_video"]}
        hit = lambda c: f"{round(float(pv[c]['event_acc']) * int(pv[c]['n_events_true']))}/{pv[c]['n_events_true']}"  # noqa: E731
        def dhit(key, vkey, c):
            v = T[vkey][0] if T[vkey] else None
            if not v:
                return "–"
            pc_ = _dig(T[T["final"]][key], "event", "per_class") or {}
            return f"{round((_dig(pc_, c, 'recall') or 0) * int(v['true_' + c]))}/{v['true_' + c]}"
        rows.append(["(평가 이후) 정면에서는 팔을 뻗어도 2D 로 거의 안 보여 jab 을 guard 로 놓침",
                     f"정면 jab: 테스트 {hit('jab')}, 데모 {dhit('demo', 'demo_video', 'jab')} → 같은 콤비 45° 데모 "
                     f"{dhit('demo45', 'demo45_video', 'jab')}. 대신 45° hook {dhit('demo45', 'demo45_video', 'hook')}",
                     "카메라를 비스듬히(45°) 두도록 안내, 깊이(z) 방향 손목 속도·팔 길이 변화 특징 추가, "
                     "정면 jab·45° hook 학습 영상 늘리기"])
        hl = (len(rows) - 1,)
    table(sl, rows, LEFT, CONTENT_TOP + 4, WIDTH, col_w=[2, 3, 4], size=11, row_h=52 if T is None else 46,
          bold_first_col=True, highlight_rows=hl)


def s_vis(deck, S, root):
    sl = deck.slide(SEC3, "시각화: 무엇을 분류하는지, 언제 틀리는지, 얼마나 확신하는지")
    rows = [["보여야 하는 것", "오버레이 영상 (p4)", "타임라인 그림 (p4)"],
            ["무엇을 분류하나", "영상 위 2D 뼈대 + 예측 라벨(클래스 색) + 클래스별 펀치 횟수", "맨 위 줄: 정답 라벨, 둘째 줄: 예측 라벨 (클래스 색)"],
            ["언제 틀리나", "정답과 다르면 화면에 빨간 테두리 + 정답 라벨 표시", "틀린 구간을 빨간색으로 표시"],
            ["확신도", "클래스별 확률 막대 (5개 창 이동평균)", "클래스별 확률 곡선"]]
    table(sl, rows, LEFT, CONTENT_TOP + 4, 470, col_w=[1.2, 2.6, 2.2], size=11, row_h=56, bold_first_col=True)
    text(sl, LEFT, 360, 470, 140, [
        ("프레임별 라벨로 바꾼 이유", {"bold": True, "color": BLUE, "size": 13}),
        ("원본 p4 는 영상 하나에 라벨 하나. 섀도복싱은 한 영상 안에 가드와 여러 펀치가 번갈아 나와서 stride 3 프레임 창 + 이동평균으로 프레임마다 라벨을 낸다", {"size": 12}),
    ])
    T = load_test(root)
    fig = root / "report/figures"
    if T is None or not (fig / "demo_ok.png").exists():
        todo(sl, 530, CONTENT_TOP + 4, 390, 190, "데모 오버레이 캡처 2장\n(맞은 장면 1 + 틀린 장면 1, 빨간 테두리)")
        todo(sl, 530, 320, 390, 180, "데모 타임라인 그림\nresults/<final>/predict_final/combo_demo_timeline.png")
        return
    after_exam(sl)
    F = T["final"]
    dv = T["demo_video"][0]
    text(sl, 520, CONTENT_TOP - 6, 400, 18, f"R5 정면 데모 타임라인 ({F}): 위 정답 · 가운데 예측 · 아래 확률, 빨강 = 틀림",
         size=10, bold=True, color=BLUE)
    image(sl, root / f"results/{F}/predict_final/combo_demo_timeline.png", 520, CONTENT_TOP + 12, w=400)
    image(sl, fig / "demo_ok.png", 520, 286, w=196)
    image(sl, fig / "demo_fail.png", 724, 286, w=196)
    text(sl, 520, 428, 400, 84, [
        (f"제출 데모 = 정면({float(dv['frame_acc']):.2f} 프레임 정확도) + 45°"
         + (f"({float(T['demo45_video'][0]['frame_acc']):.2f})" if T["demo45_video"] else "")
         + " 두 콤비를 이어 붙인 2분 영상 (tools/join_demos.py)", {"size": 10}),
        ("영상 캡처 대신 키포인트 뼈대로 그림 (위 정면, 아래 위에서 본 모습). 오버레이 영상(얼굴 흐림, 소리 없음, H.264)은 따로 제출, 저장소에는 올리지 않음",
         {"size": 9, "color": MUTED}),
    ])


# ---------------------------------------------------------------------------
def s_repro(deck, S, root):
    sl = deck.slide(SEC4, "재현성: README 만 보고 p1_2 부터 다시 실행")
    text(sl, LEFT, CONTENT_TOP, 430, 120, [
        ("GitHub 레포", {"bold": True, "color": BLUE, "size": 14}),
        ("주소: https://github.com/gomdoris19-ux/ai_ml_pj", {"size": 12, "bold": True, "color": INK}),
        ("올린 것: 코드 · 학습된 모델(checkpoints/) · 키포인트(data/raw_keypoints/) · 라벨(data/annotations/, sources.csv) · 결과 그림·지표 · README · requirements.txt", {"size": 12}),
        ("올리지 않은 것: 원본·데모 영상, YouTube 화면 캡처 (.gitignore)", {"size": 12}),
    ])
    code = ("# Python 3.10\n"
            "pip install -r requirements.txt\n\n"
            "# 재실행 순서 (영상 없이 키포인트부터)\n"
            "python run_experiments.py   # E0~E13 (p1_2→p2→p3)\n"
            "# 최종 모델만:\n"
            "python scripts/p1_2_post_processing.py \\\n    --no-yaw --out interp_resample_scale_mirror\n"
            f"python scripts/p2_create_dataset.py --exp {S['final']} \\\n    --processed interp_resample_scale_mirror --features shoulder\n"
            f"python scripts/p3_train_mlp.py --exp {S['final']} --model cnn --cv --final\n\n"
            "# 테스트·데모 (내 영상이 있을 때)\n"
            "python tools/run_test_demo.py prep --date YYYY-MM-DD\n"
            "python tools/run_test_demo.py eval")
    tb = text(sl, 490, CONTENT_TOP - 4, 430, 280, code, size=10, color=RGBColor(0xE6, 0xED, 0xF3),
              fill=INK, margin=10)
    for p in tb.text_frame.paragraphs:
        for r in p.runs:
            r.font.name = "Consolas"
    rows = [["README 항목 (가이드)", "위치"],
            ["1  Python 버전 + 설치", "README 1절"],
            ["2  학습 명령", "README 3절 (베이스라인 E0, 최종 모델)"],
            ["3  데모 실행", "README 4절 (run_test_demo.py, p4 --gt)"],
            ["4  결과 요약", "README 5절 (실험 표 + 테스트·데모 결과)" if load_test(root) else "README 5절 (실험 표, 테스트는 촬영 후)"]]
    table(sl, rows, LEFT, 250, 430, col_w=[1.6, 2.4], size=11, row_h=28)
    text(sl, 490, 400, 430, 115, [
        ("재현 확인 (실험 중 찾은 버그)", {"bold": True, "color": BLUE, "size": 13}),
        ("같은 seed 로 다시 돌린 E8 이 0.428 → 0.439. 원인: 자동 펀치 라벨(14개 영상)이 마지막에 실행한 전처리 변형에 따라 달라짐 → 검출을 변형 전 좌표로 고정하고 E0~E13 을 다시 실행", {"size": 11}),
        ("고친 뒤 E3 를 다시 학습: fold 5개의 F1 이 소수 6자리까지 같음 (CPU 1스레드·seed 42 고정)", {"size": 11}),
    ])


# ---------------------------------------------------------------------------
def build(deck, S, root):
    if "story" not in S:
        return
    st = S["story"]
    s_eval(deck, S)
    s_exp_table(deck, S, st["table1"], "1/2")
    s_exp_table(deck, S, st["table2"], "2/2")
    s_exp_chart(deck, S)
    s_problem_shrank(deck, S)
    s_final_vs_base(deck, S, root)
    s_model(deck, S)
    s_confusion(deck, S, root)
    s_where(deck, S, root)
    s_rewatch(deck, S, root)
    s_other_conditions(deck, S, root)
    s_fix(deck, S, root)
    s_vis(deck, S, root)
    s_repro(deck, S, root)
