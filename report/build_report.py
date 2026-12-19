"""기술 보고서 만들기: report/stats.json + 그림 → report/Final_Report_draft.pptx
(과제 템플릿 report/template/Final_Project_Report_Template.pptx 위에 만듦. 템플릿은 git 에 없으며, 없으면 빈 슬라이드로 만든다)

  (python-pptx 가 있는 python) report/build_report.py

수치는 모두 stats.json 에서 읽는다 (report/make_stats.py 가 만듦). 테스트·데모 수치는 촬영 후 채울 칸으로 둔다.
"""
import sys
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from pptx_helpers import (Deck, text, box, arrow, image, table, bar_chart, todo, notes, fill_bg, circle,  # noqa: E402
                          after_exam, load_test,
                          BLUE, ACCENT, INK, SOFT, TEXT, MUTED, LIGHT, WARN, GOOD, GREY_BG, WHITE, LEFT, WIDTH,
                          CONTENT_TOP)
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.util import Pt  # noqa: E402

OUT = HERE / "Final_Report_draft.pptx"
S = json.load(open(HERE / "stats.json", encoding="utf-8"))
D, E, FINAL = S["dataset"], S["exps"], S["final"]
FIG = HERE / "figures"
RES = ROOT / "results"

SEC1, SEC2, SEC3, SEC4 = ("01  데이터셋  Dataset", "02  모델과 실험  Model & Experiments",
                          "03  분석과 시각화  Analysis & Visualization", "04  재현성  Reproducibility")
CLS = ["guard", "jab", "cross", "hook", "uppercut"]


def f3(x):
    return "–" if x is None else f"{x:.3f}"


def f2(x):
    return "–" if x is None else f"{x:.2f}"


# ============================================================================
# 표지
# ============================================================================
def cover(deck):
    s = deck.cover
    if deck.tpl:   # 템플릿 표지('Final Project / 기술 보고서 Technical Report') 아래에 주제·이름
        light = RGBColor(0xD6, 0xE6, 0xF5)
        text(s, 53, 330, 760, 44, "카메라 한 대로 섀도복싱 펀치 분류", size=28, bold=True, color=WHITE, margin=0)
        text(s, 53, 378, 760, 44, [("MediaPipe 3D 키포인트 시퀀스 → 1D-CNN 으로 가드 · 잽 · 크로스 · 훅 · 어퍼컷 다섯 동작을 구분하고,", {}),
                                   ("처음 보는 사람에 대해 얼마나 맞히는지 · 어디서 틀리는지를 분석", {})],
             size=13, color=light, margin=0, spacing=2)
        fin, base = E.get(FINAL, {}), E.get("E0", {})
        if fin.get("cv_f1") is not None and base.get("cv_f1") is not None:
            text(s, 53, 432, 760, 22, [[("CV macro-F1 (사람 단위 5-fold)   ", {"color": light}),
                                        (f"베이스라인 MLP {base['cv_f1']:.3f} → 최종 1D-CNN ", {"color": light}),
                                        (f"{fin['cv_f1']:.3f}", {"bold": True, "color": WHITE})]], size=12, margin=0)
        text(s, 53, 478, 760, 26, [[("20195340  김민", {"bold": True, "color": WHITE}),
                                    ("    중앙대학교 · 인공지능과 머신러닝", {"color": light})]], size=15, margin=0)
        return
    fill_bg(s, INK)
    text(s, 60, 70, 600, 24, [[("FINAL PROJECT", {"bold": True, "color": ACCENT}),
                                ("   인공지능과 머신러닝 · 기술 보고서", {"color": RGBColor(0xC9, 0xD1, 0xDE)})]], size=13, margin=0)
    text(s, 60, 112, 560, 130, [("카메라 한 대로", {}), ("섀도복싱 펀치 분류", {})],
         size=40, bold=True, color=WHITE, margin=0, spacing=2)
    text(s, 60, 252, 540, 50, [("MediaPipe 3D 키포인트 시퀀스 → 1D-CNN 으로 다섯 동작을 구분하고,", {}),
                               ("처음 보는 사람에 대해 얼마나 맞히는지 · 어디서 틀리는지를 분석", {})],
         size=14, color=RGBColor(0xC9, 0xD1, 0xDE), margin=0, spacing=2)
    text(s, 60, 440, 500, 40, [[("20195340  김민", {"bold": True, "color": WHITE}),
                                ("    중앙대학교", {"color": RGBColor(0xC9, 0xD1, 0xDE)})]], size=15, margin=0)
    # 오른쪽: 다섯 클래스 (원 = 이 보고서의 표시)
    labels = [("guard", "가드 자세"), ("jab", "앞손 스트레이트"), ("cross", "뒷손 스트레이트"),
              ("hook", "옆으로 휘두름"), ("uppercut", "아래에서 위로")]
    y0 = 92
    for i, (en, ko) in enumerate(labels):
        y = y0 + i * 64
        box(s, 640, y, 260, 52, fill=RGBColor(0x2B, 0x38, 0x56))
        circle(s, 652, y + 10, 32, ACCENT if i else RGBColor(0x6B, 0x78, 0x93), str(i), size=13)
        text(s, 696, y + 6, 200, 42, [(en, {"bold": True, "color": WHITE, "size": 15}),
                                      (ko, {"color": RGBColor(0xC9, 0xD1, 0xDE), "size": 11})], margin=0, spacing=0)
    fin = E.get(FINAL, {})
    base = E.get("E0", {})
    if fin.get("cv_f1") is not None and base.get("cv_f1") is not None:
        text(s, 640, 418, 260, 60, [[("CV macro-F1  ", {"color": RGBColor(0xC9, 0xD1, 0xDE), "size": 12}),
                                     (f"{base['cv_f1']:.3f} → ", {"color": RGBColor(0xC9, 0xD1, 0xDE), "size": 16}),
                                     (f"{fin['cv_f1']:.3f}", {"bold": True, "color": ACCENT, "size": 22})],
                                    ("베이스라인 MLP → 최종 1D-CNN (사람 단위 5-fold)", {"color": RGBColor(0x9A, 0xA5, 0xB8), "size": 10})],
             margin=0, spacing=0)


SECTIONS = [("01", "데이터셋", "Dataset", "문제와 라벨 · 데이터 획득 · 어려움과 해결 · 데이터 구성 · 전처리 · 테스트 독립성"),
            ("02", "모델과 실험", "Model & Experiments", "평가 기준 · 실험 표 · 결과 · 최종 모델 vs 베이스라인 · 구조"),
            ("03", "분석과 시각화", "Analysis & Visualization", "혼동 행렬 · 실패 위치 · 틀린 창 다시 보기 · 다른 조건 · 해결 방안 · 시각화"),
            ("04", "재현성", "Reproducibility", "GitHub 레포 · README · 재실행 순서 · 재현 확인")]


def contents(deck):
    s = deck.contents
    pages = {}
    for sec, sl in zip(deck._sections, deck._new):
        pages.setdefault(sec, []).append(deck.page(sl))
    if deck.tpl:   # 템플릿 구성 슬라이드: 절 목록은 그대로, 맨 아래 안내 문구를 쪽 번호로 바꿈
        boxes = sorted([sh for sh in s.shapes if sh.has_text_frame and sh.top.pt > 100], key=lambda sh: sh.top)
        note = boxes[-1]
        rng = lambda pg: (f"{pg[0]}–{pg[-1]}쪽" if len(pg) > 1 else f"{pg[0]}쪽") if pg else ""  # noqa: E731
        tf = note.text_frame
        for p in list(tf.paragraphs):
            p._p.getparent().remove(p._p)
        line = [(f"{num} {ko} {rng(pages.get(num, []))}", {"bold": True, "color": ACCENT}) for num, ko, _, _ in SECTIONS]
        para = tf._txBody.add_p()
        from pptx.text.text import _Paragraph
        p1 = _Paragraph(para, tf)
        for i, (t, o) in enumerate(line):
            r = p1.add_run()
            r.text = ("    " if i else "") + t
            r.font.size = Pt(12.5)
            r.font.bold = True
            r.font.color.rgb = ACCENT
        p2 = _Paragraph(tf._txBody.add_p(), tf)
        r = p2.add_run()
        r.text = "코드 · 모델 · 키포인트 · 결과: https://github.com/gomdoris19-ux/ai_ml_pj"
        r.font.size = Pt(12)
        r.font.color.rgb = TEXT
        return
    text(s, LEFT, 24, 700, 22, [[("CONTENTS", {"bold": True, "color": ACCENT})]], size=11, margin=0)
    text(s, LEFT, 44, 820, 44, "구성", size=24, bold=True, color=INK, margin=0, anchor="m")
    circle(s, 888, 24, 32, INK, "2", size=11)
    w, gap = 205, 20
    for i, (num, ko, en, items) in enumerate(SECTIONS):
        x = LEFT + i * (w + gap)
        box(s, x, CONTENT_TOP + 8, w, 360, fill=GREY_BG)
        pg = pages.get(num, [])
        text(s, x + 18, CONTENT_TOP + 26, w - 36, 60, num, size=40, bold=True, color=ACCENT, margin=0)
        text(s, x + 18, CONTENT_TOP + 92, w - 36, 60, [(ko, {"bold": True, "color": INK, "size": 19}),
                                                      (en, {"color": MUTED, "size": 11})], margin=0, spacing=2)
        text(s, x + 18, CONTENT_TOP + 160, w - 36, 160,
             [(it, {"bullet": True}) for it in items.split(" · ")], size=12, color=TEXT, margin=0, spacing=5)
        if pg:
            text(s, x + 18, CONTENT_TOP + 330, w - 36, 22, (f"{pg[0]}–{pg[-1]}쪽" if len(pg) > 1 else f"{pg[0]}쪽"), size=11, bold=True, color=MUTED, margin=0)


def thanks(deck, s):
    if deck.tpl:   # 템플릿 감사 슬라이드 그대로
        return
    fill_bg(s, INK)
    text(s, 60, 190, 600, 70, "감사합니다", size=44, bold=True, color=WHITE, margin=0)
    text(s, 60, 262, 600, 30, "Thank you", size=18, color=ACCENT, bold=True, margin=0)
    text(s, 60, 440, 840, 40, [[("코드 · 모델 · 결과   ", {"color": RGBColor(0x9A, 0xA5, 0xB8)}),
                                ("https://github.com/gomdoris19-ux/ai_ml_pj", {"color": WHITE, "bold": True})]], size=13, margin=0)
    for i, c in enumerate(CLS):
        x = 640 + i * 56
        circle(s, x + 8, 200, 34, ACCENT if i else RGBColor(0x6B, 0x78, 0x93), str(i), size=12)
        text(s, x - 6, 240, 62, 18, c, size=10, color=RGBColor(0xC9, 0xD1, 0xDE), align="c", margin=0)


# ============================================================================
# 01 데이터셋
# ============================================================================
def s_problem(deck):
    sl = deck.slide(SEC1, "문제와 라벨: 혼자 하는 섀도복싱을 기록하고 싶다")
    text(sl, LEFT, CONTENT_TOP, 300, 200, [
        ("왜 이 문제인가", {"bold": True, "color": BLUE, "size": 15}),
        ("섀도복싱은 상대·코치 없이 혼자 하는 연습이라 무엇을 몇 번 쳤는지 남지 않는다", {"bullet": True}),
        ("휴대폰 카메라 하나로 펀치 종류와 횟수를 기록하면, 한쪽 손·한 종류에 치우친 연습을 바로 볼 수 있다", {"bullet": True}),
        ("재미: 펀치 종류마다 몸 쓰는 방식(어깨 회전, 팔꿈치 각도, 무릎)이 달라 3D 키포인트로 구분할 수 있는지가 흥미로운 지점", {"bullet": True}),
    ], size=13)
    text(sl, LEFT, 318, 300, 190, [
        ("왜 이 다섯 라벨인가", {"bold": True, "color": BLUE, "size": 15}),
        ("권투 기본 펀치 4종 = 모든 콤비네이션의 단위 (번호 1~6 도 이 넷의 앞손·뒷손)", {"bullet": True}),
        ("guard 추가: 펀치는 약 0.3초인데 입력 창은 1초 → 펀치 영상의 창 대부분이 가드 자세. guard 없이 4클래스로 두면 가드 자세에 펀치 라벨이 붙는다 (E0 → E1 에서 확인)", {"bullet": True}),
    ], size=13)
    rows = [["라벨", "정답 기준 (orthodox 기준, southpaw 는 좌우 반대)", "애매한 경우"],
            ["guard", "창 안에 펀치 구간 프레임이 하나도 없음", "말하기·손짓·스텝 연습 → other (창 버림)"],
            ["jab", "앞손을 곧게 뻗고 바로 돌아옴", "앞손 몸통 스트레이트도 jab"],
            ["cross", "뒷손 스트레이트, 허리·뒷어깨가 크게 돎", "잽·크로스 구분이 안 되는 각도 → 그 영상 제외"],
            ["hook", "팔꿈치를 굽힌 채 옆에서 수평으로 휘두름", "세미 어퍼컷·바디 훅 → 제외"],
            ["uppercut", "아래에서 위로 올려 침 (무릎을 굽혔다 폄)", "손 높이가 애매한 시범 동작 → skip"],
            ["창 규칙", "펀치 피크가 창 가운데 절반 → 그 펀치 / 펀치 없음 → guard", "펀치가 창 가장자리에 걸침 → 버림"]]
    table(sl, rows, 360, CONTENT_TOP + 4, 560, col_w=[1.1, 3.2, 2.9], size=11, row_h=44, bold_first_col=True,
          highlight_rows=(6,))
    notes(sl, "라벨 정의와 애매한 경우의 처리. 애매한 피크는 모두 other 로 남겨 그 창을 학습에서 뺐다 (정밀도 우선).")


def s_acquisition(deck):
    sl = deck.slide(SEC1, "데이터 획득: YouTube 강습 영상 83개 후보에서 23개 영상·103구간")
    # 깔때기
    steps = [("후보 목록", "83개", "검색: shadow boxing follow along,\n펀치별 강습 · 전신·고정 여부 표시"),
             ("받음", "54개", "61개를 골라 직접 다운로드\n(로그인·봇 확인은 우회하지 않음)\n비공개·삭제 7개"),
             ("자동 선별", "구간 제안", "screen_candidates.py:\n한 사람·전신·고정 카메라 ·\n펀치 피크 5개 이상인 5초+ 구간"),
             ("눈으로 확인", f"{D['n_videos']}개 영상", f"{D['n_segments']}구간 · {D['n_persons']}명\n두 사람·말하기·틀린 시범 제외")]
    x, w, gap = LEFT, 205, 20
    for i, (h, big, sub) in enumerate(steps):
        bx = x + i * (w + gap)
        box(sl, bx, CONTENT_TOP + 4, w, 120, fill=LIGHT if i < 3 else BLUE)
        col = BLUE if i < 3 else WHITE
        text(sl, bx + 8, CONTENT_TOP + 10, w - 16, 112, [
            (h, {"size": 12, "color": col if i < 3 else WHITE, "bold": True}),
            (big, {"size": 22, "bold": True, "color": col}),
            (sub, {"size": 10, "color": TEXT if i < 3 else WHITE})], margin=2)
        if i < 3:
            arrow(sl, bx + w + 3, CONTENT_TOP + 56, 14, 16)
    # 1차 → 2차
    text(sl, LEFT, 262, 430, 250, [
        ("1차 → 2차: 부족한 클래스를 보고 다시 모음", {"bold": True, "color": BLUE, "size": 15}),
        ("1차 17개 영상으로 세어 보니 hook 5명, uppercut 3명, southpaw 0명 → 사람 단위 5-fold 의 검증 fold 에 1~2명뿐이라 점수가 한 사람에 좌우됨", {"bullet": True}),
        ("2차는 훅·어퍼컷 강습 26개만 골라 받음 → hook 8명, uppercut 6명, southpaw 1명(13구간)", {"bullet": True}),
        ("한 펀치만 반복하는 영상이 적어서, 여러 펀치가 섞인 따라하기·강습 구간(mixed)도 펀치마다 라벨을 달아 사용", {"bullet": True}),
    ], size=13)
    rows = [["제외 이유 (2차 22개 중 15개)", "개수"],
            ["쓸 구간이 없음 (컷 전환·상반신만·줌)", "8"],
            ["두 사람이 함께 나옴", "2"],
            ["말하기·느린 시범뿐", "3"],
            ["45° 샌드백: stance 판정 불가", "1"],
            ["세미 어퍼컷·바디 샷 (라벨 정의 밖)", "1"]]
    table(sl, rows, 500, 268, 420, col_w=[4, 1], size=12, row_h=26, align=["l", "c"])
    text(sl, 500, 432, 420, 70, "제외 이유는 docs/youtube_candidates.csv 와 영상수집_가이드.md 5절 수집 기록에 영상마다 남겼다",
         size=11, color=MUTED)


def s_difficulties(deck):
    sl = deck.slide(SEC1, "어려움과 해결: 라벨은 자동 검출 + 사람 확인")
    rows = [["어려움", "시도·해결", "결과"],
            ["한 펀치만 반복하는 영상이 부족", "따라하기·강습 구간(mixed)도 사용: p1_2 가 손목 신호 피크로 펀치를 찾고, 펀치마다 라벨", "클래스별 펀치 116~517개"],
            ["강습 제목 기준 규칙 라벨이 틀림", "'훅 강습'에도 잽·가드·설명 동작이 섞임 → 피크 순간 프레임 시트를 보고 하나씩 --set 으로 수정, 애매하면 other", "2차 51구간 전부 확인"],
            ["팔 모양으로 자동 분류 시도", "팔꿈치 각도·높이 규칙으로 훅/어퍼컷 필터 → 잽의 31%가 훅 필터를 통과 (분포가 겹침)", "자동 분류 포기, 사람 확인"],
            ["거울 모드 따라하기 영상", "영상 속 stance 와 실제가 반대 → 키포인트로 판정 (몸 앞쪽에 있는 발, check_stance.py)", "southpaw 13구간 확인"],
            ["같은 강사가 다른 영상에", "강사·체육관을 보고 person 을 합침 (사람 단위 분할에서 누수 방지)", "XTx2 · 397v → tbohu"],
            ["skip 한 펀치가 guard 로 샘", "skip 피크를 지우면 '펀치 없음' 창 = guard 가 됨 → other 로 남겨 그 창을 버림", "라벨 버그 수정"],
            ["YouTube 자동 다운로드 막힘", "로그인(봇 확인) 요구 → 우회하지 않고 직접 받아 로컬 파일만 처리", "54개 수동 다운로드"]]
    table(sl, rows, LEFT, CONTENT_TOP + 2, 560, col_w=[2.0, 4.6, 1.7], size=10.5, row_h=46, bold_first_col=True)
    image(sl, ROOT / "data/annotations/plots/mixed_yt70.png", 612, CONTENT_TOP + 4, w=310)
    text(sl, 612, CONTENT_TOP + 84, 310, 120, [
        ("펀치 자동 검출 (p1_2)", {"bold": True, "color": BLUE, "size": 12}),
        ("신호 = |손목 − 가드 위치| ÷ 어깨 폭. 크기·회전·좌우에 무관. 피크 높이 0.55 (0.47~0.51 은 스텝이라 올림). 회색 = 검출 구간", {"size": 11}),
    ])
    box(sl, 612, 262, 310, 200, fill=GREY_BG)
    text(sl, 620, 268, 296, 190, [
        ("라벨 작업 순서", {"bold": True, "color": BLUE, "size": 12}),
        ("1. draft: 자동 피크 + 규칙 라벨(앞손/뒷손 기준)", {"size": 11}),
        ("2. 피크 프레임 시트를 보고 틀린 것만 고침", {"size": 11}),
        ("   make_punch_labels.py --set mixed_yt54 2-7=jab 14=hook", {"size": 10, "color": MUTED}),
        ("3. final → annotations/<id>.csv (git 에 포함)", {"size": 11}),
        ("프레임 캡처는 YouTube 화면이라 저장소에 올리지 않고, 키포인트와 라벨만 올림", {"size": 10, "color": MUTED}),
    ])


def s_composition(deck):
    pc = D["per_class"]
    w = E.get(FINAL, {}).get("windows") or {}
    sl = deck.slide(SEC1, "데이터 구성: 18명 · 103구간, 모든 클래스 6명 이상")
    bar_chart(sl, LEFT, CONTENT_TOP, 420, 250, [c for c in pc],
              [("1차", [pc[c]["punch_r1"] for c in pc]), ("2차", [pc[c]["punch_r2"] for c in pc])],
              title="클래스별 펀치 수 (사람이 확인한 라벨)", stacked=True, number_format="0")
    rows = [["클래스", "펀치", "영상", "사람", "학습 창"]]
    for c in CLS:
        if c == "guard":
            rows.append(["guard", "–", "–", "–", str(w.get("guard", "–"))])
        else:
            rows.append([c, str(pc[c]["punches"]), str(pc[c]["videos"]), str(pc[c]["persons"]), str(w.get(c, "–"))])
    rows.append(["합계", str(sum(pc[c]["punches"] for c in pc)), str(D["n_videos"]), str(D["n_persons"]), str(w.get("_total", "–"))])
    table(sl, rows, 480, CONTENT_TOP + 4, 440, col_w=[1.4, 1, 1, 1, 1.2], size=12, row_h=26,
          align=["l", "r", "r", "r", "r"], highlight_rows=(6,))
    v, st, pl = D["view"], D["stance"], D["place"]
    text(sl, 480, 300, 440, 210, [
        ("조건 분포 (구간 수)", {"bold": True, "color": BLUE, "size": 13}),
        (f"각도: 정면 {v.get('front', 0)} · 45° {v.get('45', 0)} · 측면 {v.get('side', 0)}", {"bullet": True}),
        (f"자세: orthodox {st.get('orthodox', 0)} · southpaw {st.get('southpaw', 0)} (1명)", {"bullet": True}),
        (f"장소: 체육관 {pl.get('gym', 0)} · 집 {pl.get('home', 0)} · 스튜디오 {pl.get('studio', 0)} · 야외 {pl.get('outdoor', 0)}", {"bullet": True}),
        ("한계: uppercut 의 약 2/3 가 한 사람(IRON BOY) → 사람 단위 CV 라 그 사람이 검증일 때 크게 흔들림. 측면·southpaw 가 적음", {"bullet": True, "color": WARN}),
    ], size=12)
    text(sl, LEFT, 372, 420, 140, [
        ("창: 30프레임(1초) · stride 15 · 5클래스 라벨 규칙", {"size": 11, "color": MUTED}),
        ("영상 = 서로 다른 YouTube 영상 수. 가이드 조건(클래스당 5개 이상) 충족", {"size": 11, "color": MUTED}),
        ("guard 창이 전체의 약 절반 → 클래스 불균형 (E9 에서 다룸)", {"size": 11, "color": MUTED}),
    ])


def s_preprocess(deck):
    sl = deck.slide(SEC1, "전처리: 단계마다 해결하는 문제와 확인한 실험")
    rows = [["단계 (p1_2)", "문제", "해결", "실험"],
            ["보간·자르기", "빠른 팔 동작에서 몇 프레임씩 미검출. 원본은 빠진 프레임을 이어 붙여 창 안에서 시간이 튐",
             "0.3초(펀치 한 번) 이하는 선형 보간, 더 길면 잘라 구간을 나눔", "E2"],
            ["30fps 리샘플", "30fps·24fps 영상이 섞여 같은 30프레임 창이 1초/1.25초로 달라짐 (창 라벨 규칙이 1초를 전제)",
             "타임스탬프로 1/30초 간격 재샘플링", "E2"],
            ["크기 정규화", "키·카메라 거리에 따라 좌표 크기가 다름", "골반 중심 원점, 몸통 길이로 나눔 (어깨 폭은 펀치 때 변해서 안 씀)", "E3"],
            ["yaw 정렬 (최종 모델은 뺌)", "정면·45°·측면에 따라 좌표가 돌아감", "영상마다 골반선 방향 중앙값으로 한 번만 회전 → 오히려 F1 하락 (회전각을 부정확한 깊이 z 로 정함). E12 에서 빼서 개선", "E4 E12"],
            ["southpaw 반전", "왼손잡이는 앞손·뒷손이 거울처럼 바뀜 → jab 이 오른손", "x 반전 + 좌우 랜드마크 교환 (앞손이 항상 왼손)", "E5"],
            ["어깨·팔 특징", "펀치 종류는 손 위치보다 몸통 회전·팔꿈치 모양에서 차이 (jab↔cross, hook↔uppercut)", "어깨-골반 비틀림, 정면 어깨 폭, 팔꿈치 각, 손목 높이·속도 (좌우) 8개 추가 (99→107차원)", "E6"]]
    table(sl, rows, LEFT, CONTENT_TOP + 2, WIDTH, col_w=[1.4, 4.2, 4.2, 0.7], size=11, row_h=50, bold_first_col=True,
          align=["l", "l", "l", "c"])
    text(sl, LEFT, 470, WIDTH, 40,
         "한 실험에 한 단계씩 켜서 그 단계의 효과를 따로 본다 (02 실험 표). 펀치 검출은 항상 변형 전 '보간 + 30fps' 좌표에서 해서 실험마다 라벨이 바뀌지 않게 했다 (04 재현성).",
         size=11, color=MUTED)


def s_test_independence(deck):
    sl = deck.slide(SEC1, "테스트 영상은 사람·장소·세션이 모두 학습과 다르다")
    rows = [["", "학습·검증 (trainval)", "테스트 (test) · 데모 (demo)"],
            ["사람", f"YouTube 강사·선수 {D['n_persons']}명", "본인 (학습 데이터에 없음)"],
            ["장소", "체육관·스튜디오·강사 집·야외", "본인 집 (방 한 곳)"],
            ["세션", "영상마다 다름", "1회 촬영 (2026-12-19), 학습 영상과 다른 날·옷"],
            ["카메라", "강습 영상 (편집된 구간 제외)", "휴대폰 후면, 고정, 세로 전신 (1080×1920, 30fps)"],
            ["분할", "사람 단위 5-fold (한 사람은 한 fold 에만)", "p2 가 test 사람이 trainval 에 있으면 멈춤"]]
    table(sl, rows, LEFT, CONTENT_TOP + 4, 520, col_w=[0.9, 2.6, 2.6], size=12, row_h=34, bold_first_col=True)
    text(sl, LEFT, 330, 520, 180, [
        ("촬영 (계획: docs/촬영목록.md)", {"bold": True, "color": BLUE, "size": 13}),
        ("계획은 R1~R4 (정면 / 측면 / 45° / southpaw) × 4클래스였으나 실제로는 R1 정면 1조건만 촬영 → 테스트 클립 4개", {"bullet": True}),
        ("클립마다 가드 → 펀치 15번(훅·어퍼컷은 앞손 8 + 뒷손 8) → 손뼉. 손뼉이 자동 기준(0.07 m)에 걸리지 않아 손뼉 시각 4개를 직접 지정 (find_clips.py --claps)", {"bullet": True}),
        ("R5 데모: 같은 콤비 순서표를 정면, 그리고 카메라를 오른쪽 앞 45°에 두고 한 번 더 (정면 잽을 놓치는 원인 확인용). "
         "순서표와 검출 피크를 맞춘 초안을 프레임으로 확인해 고침. 45°는 순서를 일부 바꿔 쳐서 실제 친 대로 40펀치", {"bullet": True}),
        ("소리 제거(tools/strip_audio.py), 보여 주는 영상은 얼굴 흐림, 앞뒤 카메라 놓는 장면은 sources.csv 의 t_start·t_end 로 자름", {"bullet": True}),
    ], size=11)
    after_exam(sl)
    T = load_test(ROOT)
    if T is None:
        todo(sl, 590, CONTENT_TOP + 4, 330, 180, "촬영 날짜 · 장소 · 클립별 검출률\n(data/raw_keypoints/detection_report.csv)")
        todo(sl, 590, 310, 330, 190, "테스트 클립 펀치 수 표\n(tools/run_test_demo.py prep 후 확인한 라벨)")
        return
    det = T["det"]
    ids = [("jab_me_s1_front", "R1 jab"), ("cross_me_s1_front", "R1 cross"), ("hook_me_s1_front", "R1 hook"),
           ("uppercut_me_s1_front", "R1 uppercut"), ("combo_demo", "R5 데모 정면"), ("combo_demo_45", "R5 데모 45°")]
    rows = [["클립", "프레임", "검출률"]] + [[name, det[v]["n_frames"], f"{float(det[v]['detection_rate']) * 100:.1f}%"]
                                         for v, name in ids if v in det]
    text(sl, 590, CONTENT_TOP, 330, 20, "촬영 2026-12-19 · 본인 집 · MediaPipe 검출률", size=12, bold=True, color=BLUE)
    table(sl, rows, 590, CONTENT_TOP + 22, 330, col_w=[1.6, 1, 1], size=10, row_h=21, align=["l", "r", "r"])
    pv = {r["video_id"]: r for r in T["per_video"]}
    how = {"jab_me_s1_front": "검출 기준을 낮춰(0.22) 다시 찾음 + 1개 직접 추가",
           "cross_me_s1_front": "자동 검출 확인", "hook_me_s1_front": "자동 검출 확인",
           "uppercut_me_s1_front": "자동 검출 확인"}
    rows = [["클립", "정답 펀치", "라벨 방법"]] + [[name, pv[v]["n_events_true"], how[v]] for v, name in ids[:4] if v in pv]
    dv = T["demo_video"][0] if T["demo_video"] else None
    if dv:
        rows.append(["R5 정면", dv["n_events_true"], "순서표 + 0.25초 프레임 확인 (8개 직접 추가)"])
    d45 = T["demo45_video"][0] if T["demo45_video"] else None
    if d45:
        rows.append(["R5 45°", d45["n_events_true"], "0.1초 프레임 확인 (순서 바뀐 곳은 친 대로, 1개 직접 추가)"])
    text(sl, 590, 300, 330, 20, "정답 펀치 수 (펀치 아닌 손짓은 'other' 로 빼고 채점)", size=12, bold=True, color=BLUE)
    table(sl, rows, 590, 322, 330, col_w=[1.0, 0.7, 2.8], size=9, row_h=26, align=["l", "r", "l"])


# ============================================================================
def main():
    deck = Deck()
    cover(deck)
    s_problem(deck)
    s_acquisition(deck)
    s_difficulties(deck)
    s_composition(deck)
    s_preprocess(deck)
    s_test_independence(deck)
    import story
    import results_slides
    story.add_story(S)
    results_slides.build(deck, S, ROOT)
    contents(deck)
    deck.finish(OUT)   # 감사 슬라이드 없이 (내용 마지막 = 재현성)
    print("→", OUT, f"(내용 슬라이드 {len(deck._new)}장)")


if __name__ == "__main__":
    main()
