"""보고서 슬라이드를 만드는 도구 (python-pptx). 과제 템플릿(report/template/, git 제외) 위에 만든다 (16:9, 960×540pt).

디자인: 템플릿의 표지·구성·감사 슬라이드와 내용 레이아웃(왼쪽 위 파란 사각형, 오른쪽 위 로고·쪽 번호, 파란 머리글 두 줄).
내용은 흰 바탕 + 짙은 남색(INK) 표 머리글 + 템플릿 파랑(ACCENT) 강조, 맑은 고딕. 내용은 y=112pt부터.
템플릿이 없으면 빈 16:9에 같은 순서로 만든다.
"""
import copy
from pathlib import Path

from pptx import Presentation
from pptx.util import Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION

INK = RGBColor(0x1F, 0x2A, 0x44)       # 표 머리글
ACCENT = RGBColor(0x00, 0x6C, 0xB8)    # 강조 (소제목, 최종 모델) = 과제 템플릿의 파랑
BLUE = ACCENT                          # 이전 이름 (다른 파일 호환)
SOFT = RGBColor(0x9D, 0xC3, 0xE6)      # 강조의 옅은 색 (다른 실험 막대)
TEXT = RGBColor(0x37, 0x3F, 0x4C)
MUTED = RGBColor(0x7B, 0x87, 0x94)
LIGHT = RGBColor(0xE8, 0xF1, 0xF9)     # 옅은 파랑 (카드·강조 행, 템플릿 카드 색)
WARN = RGBColor(0xC0, 0x39, 0x2B)      # 문제·실패 강조
GOOD = RGBColor(0x1E, 0x84, 0x49)      # 개선 강조
GREY_BG = RGBColor(0xF3, 0xF4, 0xF6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PLACEHOLDER_FILL = RGBColor(0xFF, 0xF4, 0xD6)   # '촬영 후 추가' 칸
FONT = "맑은 고딕"

SLIDE_W, SLIDE_H = 960, 540
CONTENT_TOP = 112   # pt, 제목 아래 내용 시작
LEFT = 40
RIGHT = 920
WIDTH = RIGHT - LEFT


def _set_theme_font(prs, face):
    """테마의 제목·본문 글꼴(라틴·동아시아)을 face로 → 표·차트·글상자 모두 같은 글꼴."""
    from pptx.opc.constants import RELATIONSHIP_TYPE as RT
    theme = prs.slide_master.part.part_related_by(RT.THEME)
    xml = theme.blob.decode("utf-8")
    import re
    for tag in ("latin", "ea"):
        xml = re.sub(rf'<a:{tag} typeface="[^"]*"', f'<a:{tag} typeface="{face}"', xml)
    theme._blob = xml.encode("utf-8")


TEMPLATE = Path(__file__).resolve().parent / "template" / "Final_Project_Report_Template.pptx"
TPL_BLUE = RGBColor(0x00, 0x6C, 0xB8)    # 템플릿 머리글 색


def _title_size(s, width, sizes=(24, 22, 20, 18)):
    """제목이 한 줄에 들어가는 가장 큰 글자 크기 (한글 1em, 그 밖 0.55em로 어림)."""
    em = sum(1.0 if ord(ch) > 0x2E80 else 0.55 for ch in s)
    for z in sizes:
        if em * z <= width:
            return z
    return sizes[-1]


class Deck:
    """표지 · 구성 · 내용 슬라이드들 · 감사 순서. slide()로 내용 슬라이드를 더한다.

    과제 템플릿(report/template/)이 있으면 그 표지·구성·감사 슬라이드와 내용 레이아웃(파란 사각형·로고·쪽 번호)을 쓰고,
    없으면 빈 16:9에서 같은 순서로 만든다.
    """

    def __init__(self, template=TEMPLATE):
        self.tpl = Path(template).exists() if template else False
        self._new = []
        self._sections = []          # 내용 슬라이드마다 절 번호
        if self.tpl:
            self.prs = Presentation(str(template))
            _set_theme_font(self.prs, FONT)
            slides = list(self.prs.slides)
            self.cover, self.contents, self.thanks_slide = slides[0], slides[1], slides[-1]
            self._layout = next(l for l in self.prs.slide_layouts if l.name == "1_slide_CAU_empty")
            self._hdr = [copy.deepcopy(sh._element) for sh in slides[2].shapes]   # 쪽 번호 + 머리글 두 줄
            for s in slides[2:-1]:                                                # 절 안내 슬라이드 4장은 지움
                _drop_slide(self.prs, s)
            # 새 슬라이드 파일 이름(slideN.xml)이 남은 감사 슬라이드와 겹치지 않게 임시 이름으로 (finish에서 다시 매김)
            from pptx.opc.packuri import PackURI
            self.thanks_slide.part.partname = PackURI("/ppt/slides/slide999.xml")
            return
        self.prs = Presentation()
        self.prs.slide_width = Pt(SLIDE_W)
        self.prs.slide_height = Pt(SLIDE_H)
        _set_theme_font(self.prs, FONT)
        self._blank = self.prs.slide_layouts[6]
        self.cover = self._add()
        self.contents = self._add()
        self.thanks_slide = None

    def _add(self):
        return self.prs.slides.add_slide(self._blank)

    def page(self, sl):
        return list(self.prs.slides).index(sl) + 1

    # ---- 내용 슬라이드 ----
    def slide(self, section, title):
        """section = '01  데이터셋  Dataset' (두 칸 띄어쓰기로 번호·한글·영문)."""
        num, ko, en = (section.split("  ") + ["", ""])[:3]
        if self.tpl:
            sl = self.prs.slides.add_slide(self._layout)
            for ph in list(sl.placeholders):
                ph._element.getparent().remove(ph._element)
            for el in self._hdr:
                sl.shapes._spTree.append(copy.deepcopy(el))
            boxes = [sh for sh in sl.shapes if sh.has_text_frame and not sh.is_placeholder]
            small, big = sorted(boxes, key=lambda s: s.top)[:2]
            small.width = Pt(600)
            _set_text(small, f"Final Project · Report   {num}  {ko}  {en}")
            big.width = Pt(720)
            big.name = "Title"
            _set_text(big, title, size=_title_size(title, 700), bold=True)
            # 템플릿 순서(… 감사)를 지키려고 감사 슬라이드를 맨 뒤로
            lst = self.prs.slides._sldIdLst
            ids = list(lst)
            last = [i for i in ids if self.prs.slides.part.related_part(i.rId) is self.thanks_slide.part][0]
            lst.remove(last)
            lst.append(last)
        else:
            sl = self._add()
            text(sl, LEFT, 24, 700, 22, [[(num, {"bold": True, "color": ACCENT}), ("   " + ko, {"bold": True, "color": INK}),
                                          ("   " + en, {"color": MUTED})]], size=11, margin=0)
            text(sl, LEFT, 44, 820, 44, title, size=24, bold=True, color=INK, margin=0, anchor="m", name="Title")
            c = sl.shapes.add_shape(MSO_SHAPE.OVAL, Pt(888), Pt(24), Pt(32), Pt(32))
            _plain(c, INK)
            _shape_text(c, f"{self.page(sl)}", 11, WHITE, bold=True)
        self._new.append(sl)
        self._sections.append(num)
        return sl

    def finish(self, out, thanks=None):
        """thanks=None이면 감사 슬라이드 없이 끝낸다 (템플릿의 감사 슬라이드도 지움)."""
        if thanks is None:
            if self.tpl:
                _drop_slide(self.prs, self.thanks_slide)
        else:
            sl = self.thanks_slide if self.tpl else self._add()
            thanks(self, sl)
        if self.tpl:
            self.prs.part.rename_slide_parts([sid.rId for sid in self.prs.slides._sldIdLst])
        self.prs.save(out)


def _drop_slide(prs, slide):
    lst = prs.slides._sldIdLst
    for sid in list(lst):
        if prs.slides.part.related_part(sid.rId) is slide.part:
            prs.part.drop_rel(sid.rId)
            lst.remove(sid)
            return


def _set_text(shp, s, size=None, bold=None):
    """글상자의 첫 run 서식을 살려 글자만 바꾼다."""
    tf = shp.text_frame
    p = tf.paragraphs[0]
    runs = p.runs
    for r in runs[1:]:
        r._r.getparent().remove(r._r)
    for extra in tf.paragraphs[1:]:
        extra._p.getparent().remove(extra._p)
    r = runs[0] if runs else p.add_run()
    r.text = s
    if size:
        r.font.size = Pt(size)
    if bold is not None:
        r.font.bold = bold


def _plain(shp, fill):
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    shp.shadow.inherit = False


def _shape_text(shp, s, size, color, bold=False):
    tf = shp.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = s
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color


def fill_bg(sl, color):
    bg = sl.background.fill
    bg.solid()
    bg.fore_color.rgb = color


def circle(sl, x, y, d, fill, label="", size=12, color=WHITE, bold=True):
    c = sl.shapes.add_shape(MSO_SHAPE.OVAL, Pt(x), Pt(y), Pt(d), Pt(d))
    _plain(c, fill)
    if label:
        _shape_text(c, label, size, color, bold)
    return c


# ---- 요소 ----
def text(sl, x, y, w, h, paras, size=14, color=TEXT, bold=False, align="l", anchor="t", fill=None,
         line=None, margin=4, spacing=4, name=None):
    """paras: 문자열 / [문자열 | (문자열, {opts}) | [(run, {opts}), ...]] . opts: size, color, bold, bullet, level, italic"""
    tb = sl.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Pt(margin))
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    if fill is not None:
        tb.fill.solid()
        tb.fill.fore_color.rgb = fill
    if line is not None:
        tb.line.color.rgb = line
        tb.line.width = Pt(0.75)
    if isinstance(paras, str):
        paras = [paras]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        popts = {}
        if isinstance(para, tuple):
            para, popts = para
        runs = para if isinstance(para, list) else [(para, {})]
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[popts.get("align", align)]
        p.space_after = Pt(popts.get("space", spacing))
        if popts.get("bullet"):
            _bullet(p, popts.get("level", 0))
        for rt in runs:
            if isinstance(rt, str):
                rt = (rt, {})
            s, o = rt
            o = {**popts, **o}
            r = p.add_run()
            r.text = s
            f = r.font
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.color.rgb = o.get("color", color)
    return tb


def _bullet(p, level):
    from pptx.oxml.ns import qn
    pPr = p._p.get_or_add_pPr()
    indent = 12 + 12 * level
    pPr.set("marL", str(Pt(indent)))
    pPr.set("indent", str(-Pt(10)))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    bu = pPr.makeelement(qn("a:buChar"), {"char": "•" if level == 0 else "–"})
    pPr.append(bu)


def box(sl, x, y, w, h, fill=LIGHT, line=None, radius=True):
    shp = sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
                              Pt(x), Pt(y), Pt(w), Pt(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(1)
    if radius:
        shp.adjustments[0] = 0.06
    shp.shadow.inherit = False
    shp.text_frame.text = ""
    return shp


def arrow(sl, x, y, w, h, color=MUTED):
    shp = sl.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Pt(x), Pt(y), Pt(w), Pt(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def image(sl, path, x, y, w=None, h=None):
    kw = {}
    if w:
        kw["width"] = Pt(w)
    if h:
        kw["height"] = Pt(h)
    return sl.shapes.add_picture(str(path), Pt(x), Pt(y), **kw)


def table(sl, rows, x, y, w, col_w=None, size=11, header_fill=INK, row_h=18, bold_first_col=False,
          highlight_rows=(), highlight_fill=LIGHT, cell_colors=None, align=None):
    """rows[0] = 머리글. col_w = 비율 목록. cell_colors = {(r, c): RGBColor} 글자색. align = 열별 'l'/'c'/'r'."""
    nr, nc = len(rows), len(rows[0])
    gt = sl.shapes.add_table(nr, nc, Pt(x), Pt(y), Pt(w), Pt(row_h * nr))
    t = gt.table
    tblPr = t._tbl.tblPr
    # 기본 스타일 줄무늬 끄기
    tblPr.set("bandRow", "0")
    tblPr.set("firstRow", "1")
    col_w = col_w or [1] * nc
    tot = sum(col_w)
    for j, cw in enumerate(col_w):
        t.columns[j].width = Pt(w * cw / tot)
    for i in range(nr):
        t.rows[i].height = Pt(row_h)
        for j in range(nc):
            c = t.cell(i, j)
            val = rows[i][j]
            c.text = "" if val is None else str(val)
            c.margin_left = c.margin_right = Pt(4)
            c.margin_top = c.margin_bottom = Pt(2)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = c.text_frame.paragraphs[0]
            a = (align or ["l"] * nc)[j]
            p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[a]
            for para in c.text_frame.paragraphs:
                for r in para.runs:
                    r.font.size = Pt(size)
                    r.font.bold = (i == 0) or (bold_first_col and j == 0)
                    r.font.color.rgb = WHITE if i == 0 else (cell_colors or {}).get((i, j), TEXT)
            c.fill.solid()
            if i == 0:
                c.fill.fore_color.rgb = header_fill
            elif i in highlight_rows:
                c.fill.fore_color.rgb = highlight_fill
            else:
                c.fill.fore_color.rgb = WHITE if i % 2 else GREY_BG
    return gt


def bar_chart(sl, x, y, w, h, cats, series, title=None, colors=None, number_format="0.00", stacked=False,
              legend=True, horizontal=False, label_size=10, max_val=None, gap=60, point_colors=None):
    cd = CategoryChartData()
    cd.categories = cats
    for name, vals in series:
        cd.add_series(name, vals)
    if horizontal:
        kind = XL_CHART_TYPE.BAR_STACKED if stacked else XL_CHART_TYPE.BAR_CLUSTERED
    else:
        kind = XL_CHART_TYPE.COLUMN_STACKED if stacked else XL_CHART_TYPE.COLUMN_CLUSTERED
    gf = sl.shapes.add_chart(kind, Pt(x), Pt(y), Pt(w), Pt(h), cd)
    ch = gf.chart
    ch.font.size = Pt(label_size)
    ch.font.color.rgb = TEXT
    ch.has_title = bool(title)
    if title:
        ch.chart_title.text_frame.text = title
        for p in ch.chart_title.text_frame.paragraphs:
            for r in p.runs:
                r.font.size = Pt(12)
                r.font.bold = True
                r.font.color.rgb = TEXT
    ch.has_legend = legend and len(series) > 1
    if ch.has_legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(label_size)
    plot = ch.plots[0]
    plot.gap_width = gap
    if stacked:
        plot.overlap = 100
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = number_format
    dl.number_format_is_linked = False
    dl.font.size = Pt(label_size - 1)
    dl.position = XL_LABEL_POSITION.CENTER if stacked else XL_LABEL_POSITION.OUTSIDE_END
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xDD, 0xDD, 0xDD)
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(label_size - 1)
    va.tick_labels.font.color.rgb = MUTED
    if max_val is not None:
        va.maximum_scale = max_val
        va.minimum_scale = 0
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(label_size)
    ca.format.line.color.rgb = RGBColor(0xBB, 0xBB, 0xBB)
    colors = colors or [ACCENT, INK, SOFT, MUTED, WARN]
    for i, s in enumerate(plot.series):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = colors[i % len(colors)]
    if point_colors:
        s = plot.series[0]
        for i, col in point_colors.items():
            pt = s.points[i]
            pt.format.fill.solid()
            pt.format.fill.fore_color.rgb = col
    return gf


def todo(sl, x, y, w, h, msg):
    """촬영 후 채울 칸."""
    return text(sl, x, y, w, h, [("촬영 후 추가", {"bold": True, "color": RGBColor(0x9A, 0x6B, 0x00), "size": 13}),
                                  (msg, {"size": 11, "color": RGBColor(0x7A, 0x5A, 0x10)})],
                fill=PLACEHOLDER_FILL, line=RGBColor(0xE0, 0xB8, 0x4A), anchor="m", align="c", margin=8)


AFTER_EXAM = RGBColor(0x9A, 0x6B, 0x00)


def after_exam(sl, x=720, y=90, w=200, why="12/19 촬영"):
    """서술형 평가 뒤에 바꾸거나 더한 슬라이드 표시 (제목 오른쪽 아래, 내용 위)."""
    return text(sl, x, y, w, 17, f"평가 이후 변경 사항 ({why})", size=9, bold=True, color=AFTER_EXAM,
                fill=PLACEHOLDER_FILL, line=RGBColor(0xE0, 0xB8, 0x4A), align="c", anchor="m", margin=2)


def load_test(root):
    """테스트·데모 결과 (tools/run_test_demo.py eval이 만든 파일)를 읽는다. 없으면 None."""
    import csv
    import json
    final = (root / "results/final_model.txt").read_text(encoding="utf-8").split()[0]
    out = {"final": final}

    def _j(p):
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    for exp in (final, "E0"):
        t = root / f"results/{exp}/test_final/test_metrics.json"
        if not t.exists():
            return None
        pd = root / f"results/{exp}/predict_final"
        out[exp] = {"test": _j(t), "demo": _j(pd / "combo_demo_metrics.json"),       # 정면 데모
                    "demo45": _j(pd / "combo_demo_45_metrics.json")}                   # 45° 데모
    out["per_video"] = list(csv.DictReader(open(root / f"results/{final}/test_final/per_video.csv", encoding="utf-8")))
    pd = root / f"results/{final}/predict_final"
    out["demo_video"] = list(csv.DictReader(open(pd / "combo_demo_per_video.csv", encoding="utf-8")))
    p45 = pd / "combo_demo_45_per_video.csv"
    out["demo45_video"] = list(csv.DictReader(open(p45, encoding="utf-8"))) if p45.exists() else []
    det = {r["video_id"]: r for r in csv.DictReader(open(root / "data/raw_keypoints/detection_report.csv",
                                                         encoding="utf-8-sig"))}
    out["det"] = det
    return out


def notes(sl, s):
    sl.notes_slide.notes_text_frame.text = s
