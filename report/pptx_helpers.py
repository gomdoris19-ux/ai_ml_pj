"""보고서 템플릿(Final_Project_Report_Template.pptx) 위에 슬라이드를 만드는 도구 (python-pptx)."""
import copy
from pptx import Presentation
from pptx.util import Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION

BLUE = RGBColor(0x00, 0x6C, 0xB8)
TEXT = RGBColor(0x45, 0x45, 0x45)
MUTED = RGBColor(0x7A, 0x87, 0x94)
LIGHT = RGBColor(0xEA, 0xF2, 0xFA)     # 연한 파랑 (카드 배경)
WARN = RGBColor(0xC0, 0x39, 0x2B)      # 문제·실패 강조
GOOD = RGBColor(0x1E, 0x84, 0x49)      # 개선 강조
GREY_BG = RGBColor(0xF3, 0xF4, 0xF6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PLACEHOLDER_FILL = RGBColor(0xFF, 0xF4, 0xD6)   # '촬영 후 추가' 칸

CONTENT_TOP = 112   # pt, 제목 아래 내용 시작
LEFT = 40
RIGHT = 920
WIDTH = RIGHT - LEFT


class Deck:
    def __init__(self, template):
        self.prs = Presentation(template)
        s = self.prs.slides
        self.cover, self.contents, self.thanks = s[0], s[1], s[6]
        self._proto = s[2]                       # 내용 슬라이드 원형 (머리글 텍스트 상자 2개)
        self._layout = self._proto.slide_layout
        self._new = []

    # ---- 슬라이드 ----
    def slide(self, section, title):
        sl = self.prs.slides.add_slide(self._layout)
        for sh in self._proto.shapes:                 # 슬라이드 번호 + 머리글 텍스트 상자 2개 (python-pptx 는 번호 칸을 복사하지 않음)
            if sh.shape_type in (14, 17):
                sl.shapes._spTree.append(copy.deepcopy(sh._element))
        boxes = [sh for sh in sl.shapes if sh.shape_type == 17]
        _set_runs(boxes[0], section)
        _set_runs(boxes[1], title)
        self._new.append(sl)
        return sl

    def finish(self, out):
        """템플릿의 빈 내용 슬라이드 4장을 지우고, 순서: 표지 · 구성 · 새 슬라이드 · 감사."""
        lst = self.prs.slides._sldIdLst
        ids = list(lst)
        keep_first, drop, last = ids[:2], ids[2:6], ids[6]
        for el in drop:
            rid = el.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
            self.prs.part.drop_rel(rid)
            lst.remove(el)
        lst.remove(last)
        lst.append(last)
        self.prs.save(out)


def _set_runs(shape, text):
    p = shape.text_frame.paragraphs[0]
    runs = p.runs
    runs[0].text = text
    for r in runs[1:]:
        r.text = ""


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
    from pptx.enum.shapes import MSO_SHAPE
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
    from pptx.enum.shapes import MSO_SHAPE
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


def table(sl, rows, x, y, w, col_w=None, size=11, header_fill=BLUE, row_h=18, bold_first_col=False,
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
    colors = colors or [BLUE, RGBColor(0x8F, 0xB8, 0xDE), RGBColor(0xF0, 0xA2, 0x02), MUTED, WARN]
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


def notes(sl, s):
    sl.notes_slide.notes_text_frame.text = s
