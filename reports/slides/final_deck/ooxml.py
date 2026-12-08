"""Minimal stdlib-only .pptx writer: shapes, pictures, connectors, groups, native charts
(with embedded workbooks), speaker notes, slide transitions and entrance / motion-path animations.

Coordinates are in inches on a 13.333 x 7.5 in (16:9 widescreen) canvas.
"""
from __future__ import annotations

import struct
import zipfile
from xml.sax.saxutils import escape

EMU = 914400
SLIDE_W, SLIDE_H = 13.333, 7.5

NS_A = "http://schemas.openxmlformats.org/drawingml/2006/main"
NS_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
NS_P = "http://schemas.openxmlformats.org/presentationml/2006/main"
NS_C = "http://schemas.openxmlformats.org/drawingml/2006/chart"
NSDECL = f'xmlns:a="{NS_A}" xmlns:r="{NS_R}" xmlns:p="{NS_P}"'
XML_HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
CT = "application/vnd.openxmlformats-officedocument"


def emu(v: float) -> int:
    return int(round(v * EMU))


def png_size(path: str) -> tuple[int, int]:
    with open(path, "rb") as f:
        head = f.read(24)
    return struct.unpack(">II", head[16:24])


# --------------------------------------------------------------------------- text
def R(t, sz=14, c="000000", b=False, i=False, font="+mn-lt", spc=None):
    return dict(t=t, sz=sz, c=c, b=b, i=i, font=font, spc=spc)


def P(runs, algn="l", spcAft=0, spcBef=0, lnSpc=None):
    if isinstance(runs, dict):
        runs = [runs]
    return dict(runs=runs, algn=algn, spcAft=spcAft, spcBef=spcBef, lnSpc=lnSpc)


def T(text, sz=14, c="000000", b=False, i=False, font="+mn-lt", algn="l", spc=None, lnSpc=None):
    """One paragraph per '\n'-separated line, single style."""
    return [P(R(line, sz, c, b, i, font, spc), algn=algn, lnSpc=lnSpc) for line in text.split("\n")]


def _rpr(r, tag="a:rPr"):
    attrs = f'lang="en-US" sz="{int(r["sz"] * 100)}" b="{1 if r["b"] else 0}" i="{1 if r["i"] else 0}" dirty="0"'
    if r.get("spc"):
        attrs += f' spc="{int(r["spc"])}"'
    font = r["font"]
    return (f'<{tag} {attrs}><a:solidFill><a:srgbClr val="{r["c"]}"/></a:solidFill>'
            f'<a:latin typeface="{escape(font, {chr(34): "&quot;"})}"/>'
            f'<a:cs typeface="{escape(font, {chr(34): "&quot;"})}"/></{tag}>')


def _para(p):
    ppr = f'<a:pPr algn="{p["algn"]}">'
    if p["lnSpc"]:
        ppr += f'<a:lnSpc><a:spcPct val="{int(p["lnSpc"] * 100000)}"/></a:lnSpc>'
    if p["spcBef"]:
        ppr += f'<a:spcBef><a:spcPts val="{int(p["spcBef"] * 100)}"/></a:spcBef>'
    if p["spcAft"]:
        ppr += f'<a:spcAft><a:spcPts val="{int(p["spcAft"] * 100)}"/></a:spcAft>'
    ppr += "<a:buNone/></a:pPr>"
    runs = "".join(f'<a:r>{_rpr(r)}<a:t>{escape(r["t"])}</a:t></a:r>' for r in p["runs"])
    end = _rpr(p["runs"][-1], "a:endParaRPr") if p["runs"] else ""
    return f"<a:p>{ppr}{runs}{end}</a:p>"


def txbody(paras, anchor="t", ins=(0, 0, 0, 0), tag="p:txBody"):
    l, t, r, b = (emu(v) for v in ins)
    body = "".join(_para(p) for p in paras) if paras else "<a:p><a:endParaRPr lang=\"en-US\"/></a:p>"
    return (f'<{tag}><a:bodyPr wrap="square" lIns="{l}" tIns="{t}" rIns="{r}" bIns="{b}" anchor="{anchor}" '
            f'rtlCol="0"><a:noAutofit/></a:bodyPr><a:lstStyle/>{body}</{tag}>')


# --------------------------------------------------------------------------- shapes
def shape(name, x, y, w, h, geom="rect", fill=None, alpha=None, line=None, line_w=1.0, dash=None,
          adj=None, shadow=False, paras=None, anchor="t", ins=(0, 0, 0, 0), path=None, path_close=False):
    """A shape. `path` = list of (x, y) points in inches (slide coords) for a custom polyline."""
    return dict(kind="sp", name=name, x=x, y=y, w=w, h=h, geom=geom, fill=fill, alpha=alpha, line=line,
                line_w=line_w, dash=dash, adj=adj, shadow=shadow, paras=paras, anchor=anchor, ins=ins,
                path=path, path_close=path_close)


def text(name, x, y, w, h, paras, anchor="t", ins=(0, 0, 0, 0)):
    return shape(name, x, y, w, h, paras=paras, anchor=anchor, ins=ins)


def pic(name, x, y, w, h, img, descr=""):
    return dict(kind="pic", name=name, x=x, y=y, w=w, h=h, img=img, descr=descr)


def pic_fit(name, img, bx, by, bw, bh, descr=""):
    """Picture scaled to fit (contain) and centred in a box."""
    iw, ih = png_size(img)
    s = min(bw / iw, bh / ih)
    w, h = iw * s, ih * s
    return pic(name, bx + (bw - w) / 2, by + (bh - h) / 2, w, h, img, descr)


def line(name, x1, y1, x2, y2, color="888888", w=1.5, dash=None, arrow=True):
    return dict(kind="cxn", name=name, x1=x1, y1=y1, x2=x2, y2=y2, color=color, w=w, dash=dash, arrow=arrow)


def group(name, children):
    xs = [c["x"] if c["kind"] != "cxn" else min(c["x1"], c["x2"]) for c in children]
    ys = [c["y"] if c["kind"] != "cxn" else min(c["y1"], c["y2"]) for c in children]
    xe = [c["x"] + c["w"] if c["kind"] != "cxn" else max(c["x1"], c["x2"]) for c in children]
    ye = [c["y"] + c["h"] if c["kind"] != "cxn" else max(c["y1"], c["y2"]) for c in children]
    x, y = min(xs), min(ys)
    return dict(kind="grp", name=name, x=x, y=y, w=max(xe) - x, h=max(ye) - y, children=children)


def chart(name, x, y, w, h, spec):
    return dict(kind="chart", name=name, x=x, y=y, w=w, h=h, spec=spec)


def _clr(c, alpha=None):
    if alpha is None:
        return f'<a:srgbClr val="{c}"/>'
    return f'<a:srgbClr val="{c}"><a:alpha val="{int(alpha * 1000)}"/></a:srgbClr>'


def _ln(color, w, dash=None, arrow=False):
    if color is None:
        return "<a:ln><a:noFill/></a:ln>"
    d = f'<a:prstDash val="{dash}"/>' if dash else ""
    tail = '<a:tailEnd type="triangle" w="med" len="med"/>' if arrow else ""
    return f'<a:ln w="{emu(w / 72)}" cap="rnd"><a:solidFill>{_clr(color)}</a:solidFill>{d}<a:round/>{tail}</a:ln>'


def _xfrm(x, y, w, h, tag="a:xfrm", extra="", child=None):
    s = f'<{tag}{extra}><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/>'
    if child:
        s += f'<a:chOff x="{emu(x)}" y="{emu(y)}"/><a:chExt cx="{emu(w)}" cy="{emu(h)}"/>'
    return s + f"</{tag}>"


def _sp_xml(s, sid):
    txbox = ' txBox="1"' if s["paras"] and not s["fill"] and not s["line"] else ""
    nofill = "" if s["path_close"] else ' fill="none"'
    nv = (f'<p:nvSpPr><p:cNvPr id="{sid}" name="{escape(s["name"])}"/>'
          f'<p:cNvSpPr{txbox}/><p:nvPr/></p:nvSpPr>')
    if s["path"]:
        pts = s["path"]
        W, H = emu(s["w"]), emu(s["h"])
        segs = "".join(
            (f'<a:moveTo><a:pt x="{emu(px - s["x"])}" y="{emu(py - s["y"])}"/></a:moveTo>' if k == 0 else
             f'<a:lnTo><a:pt x="{emu(px - s["x"])}" y="{emu(py - s["y"])}"/></a:lnTo>')
            for k, (px, py) in enumerate(pts))
        if s["path_close"]:
            segs += "<a:close/>"
        geom = (f'<a:custGeom><a:avLst/><a:gdLst/><a:ahLst/><a:cxnLst/><a:rect l="0" t="0" r="r" b="b"/>'
                f'<a:pathLst><a:path w="{W}" h="{H}"{nofill}>{segs}'
                f'</a:path></a:pathLst></a:custGeom>')
    else:
        av = f'<a:gd name="adj" fmla="val {int(s["adj"])}"/>' if s["adj"] is not None else ""
        geom = f'<a:prstGeom prst="{s["geom"]}"><a:avLst>{av}</a:avLst></a:prstGeom>'
    fill = f"<a:solidFill>{_clr(s['fill'], s['alpha'])}</a:solidFill>" if s["fill"] else "<a:noFill/>"
    ln = _ln(s["line"], s["line_w"], s["dash"])
    eff = ('<a:effectLst><a:outerShdw blurRad="152400" dist="38100" dir="5400000" algn="t" rotWithShape="0">'
           '<a:srgbClr val="0B0D1C"><a:alpha val="22000"/></a:srgbClr></a:outerShdw></a:effectLst>'
           if s["shadow"] else "")
    sppr = f'<p:spPr>{_xfrm(s["x"], s["y"], s["w"], s["h"])}{geom}{fill}{ln}{eff}</p:spPr>'
    tx = txbody(s["paras"], s["anchor"], s["ins"]) if s["paras"] else ""
    return f"<p:sp>{nv}{sppr}{tx}</p:sp>"


def _pic_xml(s, sid, rid):
    return (f'<p:pic><p:nvPicPr><p:cNvPr id="{sid}" name="{escape(s["name"])}" descr="{escape(s["descr"], {chr(34): "&quot;"})}"/>'
            f'<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
            f'<p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f'<p:spPr>{_xfrm(s["x"], s["y"], s["w"], s["h"])}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>')


def _cxn_xml(s, sid):
    x, y = min(s["x1"], s["x2"]), min(s["y1"], s["y2"])
    w, h = abs(s["x2"] - s["x1"]), abs(s["y2"] - s["y1"])
    flip = (' flipH="1"' if s["x2"] < s["x1"] else "") + (' flipV="1"' if s["y2"] < s["y1"] else "")
    return (f'<p:cxnSp><p:nvCxnSpPr><p:cNvPr id="{sid}" name="{escape(s["name"])}"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>'
            f'<p:spPr>{_xfrm(x, y, w, h, extra=flip)}<a:prstGeom prst="straightConnector1"><a:avLst/></a:prstGeom>'
            f'{_ln(s["color"], s["w"], s["dash"], s["arrow"])}</p:spPr></p:cxnSp>')


def _chart_frame_xml(s, sid, rid):
    return (f'<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="{sid}" name="{escape(s["name"])}"/><p:cNvGraphicFramePr/>'
            f'<p:nvPr/></p:nvGraphicFramePr>{_xfrm(s["x"], s["y"], s["w"], s["h"], tag="p:xfrm")}'
            f'<a:graphic><a:graphicData uri="{NS_C}"><c:chart xmlns:c="{NS_C}" r:id="{rid}"/></a:graphicData>'
            f"</a:graphic></p:graphicFrame>")


# --------------------------------------------------------------------------- charts
def _txpr(sz, color, b=False, rot=None):
    bp = f'<a:bodyPr rot="{rot}" vert="horz"/>' if rot is not None else "<a:bodyPr/>"
    return (f'<c:txPr>{bp}<a:lstStyle/><a:p><a:pPr><a:defRPr sz="{int(sz * 100)}" b="{1 if b else 0}">'
            f'<a:solidFill>{_clr(color)}</a:solidFill><a:latin typeface="+mn-lt"/><a:cs typeface="+mn-lt"/></a:defRPr>'
            f'</a:pPr><a:endParaRPr lang="en-US"/></a:p></c:txPr>')


def _axis_title(t, sz, color, rot=None):
    bp = f'<a:bodyPr rot="{rot}" vert="horz"/>' if rot is not None else "<a:bodyPr/>"
    return (f'<c:title><c:tx><c:rich>{bp}<a:lstStyle/><a:p><a:pPr><a:defRPr sz="{int(sz * 100)}" b="0">'
            f'<a:solidFill>{_clr(color)}</a:solidFill><a:latin typeface="+mn-lt"/></a:defRPr></a:pPr>'
            f'<a:r><a:rPr lang="en-US" sz="{int(sz * 100)}" b="0"><a:solidFill>{_clr(color)}</a:solidFill>'
            f'<a:latin typeface="+mn-lt"/></a:rPr><a:t>{escape(t)}</a:t></a:r></a:p></c:rich></c:tx>'
            f'<c:overlay val="0"/></c:title>')


def _col(i):
    return chr(ord("A") + i)


def chart_xml(spec):
    """spec: type ('bar'|'line'), cats, series [{name, values, color, dash?, labels?: {idx: pos}}],
    ymin, ymax, major, xtitle, ytitle, label_color, grid_color, axis_color, font_sz, legend."""
    cats, series = spec["cats"], spec["series"]
    n = len(cats)
    lab, grid, axc, fs = spec["label_color"], spec["grid_color"], spec["axis_color"], spec.get("font_sz", 12)
    cat_ref = f"Sheet1!$A$2:$A${n + 1}"
    cat_cache = "".join(f'<c:pt idx="{i}"><c:v>{escape(c)}</c:v></c:pt>' for i, c in enumerate(cats))
    sers = []
    for k, s in enumerate(series):
        col = _col(k + 1)
        tx = (f'<c:tx><c:strRef><c:f>Sheet1!${col}$1</c:f><c:strCache><c:ptCount val="1"/><c:pt idx="0">'
              f'<c:v>{escape(s["name"])}</c:v></c:pt></c:strCache></c:strRef></c:tx>')
        if spec["type"] == "bar":
            sppr = f'<c:spPr><a:solidFill>{_clr(s["color"])}</a:solidFill><a:ln><a:noFill/></a:ln></c:spPr><c:invertIfNegative val="0"/>'
        else:
            d = f'<a:prstDash val="{s["dash"]}"/>' if s.get("dash") else ""
            sppr = (f'<c:spPr><a:ln w="{emu(s.get("width", 3) / 72)}" cap="rnd"><a:solidFill>{_clr(s["color"])}</a:solidFill>'
                    f'{d}<a:round/></a:ln></c:spPr><c:marker><c:symbol val="circle"/><c:size val="8"/><c:spPr>'
                    f'<a:solidFill>{_clr(s["color"])}</a:solidFill><a:ln w="9525"><a:solidFill>{_clr("FFFFFF")}'
                    f'</a:solidFill></a:ln></c:spPr></c:marker>')
        dl = ""
        if s.get("labels"):
            items = "".join(
                f'<c:dLbl><c:idx val="{i}"/><c:numFmt formatCode="0.00" sourceLinked="0"/><c:spPr><a:noFill/><a:ln><a:noFill/></a:ln></c:spPr>'
                f'{_txpr(fs, s["color"], b=True)}<c:dLblPos val="{pos}"/><c:showLegendKey val="0"/><c:showVal val="1"/>'
                f'<c:showCatName val="0"/><c:showSerName val="0"/><c:showPercent val="0"/><c:showBubbleSize val="0"/></c:dLbl>'
                for i, pos in sorted(s["labels"].items()))
            dl = (f'<c:dLbls>{items}<c:showLegendKey val="0"/><c:showVal val="0"/><c:showCatName val="0"/>'
                  f'<c:showSerName val="0"/><c:showPercent val="0"/><c:showBubbleSize val="0"/></c:dLbls>')
        cat = (f'<c:cat><c:strRef><c:f>{cat_ref}</c:f><c:strCache><c:ptCount val="{n}"/>{cat_cache}'
               f'</c:strCache></c:strRef></c:cat>')
        vals = "".join(f'<c:pt idx="{i}"><c:v>{v}</c:v></c:pt>' for i, v in enumerate(s["values"]))
        val = (f'<c:val><c:numRef><c:f>Sheet1!${col}$2:${col}${n + 1}</c:f><c:numCache><c:formatCode>General</c:formatCode>'
               f'<c:ptCount val="{n}"/>{vals}</c:numCache></c:numRef></c:val>')
        smooth = '<c:smooth val="0"/>' if spec["type"] == "line" else ""
        sers.append(f'<c:ser><c:idx val="{k}"/><c:order val="{k}"/>{tx}{sppr}{dl}{cat}{val}{smooth}</c:ser>')
    if spec["type"] == "bar":
        plot = (f'<c:barChart><c:barDir val="col"/><c:grouping val="clustered"/><c:varyColors val="0"/>{"".join(sers)}'
                f'<c:gapWidth val="{spec.get("gap", 70)}"/><c:overlap val="{spec.get("overlap", -8)}"/>'
                f'<c:axId val="50010"/><c:axId val="50020"/></c:barChart>')
    else:
        plot = (f'<c:lineChart><c:grouping val="standard"/><c:varyColors val="0"/>{"".join(sers)}'
                f'<c:marker val="1"/><c:axId val="50010"/><c:axId val="50020"/></c:lineChart>')
    xt = _axis_title(spec["xtitle"], fs, lab) if spec.get("xtitle") else ""
    yt = _axis_title(spec["ytitle"], fs, lab, rot=-5400000) if spec.get("ytitle") else ""
    catax = (f'<c:catAx><c:axId val="50010"/><c:scaling><c:orientation val="minMax"/></c:scaling><c:delete val="0"/>'
             f'<c:axPos val="b"/>{xt}<c:numFmt formatCode="General" sourceLinked="0"/><c:majorTickMark val="none"/>'
             f'<c:minorTickMark val="none"/><c:tickLblPos val="nextTo"/><c:spPr><a:ln w="12700"><a:solidFill>{_clr(axc)}'
             f'</a:solidFill></a:ln></c:spPr>{_txpr(fs, lab, rot=0)}<c:crossAx val="50020"/><c:crosses val="autoZero"/>'
             f'<c:auto val="1"/><c:lblAlgn val="ctr"/><c:lblOffset val="100"/><c:noMultiLvlLbl val="0"/></c:catAx>')
    valax = (f'<c:valAx><c:axId val="50020"/><c:scaling><c:orientation val="minMax"/><c:max val="{spec["ymax"]}"/>'
             f'<c:min val="{spec["ymin"]}"/></c:scaling><c:delete val="0"/><c:axPos val="l"/><c:majorGridlines><c:spPr>'
             f'<a:ln w="9525"><a:solidFill>{_clr(grid)}</a:solidFill></a:ln></c:spPr></c:majorGridlines>{yt}'
             f'<c:numFmt formatCode="0.00" sourceLinked="0"/><c:majorTickMark val="none"/><c:minorTickMark val="none"/>'
             f'<c:tickLblPos val="nextTo"/><c:spPr><a:ln><a:noFill/></a:ln></c:spPr>{_txpr(fs, lab)}'
             f'<c:crossAx val="50010"/><c:crosses val="autoZero"/><c:crossBetween val="{"between" if spec["type"] == "bar" else "midCat"}"/>'
             f'<c:majorUnit val="{spec["major"]}"/></c:valAx>')
    legend = (f'<c:legend><c:legendPos val="{spec.get("legend", "t")}"/><c:overlay val="0"/>{_txpr(fs, lab)}</c:legend>'
              if spec.get("legend") else "")
    return (XML_HEAD + f'<c:chartSpace xmlns:c="{NS_C}" xmlns:a="{NS_A}" xmlns:r="{NS_R}"><c:date1904 val="0"/>'
            f'<c:lang val="en-US"/><c:roundedCorners val="0"/><c:chart><c:autoTitleDeleted val="1"/><c:plotArea>'
            f'<c:layout/>{plot}{catax}{valax}<c:spPr><a:noFill/><a:ln><a:noFill/></a:ln></c:spPr></c:plotArea>{legend}'
            f'<c:plotVisOnly val="1"/><c:dispBlanksAs val="gap"/></c:chart><c:spPr><a:noFill/><a:ln><a:noFill/></a:ln>'
            f'</c:spPr>{_txpr(fs, lab)}<c:externalData r:id="rId1"><c:autoUpdate val="0"/></c:externalData></c:chartSpace>')


def chart_xlsx(spec) -> bytes:
    """Tiny embedded workbook so 'Edit Data' works in PowerPoint."""
    import io
    rows = [["", *[s["name"] for s in spec["series"]]]]
    for i, c in enumerate(spec["cats"]):
        rows.append([c, *[s["values"][i] for s in spec["series"]]])
    cells = []
    for r, row in enumerate(rows, start=1):
        cs = []
        for k, v in enumerate(row):
            ref = f"{_col(k)}{r}"
            if isinstance(v, str):
                cs.append(f'<c r="{ref}" t="inlineStr"><is><t>{escape(v)}</t></is></c>')
            else:
                cs.append(f'<c r="{ref}"><v>{v}</v></c>')
        cells.append(f'<row r="{r}">{"".join(cs)}</row>')
    sheet = (XML_HEAD + '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
             f'<sheetData>{"".join(cells)}</sheetData></worksheet>')
    wb = (XML_HEAD + '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
          f'xmlns:r="{NS_R}"><sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", XML_HEAD +
                   '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="xml" ContentType="application/xml"/>'
                   f'<Override PartName="/xl/workbook.xml" ContentType="{CT}.spreadsheetml.sheet.main+xml"/>'
                   f'<Override PartName="/xl/worksheets/sheet1.xml" ContentType="{CT}.spreadsheetml.worksheet+xml"/>'
                   "</Types>")
        z.writestr("_rels/.rels", XML_HEAD + f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   f'<Relationship Id="rId1" Type="{REL}/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        z.writestr("xl/workbook.xml", wb)
        z.writestr("xl/_rels/workbook.xml.rels", XML_HEAD +
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   f'<Relationship Id="rId1" Type="{REL}/worksheet" Target="worksheets/sheet1.xml"/></Relationships>')
        z.writestr("xl/worksheets/sheet1.xml", sheet)
    return buf.getvalue()


# --------------------------------------------------------------------------- animation
class _Ids:
    def __init__(self, start):
        self.n = start - 1

    def __call__(self):
        self.n += 1
        return self.n


def _tgt(spid):
    return f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl>'


def _set_vis(ids, spid):
    return (f'<p:set><p:cBhvr><p:cTn id="{ids()}" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst>'
            f'</p:cTn>{_tgt(spid)}<p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst></p:cBhvr>'
            f'<p:to><p:strVal val="visible"/></p:to></p:set>')


def _anim(ids, spid, attr, frm, to, dur, decel=False):
    dc = ' decel="100000"' if decel else ""
    return (f'<p:anim calcmode="lin" valueType="num"><p:cBhvr additive="base"><p:cTn id="{ids()}" dur="{dur}"{dc} '
            f'fill="hold"/>{_tgt(spid)}<p:attrNameLst><p:attrName>{attr}</p:attrName></p:attrNameLst></p:cBhvr>'
            f'<p:tavLst><p:tav tm="0"><p:val><p:strVal val="{frm}"/></p:val></p:tav><p:tav tm="100000"><p:val>'
            f'<p:strVal val="{to}"/></p:val></p:tav></p:tavLst></p:anim>')


def _filt(ids, spid, filt, dur):
    return (f'<p:animEffect transition="in" filter="{filt}"><p:cBhvr><p:cTn id="{ids()}" dur="{dur}"/>{_tgt(spid)}'
            f'</p:cBhvr></p:animEffect>')


FLY = {"bottom": (4, "#ppt_x", "1+#ppt_h/2"), "left": (8, "0-#ppt_w/2", "#ppt_y"),
       "right": (2, "1+#ppt_w/2", "#ppt_y"), "top": (1, "#ppt_x", "0-#ppt_h/2")}
WIPE = {"left": (8, "wipe(left)"), "bottom": (4, "wipe(down)"), "top": (1, "wipe(up)"), "right": (2, "wipe(right)")}


def _effect(ids, spid, eff, dur, offset, node, kw):
    """Returns (xml, grpId)."""
    cls, grp = "entr", 0
    if eff == "fade":
        pid, sub = 10, 0
        body = _set_vis(ids, spid) + _filt(ids, spid, "fade", dur)
    elif eff == "float":
        pid, sub = 42, 0
        body = (_set_vis(ids, spid) + _filt(ids, spid, "fade", dur) +
                _anim(ids, spid, "ppt_x", "#ppt_x", "#ppt_x", dur) +
                _anim(ids, spid, "ppt_y", f"#ppt_y+{kw.get('rise', 0.06)}", "#ppt_y", dur, decel=True))
    elif eff == "fly":
        sub, fx, fy = FLY[kw.get("dir", "bottom")]
        pid = 2
        body = (_set_vis(ids, spid) + _anim(ids, spid, "ppt_x", fx, "#ppt_x", dur, decel=True) +
                _anim(ids, spid, "ppt_y", fy, "#ppt_y", dur, decel=True))
    elif eff == "zoom":
        pid, sub = 53, 16
        body = (_set_vis(ids, spid) + _anim(ids, spid, "ppt_w", "0", "#ppt_w", dur, decel=True) +
                _anim(ids, spid, "ppt_h", "0", "#ppt_h", dur, decel=True) + _filt(ids, spid, "fade", dur))
    elif eff == "wipe":
        sub, filt = WIPE[kw.get("dir", "left")]
        pid = 22
        body = _set_vis(ids, spid) + _filt(ids, spid, filt, dur)
    elif eff == "path":
        cls, pid, sub, grp = "path", 0, 0, 1
        body = (f'<p:animMotion origin="layout" path="{kw["path"]}" pathEditMode="relative"><p:cBhvr>'
                f'<p:cTn id="{ids()}" dur="{dur}" accel="40000" decel="60000" fill="hold"/>{_tgt(spid)}'
                f'<p:attrNameLst><p:attrName>ppt_x</p:attrName><p:attrName>ppt_y</p:attrName></p:attrNameLst>'
                f'</p:cBhvr></p:animMotion>')
    else:
        raise ValueError(eff)
    cid = ids()
    # cTn id must be allocated before children in document order is not required; ids only need uniqueness.
    xml = (f'<p:par><p:cTn id="{cid}" presetID="{pid}" presetClass="{cls}" presetSubtype="{sub}" fill="hold" '
           f'grpId="{grp}" nodeType="{node}"><p:stCondLst><p:cond delay="{offset}"/></p:stCondLst>'
           f'<p:childTnLst>{body}</p:childTnLst></p:cTn></p:par>')
    return xml, grp


def timing_xml(groups, spids, kinds):
    """groups: one list of steps per click (right arrow / space / mouse click). Within a click, steps are chained
    'after previous'; a step = {'delay': ms, 'items': [(name, effect, {dur, offset, ...})]} whose items run
    'with previous'. Returns (xml, number of clicks, total animation ms)."""
    groups = [g for g in groups if g]
    if not groups:
        return "", 0, 0
    ids = _Ids(3)
    clicks, bld, total = [], [], 0
    for g in groups:
        gid = ids()
        t, inner = 0, []
        for si, st in enumerate(g):
            start = t + st.get("delay", 0)
            effs, end = [], start
            for k, (name, eff, kw) in enumerate(st["items"]):
                dur, off = kw.get("dur", 500), kw.get("offset", 0)
                node = ("clickEffect" if si == 0 else "afterEffect") if k == 0 else "withEffect"
                xml, grp = _effect(ids, spids[name], eff, dur, off, node, kw)
                effs.append(xml)
                end = max(end, start + off + dur)
                if kinds[name] == "sp" and (spids[name], grp) not in bld:
                    bld.append((spids[name], grp))
            inner.append(f'<p:par><p:cTn id="{ids()}" fill="hold"><p:stCondLst><p:cond delay="{start}"/></p:stCondLst>'
                         f'<p:childTnLst>{"".join(effs)}</p:childTnLst></p:cTn></p:par>')
            t = end
        total += t
        clicks.append(f'<p:par><p:cTn id="{gid}" fill="hold"><p:stCondLst><p:cond delay="indefinite"/></p:stCondLst>'
                      f'<p:childTnLst>{"".join(inner)}</p:childTnLst></p:cTn></p:par>')
    seq = (f'<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>'
           f'{"".join(clicks)}</p:childTnLst></p:cTn><p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/>'
           f'</p:tgtEl></p:cond></p:prevCondLst><p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/>'
           f'</p:tgtEl></p:cond></p:nextCondLst></p:seq>')
    bl = "".join(f'<p:bldP spid="{s}" grpId="{g}" animBg="1"/>' for s, g in bld)
    return (f'<p:timing><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot">'
            f'<p:childTnLst>{seq}</p:childTnLst></p:cTn></p:par></p:tnLst>'
            f'{f"<p:bldLst>{bl}</p:bldLst>" if bl else ""}</p:timing>'), len(clicks), total


# --------------------------------------------------------------------------- slide
class Slide:
    def __init__(self, bg="FFFFFF", transition="fade"):
        self.bg, self.transition = bg, transition
        self.items, self.groups, self.notes = [], [], ""

    @property
    def steps(self):
        return [st for g in self.groups for st in g]

    def add(self, *items):
        self.items.extend(items)
        return items[0] if len(items) == 1 else items

    def _step(self, names, eff, dur, stagger, delay, kw):
        names = [names] if isinstance(names, str) else names
        return dict(delay=delay, items=[(n, eff, dict(kw, dur=dur, offset=k * stagger)) for k, n in enumerate(names)])

    def go(self, names, eff="fade", dur=500, stagger=0, delay=0, **kw):
        """New click (right arrow); several names run together, offset by `stagger` ms."""
        self.groups.append([self._step(names, eff, dur, stagger, delay, kw)])

    def then(self, names, eff="fade", dur=500, stagger=0, delay=0, **kw):
        """Same click, starts after the previous step finishes."""
        self.groups[-1].append(self._step(names, eff, dur, stagger, delay, kw))

    def also(self, names, eff="fade", dur=500, offset=0, stagger=0, **kw):
        """Add to the last step ('with previous')."""
        names = [names] if isinstance(names, str) else names
        for k, n in enumerate(names):
            self.groups[-1][-1]["items"].append((n, eff, dict(kw, dur=dur, offset=offset + k * stagger)))


# --------------------------------------------------------------------------- package
def _theme(name, colors, major, minor):
    c = "".join(f'<a:{k}><a:srgbClr val="{v}"/></a:{k}>' for k, v in colors.items())
    solid = '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
    lns = "".join(f'<a:ln w="{w}"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln>' for w in (6350, 12700, 19050))
    return (XML_HEAD + f'<a:theme xmlns:a="{NS_A}" name="{escape(name)}"><a:themeElements><a:clrScheme name="{escape(name)}">{c}'
            f'</a:clrScheme><a:fontScheme name="{escape(name)}"><a:majorFont><a:latin typeface="{major}"/><a:ea typeface=""/>'
            f'<a:cs typeface=""/></a:majorFont><a:minorFont><a:latin typeface="{minor}"/><a:ea typeface=""/><a:cs typeface=""/>'
            f'</a:minorFont></a:fontScheme><a:fmtScheme name="{escape(name)}"><a:fillStyleLst>{solid * 3}</a:fillStyleLst>'
            f'<a:lnStyleLst>{lns}</a:lnStyleLst><a:effectStyleLst>{"<a:effectStyle><a:effectLst/></a:effectStyle>" * 3}'
            f'</a:effectStyleLst><a:bgFillStyleLst>{solid * 3}</a:bgFillStyleLst></a:fmtScheme></a:themeElements>'
            f'<a:objectDefaults/><a:extraClrSchemeLst/></a:theme>')


EMPTY_TREE = ('<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm>'
              '<a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>')
CLRMAP = ('bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" '
          'accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"')


def _rels(rels):
    body = "".join(f'<Relationship Id="{i}" Type="{REL}/{t}" Target="{escape(tg)}"/>' for i, t, tg in rels)
    return XML_HEAD + f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{body}</Relationships>'


def write_pptx(path, slides, theme, title="", author=""):
    files, media, charts = {}, {}, []
    overrides = []

    def ov(part, ctype):
        overrides.append(f'<Override PartName="/{part}" ContentType="{ctype}"/>')

    theme_xml = _theme(theme["name"], theme["colors"], theme["major"], theme["minor"])
    files["ppt/theme/theme1.xml"] = theme_xml
    files["ppt/theme/theme2.xml"] = theme_xml
    ov("ppt/theme/theme1.xml", f"{CT}.theme+xml")
    ov("ppt/theme/theme2.xml", f"{CT}.theme+xml")

    files["ppt/slideMasters/slideMaster1.xml"] = (
        XML_HEAD + f'<p:sldMaster {NSDECL}><p:cSld><p:bg><p:bgRef idx="1001"><a:schemeClr val="bg1"/></p:bgRef></p:bg>'
        f'<p:spTree>{EMPTY_TREE}</p:spTree></p:cSld><p:clrMap {CLRMAP}/><p:sldLayoutIdLst>'
        f'<p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst><p:txStyles><p:titleStyle><a:lvl1pPr>'
        f'<a:defRPr sz="3200"><a:latin typeface="+mj-lt"/></a:defRPr></a:lvl1pPr></p:titleStyle><p:bodyStyle><a:lvl1pPr>'
        f'<a:defRPr sz="1600"><a:latin typeface="+mn-lt"/></a:defRPr></a:lvl1pPr></p:bodyStyle><p:otherStyle><a:lvl1pPr>'
        f'<a:defRPr sz="1400"><a:latin typeface="+mn-lt"/></a:defRPr></a:lvl1pPr></p:otherStyle></p:txStyles></p:sldMaster>')
    files["ppt/slideMasters/_rels/slideMaster1.xml.rels"] = _rels(
        [("rId1", "slideLayout", "../slideLayouts/slideLayout1.xml"), ("rId2", "theme", "../theme/theme1.xml")])
    ov("ppt/slideMasters/slideMaster1.xml", f"{CT}.presentationml.slideMaster+xml")
    files["ppt/slideLayouts/slideLayout1.xml"] = (
        XML_HEAD + f'<p:sldLayout {NSDECL} type="blank" preserve="1"><p:cSld name="Blank"><p:spTree>{EMPTY_TREE}'
        f'</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>')
    files["ppt/slideLayouts/_rels/slideLayout1.xml.rels"] = _rels([("rId1", "slideMaster", "../slideMasters/slideMaster1.xml")])
    ov("ppt/slideLayouts/slideLayout1.xml", f"{CT}.presentationml.slideLayout+xml")

    files["ppt/notesMasters/notesMaster1.xml"] = (
        XML_HEAD + f'<p:notesMaster {NSDECL}><p:cSld><p:bg><p:bgRef idx="1001"><a:schemeClr val="bg1"/></p:bgRef></p:bg>'
        f'<p:spTree>{EMPTY_TREE}'
        '<p:sp><p:nvSpPr><p:cNvPr id="2" name="Slide Image Placeholder 1"/><p:cNvSpPr><a:spLocks noGrp="1" noRot="1" '
        'noChangeAspect="1"/></p:cNvSpPr><p:nvPr><p:ph type="sldImg" idx="2"/></p:nvPr></p:nvSpPr><p:spPr><a:xfrm>'
        '<a:off x="685800" y="1143000"/><a:ext cx="5486400" cy="3086100"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/>'
        '</a:prstGeom><a:noFill/><a:ln w="12700"><a:solidFill><a:prstClr val="black"/></a:solidFill></a:ln></p:spPr></p:sp>'
        '<p:sp><p:nvSpPr><p:cNvPr id="3" name="Notes Placeholder 2"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr>'
        '<p:nvPr><p:ph type="body" sz="quarter" idx="3"/></p:nvPr></p:nvSpPr><p:spPr><a:xfrm><a:off x="685800" '
        'y="4400550"/><a:ext cx="5486400" cy="3600450"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>'
        '<p:txBody><a:bodyPr vert="horz" lIns="91440" tIns="45720" rIns="91440" bIns="45720" rtlCol="0"/><a:lstStyle/>'
        '<a:p><a:endParaRPr lang="en-US"/></a:p></p:txBody></p:sp>'
        f'</p:spTree></p:cSld><p:clrMap {CLRMAP}/><p:notesStyle><a:lvl1pPr marL="0" algn="l" defTabSz="914400" rtl="0" '
        'eaLnBrk="1" latinLnBrk="0" hangingPunct="1"><a:defRPr sz="1200" kern="1200"><a:solidFill><a:schemeClr val="tx1"/>'
        '</a:solidFill><a:latin typeface="+mn-lt"/><a:ea typeface="+mn-ea"/><a:cs typeface="+mn-cs"/></a:defRPr>'
        '</a:lvl1pPr></p:notesStyle></p:notesMaster>')
    files["ppt/notesMasters/_rels/notesMaster1.xml.rels"] = _rels([("rId1", "theme", "../theme/theme2.xml")])
    ov("ppt/notesMasters/notesMaster1.xml", f"{CT}.presentationml.notesMaster+xml")

    durations = []
    for n, s in enumerate(slides, start=1):
        rels = [("rId1", "slideLayout", "../slideLayouts/slideLayout1.xml")]
        spids, kinds, counter = {}, {}, _Ids(2)

        def rid_for(target, typ):
            for i, t, tg in rels:
                if tg == target:
                    return i
            rid = f"rId{len(rels) + 1}"
            rels.append((rid, typ, target))
            return rid

        def render(item):
            sid = counter()
            if item["name"] in spids:
                raise ValueError(f"duplicate shape name {item['name']!r} on slide {n}")
            spids[item["name"]], kinds[item["name"]] = sid, item["kind"]
            k = item["kind"]
            if k == "sp":
                return _sp_xml(item, sid)
            if k == "cxn":
                return _cxn_xml(item, sid)
            if k == "pic":
                img = item["img"]
                if img not in media:
                    media[img] = f"image{len(media) + 1}.png"
                return _pic_xml(item, sid, rid_for(f"../media/{media[img]}", "image"))
            if k == "chart":
                charts.append(item["spec"])
                cn = len(charts)
                return _chart_frame_xml(item, sid, rid_for(f"../charts/chart{cn}.xml", "chart"))
            if k == "grp":
                kids = "".join(render(c) for c in item["children"])
                return (f'<p:grpSp><p:nvGrpSpPr><p:cNvPr id="{sid}" name="{escape(item["name"])}"/><p:cNvGrpSpPr/>'
                        f'<p:nvPr/></p:nvGrpSpPr><p:grpSpPr>{_xfrm(item["x"], item["y"], item["w"], item["h"], child=True)}'
                        f'</p:grpSpPr>{kids}</p:grpSp>')
            raise ValueError(k)

        body = "".join(render(it) for it in s.items)
        timing, nclicks, dur = timing_xml(s.groups, spids, kinds)
        durations.append((nclicks, dur))
        trans = f'<p:transition spd="med"><p:{s.transition}/></p:transition>' if s.transition else ""
        files[f"ppt/slides/slide{n}.xml"] = (
            XML_HEAD + f'<p:sld {NSDECL}><p:cSld><p:bg><p:bgPr><a:solidFill>{_clr(s.bg)}</a:solidFill><a:effectLst/>'
            f'</p:bgPr></p:bg><p:spTree>{EMPTY_TREE}{body}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/>'
            f'</p:clrMapOvr>{trans}{timing}</p:sld>')
        rels.append((f"rId{len(rels) + 1}", "notesSlide", f"../notesSlides/notesSlide{n}.xml"))
        files[f"ppt/slides/_rels/slide{n}.xml.rels"] = _rels(rels)
        ov(f"ppt/slides/slide{n}.xml", f"{CT}.presentationml.slide+xml")

        note_paras = "".join(
            f'<a:p><a:r><a:rPr lang="en-US" dirty="0"/><a:t>{escape(para)}</a:t></a:r></a:p>'
            for para in s.notes.strip().split("\n\n"))
        files[f"ppt/notesSlides/notesSlide{n}.xml"] = (
            XML_HEAD + f'<p:notes {NSDECL}><p:cSld><p:spTree>{EMPTY_TREE}'
            '<p:sp><p:nvSpPr><p:cNvPr id="2" name="Slide Image Placeholder 1"/><p:cNvSpPr><a:spLocks noGrp="1" '
            'noRot="1" noChangeAspect="1"/></p:cNvSpPr><p:nvPr><p:ph type="sldImg"/></p:nvPr></p:nvSpPr><p:spPr/></p:sp>'
            '<p:sp><p:nvSpPr><p:cNvPr id="3" name="Notes Placeholder 2"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr>'
            '<p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/>'
            f'{note_paras}</p:txBody></p:sp></p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:notes>')
        files[f"ppt/notesSlides/_rels/notesSlide{n}.xml.rels"] = _rels(
            [("rId1", "notesMaster", "../notesMasters/notesMaster1.xml"), ("rId2", "slide", f"../slides/slide{n}.xml")])
        ov(f"ppt/notesSlides/notesSlide{n}.xml", f"{CT}.presentationml.notesSlide+xml")

    for cn, spec in enumerate(charts, start=1):
        files[f"ppt/charts/chart{cn}.xml"] = chart_xml(spec)
        files[f"ppt/charts/_rels/chart{cn}.xml.rels"] = _rels(
            [("rId1", "package", f"../embeddings/Microsoft_Excel_Worksheet{cn}.xlsx")])
        files[f"ppt/embeddings/Microsoft_Excel_Worksheet{cn}.xlsx"] = chart_xlsx(spec)
        ov(f"ppt/charts/chart{cn}.xml", f"{CT}.drawingml.chart+xml")

    sld_ids = "".join(f'<p:sldId id="{255 + n}" r:id="rId{9 + n}"/>' for n in range(1, len(slides) + 1))
    files["ppt/presentation.xml"] = (
        XML_HEAD + f'<p:presentation {NSDECL} saveSubsetFonts="1"><p:sldMasterIdLst><p:sldMasterId id="2147483648" '
        f'r:id="rId1"/></p:sldMasterIdLst><p:notesMasterIdLst><p:notesMasterId r:id="rId2"/></p:notesMasterIdLst>'
        f'<p:sldIdLst>{sld_ids}</p:sldIdLst><p:sldSz cx="12192000" cy="6858000"/><p:notesSz cx="6858000" cy="9144000"/>'
        f'</p:presentation>')
    prels = [("rId1", "slideMaster", "slideMasters/slideMaster1.xml"), ("rId2", "notesMaster", "notesMasters/notesMaster1.xml"),
             ("rId3", "presProps", "presProps.xml"), ("rId4", "viewProps", "viewProps.xml"),
             ("rId5", "theme", "theme/theme1.xml"), ("rId6", "tableStyles", "tableStyles.xml")]
    prels += [(f"rId{9 + n}", "slide", f"slides/slide{n}.xml") for n in range(1, len(slides) + 1)]
    files["ppt/_rels/presentation.xml.rels"] = _rels(prels)
    ov("ppt/presentation.xml", f"{CT}.presentationml.presentation.main+xml")
    files["ppt/presProps.xml"] = XML_HEAD + f"<p:presentationPr {NSDECL}/>"
    files["ppt/viewProps.xml"] = (XML_HEAD + f'<p:viewPr {NSDECL}><p:normalViewPr><p:restoredLeft sz="15620"/>'
                                  '<p:restoredTop sz="80000"/></p:normalViewPr><p:gridSpacing cx="76200" cy="76200"/></p:viewPr>')
    files["ppt/tableStyles.xml"] = XML_HEAD + f'<a:tblStyleLst xmlns:a="{NS_A}" def="{{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}}"/>'
    ov("ppt/presProps.xml", f"{CT}.presentationml.presProps+xml")
    ov("ppt/viewProps.xml", f"{CT}.presentationml.viewProps+xml")
    ov("ppt/tableStyles.xml", f"{CT}.presentationml.tableStyles+xml")

    files["docProps/core.xml"] = (
        XML_HEAD + '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        f'<dc:title>{escape(title)}</dc:title><dc:creator>{escape(author)}</dc:creator>'
        '<dcterms:created xsi:type="dcterms:W3CDTF">2026-12-08T00:00:00Z</dcterms:created>'
        '<dcterms:modified xsi:type="dcterms:W3CDTF">2026-12-08T00:00:00Z</dcterms:modified></cp:coreProperties>')
    files["docProps/app.xml"] = (
        XML_HEAD + '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
        f'<Application>Microsoft Office PowerPoint</Application><PresentationFormat>Widescreen</PresentationFormat>'
        f'<Slides>{len(slides)}</Slides><Notes>{len(slides)}</Notes></Properties>')
    ov("docProps/core.xml", "application/vnd.openxmlformats-package.core-properties+xml")
    ov("docProps/app.xml", f"{CT}.extended-properties+xml")
    files["_rels/.rels"] = _rels([("rId1", "officeDocument", "ppt/presentation.xml")]).replace(
        "</Relationships>",
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" '
        'Target="docProps/core.xml"/><Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
        'relationships/extended-properties" Target="docProps/app.xml"/></Relationships>')
    files["[Content_Types].xml"] = (
        XML_HEAD + '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>'
        f'<Default Extension="xlsx" ContentType="{CT}.spreadsheetml.sheet"/>{"".join(overrides)}</Types>')

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", files.pop("[Content_Types].xml"))
        z.writestr("_rels/.rels", files.pop("_rels/.rels"))
        for name, data in files.items():
            z.writestr(name, data)
        for src, name in media.items():
            z.write(src, f"ppt/media/{name}")
    return durations
