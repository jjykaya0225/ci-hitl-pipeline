"""
07_report.py  --  6단계: 결과를 현업 엔지니어가 읽는 보고서로 만든다 (HTML + Word)

06_answer.py 가 남긴 answer_*.jsonl 은 프로그램용 형식이라 사람이 읽기 어렵다.
이 파일은 그것을 웨이퍼 한 장당 카드 한 장으로 풀어 쓴다. API 를 다시 부르지 않는다.

    판정 4가지
      조치안          신뢰도 기준 이상 + 근거 일치 + 인용 검증 통과
      조치안(검토 필요) 신뢰도 기준 이상이지만 LLM 이 '근거 부족'을 표시
      엔지니어 확인 필요 신뢰도 기준 미만 -> LLM 을 부르지 않음
      사용 금지        인용 검증 실패 (없는 사례를 인용했거나 근거 없는 조치가 있음)

사용법
    python src/wm811k/07_report.py                       # 가장 최근 결과로
    python src/wm811k/07_report.py data/eval/answer_live_eval.jsonl
    python src/wm811k/07_report.py --no-eval-info        # 평가용 정답 칸 숨김 (현업 배포용)
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORPUS = ROOT / "data" / "corpus" / "reports.jsonl"
HOLDOUT = ROOT / "data" / "eval" / "holdout_queries.jsonl"
EVAL_DIR = ROOT / "data" / "eval"
OUT_DIR = ROOT / "reports"

EV_LABELS = [("defect_density", "불량률", "{:.1%}"),
             ("edge_concentration", "외곽 집중도", "{:.2f}"),
             ("center_concentration", "중심 집중도", "{:.2f}"),
             ("donut_score", "도넛 점수", "{:.2f}"),
             ("n_components", "결함 덩어리 수", "{:d}"),
             ("largest_component_frac", "최대 덩어리 비율", "{:.2f}")]

VERDICT = {
    "ok":      ("조치안", "#1a7f37", "#e8f5ec"),
    "review":  ("조치안 · 엔지니어 검토 필요", "#9a6700", "#fff4d6"),
    "escalate": ("엔지니어 확인 필요", "#b42318", "#fdecea"),
    "blocked": ("사용 금지 · 인용 검증 실패", "#ffffff", "#b42318"),
}


def verdict(r: dict) -> str:
    if r["route"] == "ESCALATE":
        return "escalate"
    if not r["check"]["ok"]:
        return "blocked"
    return "review" if r["answer"].get("insufficient_evidence") else "ok"


def load_cases() -> dict:
    out = {}
    for p in (CORPUS, HOLDOUT):
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            out[r["case_id"]] = r
    return out


def fmt_ev(ev: dict) -> list[tuple[str, str]]:
    res = []
    for k, lab, f in EV_LABELS:
        if k in ev:
            v = ev[k]
            res.append((lab, f.format(int(v)) if "d" in f else f.format(float(v))))
    return res


def summarize(recs: list[dict], summ: dict | None) -> dict:
    v = [verdict(r) for r in recs]
    return {
        "n": len(recs),
        "ok": v.count("ok"), "review": v.count("review"),
        "escalate": v.count("escalate"), "blocked": v.count("blocked"),
        "llm": sum(r["route"] == "AUTO" for r in recs),
        "cite_pass": sum(1 for r in recs if r["route"] == "AUTO" and r["check"]["ok"]),
        "model": next((r["meta"]["model"] for r in recs if r.get("meta")), "-"),
        "tau": recs[0]["tau"] if recs else None,
        "routing": (summ or {}).get("routing"),
    }


# ==========================================================================
# HTML
# ==========================================================================
CSS = """
:root{--ink:#1f2328;--sub:#59636e;--line:#d1d9e0;--bg:#ffffff;--soft:#f6f8fa;--acc:#0b5394}
*{box-sizing:border-box}
body{margin:0;background:var(--soft);color:var(--ink);font:15px/1.6 "Malgun Gothic","Apple SD Gothic Neo",sans-serif}
.wrap{max-width:920px;margin:0 auto;padding:28px 16px 60px}
h1{font-size:24px;margin:0 0 4px}
.meta{color:var(--sub);font-size:13px;margin-bottom:18px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:14px 0}
.kpi{background:var(--bg);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.kpi b{display:block;font-size:24px}
.kpi span{font-size:12.5px;color:var(--sub)}
.legend{background:var(--bg);border:1px solid var(--line);border-radius:10px;padding:12px 16px;font-size:13.5px}
.legend div{margin:3px 0}
.pill{display:inline-block;border-radius:999px;padding:1px 10px;font-size:12.5px;font-weight:700}
table.idx{width:100%;border-collapse:collapse;background:var(--bg);border:1px solid var(--line);border-radius:10px;overflow:hidden;font-size:13.5px;margin-top:14px}
table.idx th,table.idx td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left}
table.idx th{background:var(--soft);white-space:nowrap}
table.idx td:nth-child(-n+3),table.ref td:nth-child(-n+3),table.ref th{white-space:nowrap}
table.idx a{color:var(--acc);text-decoration:none;font-weight:700}
.card{background:var(--bg);border:1px solid var(--line);border-radius:12px;margin:18px 0;overflow:hidden;break-inside:avoid}
.card .hd{padding:12px 16px;display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;border-bottom:1px solid var(--line)}
.card .hd h2{margin:0;font-size:18px}
.card .hd .ci{color:var(--sub);font-size:13px}
.card .bd{padding:12px 16px}
.k{font-size:12.5px;font-weight:700;color:var(--sub);margin:10px 0 2px}
.ev{display:flex;flex-wrap:wrap;gap:6px}
.ev span{background:var(--soft);border:1px solid var(--line);border-radius:6px;padding:1px 8px;font-size:12.5px}
ol.acts{margin:4px 0 0;padding-left:22px}
ol.acts li{margin:4px 0}
.cite{font-size:12.5px;color:var(--acc);white-space:nowrap}
.warn{background:#fff4d6;border-left:4px solid #9a6700;padding:8px 12px;border-radius:4px;font-size:14px;margin-top:10px}
.stop{background:#fdecea;border-left:4px solid #b42318;padding:8px 12px;border-radius:4px;font-size:14px}
table.ref{width:100%;border-collapse:collapse;font-size:13px;margin-top:4px}
table.ref th,table.ref td{border-top:1px solid var(--line);padding:5px 6px;text-align:left;vertical-align:top}
table.ref th{color:var(--sub);font-weight:700}
.chk{font-size:13px;margin-top:10px}
.eval{font-size:12px;color:var(--sub);margin-top:8px;border-top:1px dashed var(--line);padding-top:6px}
@media (max-width:600px){table.ref td:nth-child(4),table.ref th:nth-child(4){display:none}}
@media print{body{background:#fff}.card{border-color:#999}}
"""


def pill(v: str) -> str:
    lab, fg, bg = VERDICT[v]
    return f'<span class="pill" style="color:{fg};background:{bg}">{lab}</span>'


def to_html(recs, cases, S, src_name, eval_info: bool) -> str:
    e = html.escape
    h = [f"<!doctype html><html lang='ko'><head><meta charset='utf-8'>"
         f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
         f"<title>웨이퍼 결함 조치안 보고서</title><style>{CSS}</style></head><body><div class='wrap'>"]
    h.append("<h1>웨이퍼 결함 조치안 보고서</h1>")
    h.append(f"<div class='meta'>생성 {datetime.now():%Y-%m-%d %H:%M} · 원본 {e(src_name)} · "
             f"모델 {e(S['model'])} · 자동 처리 기준 신뢰도 {S['tau']:.2f}</div>")
    h.append("<div class='kpis'>"
             f"<div class='kpi'><b>{S['n']}</b><span>접수된 웨이퍼</span></div>"
             f"<div class='kpi'><b style='color:#1a7f37'>{S['ok']}</b><span>조치안 (근거 일치)</span></div>"
             f"<div class='kpi'><b style='color:#9a6700'>{S['review']}</b><span>조치안 · 검토 필요</span></div>"
             f"<div class='kpi'><b style='color:#b42318'>{S['escalate']}</b><span>엔지니어 확인 필요</span></div>"
             f"<div class='kpi'><b>{S['cite_pass']}/{S['llm']}</b><span>인용 검증 통과</span></div>"
             "</div>")
    h.append("<div class='legend'><b>읽는 법</b>"
             f"<div>{pill('ok')} 과거 사례가 한 원인을 가리킴. 순서대로 점검</div>"
             f"<div>{pill('review')} AI가 조치안을 냈지만 근거가 엇갈린다고 스스로 표시함. 주의 문구를 먼저 읽을 것</div>"
             f"<div>{pill('escalate')} 과거 기록과 수치가 맞지 않아 AI에 묻지 않음. 참고 사례만 첨부</div>"
             f"<div>{pill('blocked')} AI가 없는 사례를 인용함. 내용을 쓰지 말 것</div>"
             "<div style='color:#59636e;margin-top:4px'>조치마다 붙은 사례 번호(WM-xxxxx)는 실제 검색된 과거 기록이며, "
             "프로그램이 번호를 다시 대조해 확인했습니다. 단, 조치 내용이 맞는지는 현장 확인이 필요합니다.</div></div>")

    order = {"blocked": 0, "escalate": 1, "review": 2, "ok": 3}
    recs = sorted(recs, key=lambda r: (order[verdict(r)], -r["CI"]))
    h.append("<table class='idx'><tr><th>웨이퍼</th><th>판정</th><th>신뢰도</th><th>한 줄 요약</th></tr>")
    for r in recs:
        v = verdict(r)
        one = (r["answer"] or {}).get("likely_cause") or "처음 보는 유형 가능성 → 엔지니어 확인"
        one = one if len(one) < 60 else one[:58] + "…"
        h.append(f"<tr><td><a href='#{r['case_id']}'>{r['case_id']}</a></td><td>{pill(v)}</td>"
                 f"<td>{r['CI']:.2f}</td><td>{e(one)}</td></tr>")
    h.append("</table>")

    for r in recs:
        v = verdict(r)
        q = cases.get(r["case_id"], {})
        h.append(f"<div class='card' id='{r['case_id']}'><div class='hd'><h2>{r['case_id']}</h2>{pill(v)}"
                 f"<span class='ci'>신뢰도 {r['CI']:.2f} / 기준 {r['tau']:.2f}</span></div><div class='bd'>")
        if q.get("evidence"):
            h.append("<div class='k'>측정값</div><div class='ev'>" + "".join(
                f"<span>{lab} {val}</span>" for lab, val in fmt_ev(q["evidence"])) + "</div>")
        a = r.get("answer")
        if v == "escalate":
            h.append("<div class='k'>판정 이유</div><div class='stop'>과거 기록 중 수치가 충분히 가까운 사례가 없습니다. "
                     "처음 보는 유형일 수 있어 AI 조치안을 만들지 않았습니다. 아래 사례는 참고만 하세요.</div>")
        elif a and "_error" not in a:
            h.append(f"<div class='k'>요약</div><div>{e(a['summary'])}</div>")
            h.append(f"<div class='k'>추정 원인</div><div>{e(a['likely_cause'])}</div>")
            h.append("<div class='k'>조치 순서</div><ol class='acts'>")
            for act in a["actions"]:
                ids = ", ".join(act["cited_case_ids"]) or "근거 없음"
                h.append(f"<li>{e(act['step'])} <span class='cite'>근거 {e(ids)}</span></li>")
            h.append("</ol>")
            if a.get("insufficient_evidence") or a.get("uncertainty_note"):
                tag = "근거 부족 · " if a.get("insufficient_evidence") else ""
                h.append(f"<div class='warn'><b>{tag}주의</b> {e(a.get('uncertainty_note', ''))}</div>")
        elif a:
            h.append(f"<div class='stop'>조치안 생성 실패 ({e(a['_error'])})</div>")

        h.append("<div class='k'>검색된 과거 사례</div><table class='ref'>"
                 "<tr><th>사례</th><th>유형</th><th>유사도</th><th>당시 추정 원인</th></tr>")
        for cid, typ, sim in r["retrieved"]:
            ref = cases.get(cid, {})
            cause = ref.get("suspected_cause", "")
            cause = cause if len(cause) < 70 else cause[:68] + "…"
            h.append(f"<tr><td>{cid}</td><td>{e(typ)}</td><td>{sim:.2f}</td><td>{e(cause)}</td></tr>")
        h.append("</table>")
        c = r.get("check")
        if c:
            if c["ok"]:
                h.append(f"<div class='chk'>✔ 인용 검증 통과 · 인용 {c['n_citations']}건 모두 검색 결과 안에 있음</div>")
            else:
                h.append(f"<div class='chk' style='color:#b42318'>✘ 인용 검증 실패 · 없는 사례 {c.get('invalid_ids')}"
                         f", 근거 없는 조치 {c.get('uncited_actions')}</div>")
        if eval_info:
            h.append(f"<div class='eval'>평가용 정답: 실제 유형 {e(r['true_type'])} · "
                     f"{'사례집에 있는 유형' if r['group'] == 'in_corpus' else '사례집에 없는 유형'}</div>")
        h.append("</div></div>")
    h.append("</div></body></html>")
    return "\n".join(h)


# ==========================================================================
# Word
# ==========================================================================
def to_docx(recs, cases, S, src_name, eval_info: bool, path: Path):
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Mm, Pt, RGBColor

    def shade(cell, hex_):
        tcPr = cell._tc.get_or_add_tcPr()
        s = OxmlElement("w:shd")
        s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), hex_)
        tcPr.append(s)

    def rgb(h):
        return RGBColor.from_string(h.lstrip("#").upper())

    d = Document()
    sec = d.sections[0]
    sec.page_width, sec.page_height = Mm(210), Mm(297)
    sec.left_margin = sec.right_margin = Mm(20)
    sec.top_margin = sec.bottom_margin = Mm(18)
    st = d.styles["Normal"]
    st.font.name = "Malgun Gothic"; st.font.size = Pt(10)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Malgun Gothic")
    for s in ("Heading 1", "Heading 2", "Heading 3"):
        d.styles[s].font.name = "Malgun Gothic"
        d.styles[s].element.rPr.rFonts.set(qn("w:eastAsia"), "Malgun Gothic")

    def para(text="", bold=False, color=None, size=None, after=2):
        p = d.add_paragraph()
        p.paragraph_format.space_after = Pt(after)
        if text:
            r = p.add_run(text); r.bold = bold
            if color: r.font.color.rgb = rgb(color)
            if size: r.font.size = Pt(size)
        return p

    d.add_heading("웨이퍼 결함 조치안 보고서", 1)
    para(f"생성 {datetime.now():%Y-%m-%d %H:%M} · 원본 {src_name} · 모델 {S['model']} · "
         f"자동 처리 기준 신뢰도 {S['tau']:.2f}", color="59636e", size=9, after=8)

    t = d.add_table(rows=2, cols=5); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, (lab, val, col) in enumerate([("접수", S["n"], "1f2328"), ("조치안", S["ok"], "1a7f37"),
                                         ("검토 필요", S["review"], "9a6700"),
                                         ("엔지니어 확인", S["escalate"], "b42318"),
                                         ("인용 검증", f"{S['cite_pass']}/{S['llm']}", "1f2328")]):
        c0, c1 = t.cell(0, i), t.cell(1, i)
        c0.text = ""; r = c0.paragraphs[0].add_run(str(val)); r.bold = True; r.font.size = Pt(16)
        r.font.color.rgb = rgb(col)
        c1.text = lab; shade(c0, "F6F8FA"); shade(c1, "F6F8FA")

    d.add_heading("읽는 법", 3)
    for v, txt in (("ok", "과거 사례가 한 원인을 가리킴. 순서대로 점검"),
                   ("review", "AI가 근거가 엇갈린다고 스스로 표시함. 주의 문구를 먼저 읽을 것"),
                   ("escalate", "과거 기록과 수치가 맞지 않아 AI에 묻지 않음. 참고 사례만 첨부"),
                   ("blocked", "AI가 없는 사례를 인용함. 내용을 쓰지 말 것")):
        lab, fg, bg = VERDICT[v]
        p = para()
        r = p.add_run(f"[{lab}] "); r.bold = True
        r.font.color.rgb = rgb(bg if v == "blocked" else fg)
        p.add_run(txt)
    para("조치마다 붙은 사례 번호는 실제 검색된 과거 기록이며 프로그램이 다시 대조해 확인했습니다. "
         "단, 조치 내용이 맞는지는 현장 확인이 필요합니다.", color="59636e", size=9, after=6)

    order = {"blocked": 0, "escalate": 1, "review": 2, "ok": 3}
    recs = sorted(recs, key=lambda r: (order[verdict(r)], -r["CI"]))

    d.add_heading("목록", 3)
    t = d.add_table(rows=1, cols=4); t.style = "Table Grid"
    for i, hname in enumerate(("웨이퍼", "판정", "신뢰도", "한 줄 요약")):
        t.rows[0].cells[i].text = hname; shade(t.rows[0].cells[i], "F6F8FA")
    for r in recs:
        v = verdict(r); lab, fg, bg = VERDICT[v]
        one = (r["answer"] or {}).get("likely_cause") or "처음 보는 유형 가능성 → 엔지니어 확인"
        one = one if len(one) < 60 else one[:58] + "…"
        row = t.add_row().cells
        row[0].text = r["case_id"]; row[2].text = f"{r['CI']:.2f}"; row[3].text = one
        rr = row[1].paragraphs[0].add_run(lab); rr.bold = True
        rr.font.color.rgb = rgb(bg if v == "blocked" else fg)
    for row in t.rows:
        for w, c in zip((Mm(24), Mm(42), Mm(16), Mm(88)), row.cells):
            c.width = w
            for p in c.paragraphs:
                for run in p.runs: run.font.size = Pt(9)

    for r in recs:
        d.add_page_break()
        v = verdict(r); lab, fg, bg = VERDICT[v]
        q = cases.get(r["case_id"], {})
        d.add_heading(r["case_id"], 2)
        p = para(after=4)
        rr = p.add_run(f"[{lab}]"); rr.bold = True; rr.font.color.rgb = rgb(bg if v == "blocked" else fg)
        p.add_run(f"   신뢰도 {r['CI']:.2f} / 기준 {r['tau']:.2f}")
        if q.get("evidence"):
            para("측정값: " + " · ".join(f"{l} {x}" for l, x in fmt_ev(q["evidence"])), color="59636e", size=9, after=6)
        a = r.get("answer")
        if v == "escalate":
            para("판정 이유", bold=True)
            para("과거 기록 중 수치가 충분히 가까운 사례가 없습니다. 처음 보는 유형일 수 있어 AI 조치안을 만들지 "
                 "않았습니다. 아래 사례는 참고만 하세요.", color="b42318", after=6)
        elif a and "_error" not in a:
            para("요약", bold=True); para(a["summary"], after=6)
            para("추정 원인", bold=True); para(a["likely_cause"], after=6)
            para("조치 순서", bold=True)
            for i, act in enumerate(a["actions"], 1):
                p = para(f"{i}. {act['step']}  ")
                ids = ", ".join(act["cited_case_ids"]) or "근거 없음"
                rr = p.add_run(f"근거 {ids}"); rr.font.size = Pt(8.5); rr.font.color.rgb = rgb("0b5394")
            if a.get("insufficient_evidence") or a.get("uncertainty_note"):
                tag = "근거 부족 · " if a.get("insufficient_evidence") else ""
                p = para(after=6); p.paragraph_format.space_before = Pt(4)
                rr = p.add_run(f"{tag}주의  "); rr.bold = True; rr.font.color.rgb = rgb("9a6700")
                p.add_run(a.get("uncertainty_note", ""))
        elif a:
            para(f"조치안 생성 실패 ({a['_error']})", color="b42318")

        para("검색된 과거 사례", bold=True)
        t = d.add_table(rows=1, cols=4); t.style = "Table Grid"
        for i, hname in enumerate(("사례", "유형", "유사도", "당시 추정 원인")):
            t.rows[0].cells[i].text = hname; shade(t.rows[0].cells[i], "F6F8FA")
        for cid, typ, sim in r["retrieved"]:
            cause = cases.get(cid, {}).get("suspected_cause", "")
            row = t.add_row().cells
            row[0].text, row[1].text, row[2].text, row[3].text = cid, typ, f"{sim:.2f}", cause
        for row in t.rows:
            for w, c in zip((Mm(22), Mm(20), Mm(15), Mm(113)), row.cells):
                c.width = w
                for p in c.paragraphs:
                    for run in p.runs: run.font.size = Pt(8.5)
        c = r.get("check")
        if c:
            if c["ok"]:
                para(f"✔ 인용 검증 통과 · 인용 {c['n_citations']}건 모두 검색 결과 안에 있음", color="1a7f37", size=9)
            else:
                para(f"✘ 인용 검증 실패 · 없는 사례 {c.get('invalid_ids')}, 근거 없는 조치 {c.get('uncited_actions')}",
                     color="b42318", size=9)
        if eval_info:
            para(f"평가용 정답: 실제 유형 {r['true_type']} · "
                 f"{'사례집에 있는 유형' if r['group'] == 'in_corpus' else '사례집에 없는 유형'}",
                 color="8c959f", size=8)
    d.save(path)


# ==========================================================================
def build(src: Path, eval_info: bool = True) -> tuple[Path, Path]:
    recs = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
    sp = src.with_name(src.stem + "_summary.json")
    summ = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else None
    cases = load_cases()
    S = summarize(recs, summ)
    OUT_DIR.mkdir(exist_ok=True)
    # 파일명은 영문으로 둔다. GitHub/htmlpreview 에서 URL 인코딩 문제가 없도록.
    # 보고서 안의 제목과 본문은 한국어 그대로다.
    stem = "action_report_" + src.stem.replace("answer_", "")
    hp, dp = OUT_DIR / f"{stem}.html", OUT_DIR / f"{stem}.docx"
    hp.write_text(to_html(recs, cases, S, src.name, eval_info), encoding="utf-8")
    to_docx(recs, cases, S, src.name, eval_info, dp)
    return hp, dp


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="?", help="answer_*.jsonl (생략하면 가장 최근 파일)")
    ap.add_argument("--no-eval-info", action="store_true", help="평가용 정답 칸 숨김")
    args = ap.parse_args()
    if args.src:
        src = Path(args.src)
    else:
        cands = sorted(EVAL_DIR.glob("answer_*.jsonl"), key=lambda p: p.stat().st_mtime)
        if not cands:
            sys.exit("[중단] data/eval/answer_*.jsonl 이 없습니다. 06_answer.py 를 먼저 실행하세요.")
        src = cands[-1]
    hp, dp = build(src, not args.no_eval_info)
    print(f"[보고서] {hp}\n[보고서] {dp}")


if __name__ == "__main__":
    main()
