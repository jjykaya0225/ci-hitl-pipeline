"""
app.py  --  CI/HITL 파이프라인 데모

질의를 넣으면 유사 사례를 찾고, 그 결과를 얼마나 믿을 수 있는지(CI)를 계산해
자동 처리할지 엔지니어에게 넘길지 보여준다.

실행
    streamlit run app.py

먼저 01~05 를 한 번 돌려 색인과 CI 점수가 있어야 한다. README 참고.
LLM 은 호출하지 않는다. 라우팅까지만 보여주고, AUTO 일 때 검색된 사례가
제시하는 조치를 그대로 띄운다.
"""
from __future__ import annotations

import json
import sys
from importlib import util as _u
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src" / "wm811k"
sys.path.insert(0, str(SRC))

CORPUS = ROOT / "data" / "corpus" / "reports.jsonl"
HOLDOUT = ROOT / "data" / "eval" / "holdout_queries.jsonl"
INDEX = ROOT / "data" / "index" / "faiss.index"
ABLATION = ROOT / "data" / "eval" / "ablation_summary.json"

st.set_page_config(page_title="CI/HITL 파이프라인", page_icon="◆", layout="wide")


def _load(name: str, fname: str):
    spec = _u.spec_from_file_location(name, SRC / fname)
    mod = _u.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@st.cache_resource(show_spinner="색인과 모델을 읽는 중… (최초 1회 20초쯤)")
def boot():
    retrieve = _load("retrieve", "04_retrieve.py")
    conf = _load("confidence", "05_confidence.py")
    rows = [json.loads(l) for l in open(CORPUS, encoding="utf-8")]
    hold = [json.loads(l) for l in open(HOLDOUT, encoding="utf-8")]
    R = retrieve.Retriever()
    ci = conf.ConfidenceIndex(rows)
    # 기준값은 08_ablation.py 가 dev 에서 고른 값을 그대로 쓴다.
    # 파일이 없을 때만 쓰는 대비값이라 숫자를 직접 적지 않고 06 에서 읽어온다.
    if ABLATION.exists():
        tau = json.loads(ABLATION.read_text(encoding="utf-8"))["tau"]
    else:
        answer = _load("answer", "06_answer.py")
        df, tau = answer.split_and_threshold()
    return R, ci, conf, rows, hold, tau


if not INDEX.exists():
    st.error("색인이 없습니다. README 의 실행 순서대로 01~05 를 먼저 돌려주세요.")
    st.code("python src/wm811k/03_embed.py", language="bash")
    st.stop()

R, ci, conf, rows, hold, TAU = boot()
by_id = {r["case_id"]: r for r in rows + hold}

# --------------------------------------------------------------------------
st.title("CI/HITL 파이프라인")
st.caption(
    "웨이퍼 결함 이슈 → 과거 유사 사례 검색 → **그 답을 믿을 수 있는지 점수화(CI)** → "
    "믿을 수 없으면 엔지니어에게 넘김(HITL). 검색은 언제나 top-k 를 돌려주므로 "
    "`retrieved ≠ relevant` 다. 이 데모의 주제는 그 간극이다."
)

# --------------------------------------------------------------------------
# 질의 고르기
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("질의")
    mode = st.radio(
        "무엇으로 검색할까요",
        ["사례집에 있는 유형", "처음 보는 유형 (홀드아웃)", "직접 입력"],
        captions=["CI 가 높게 나와야 정상",
                  "사례집에서 뺀 Donut·Near-full. CI 가 낮아야 정상",
                  "자유 문장. 현재 파이프라인의 약점 구간"],
    )

    query, truth, exclude = "", None, None
    if mode == "사례집에 있는 유형":
        t = st.selectbox("결함 유형", sorted({r["defect_type"] for r in rows}))
        cands = [r for r in rows if r["defect_type"] == t]
        c = st.selectbox("사례", [r["case_id"] for r in cands])
        query, truth, exclude = by_id[c]["search_text"], t, c
    elif mode == "처음 보는 유형 (홀드아웃)":
        t = st.selectbox("결함 유형", sorted({r["defect_type"] for r in hold}))
        cands = [r for r in hold if r["defect_type"] == t]
        c = st.selectbox("사례", [r["case_id"] for r in cands])
        query, truth = by_id[c]["search_text"], t
    else:
        query = st.text_area(
            "관측 내용을 문장으로",
            "결함이 웨이퍼 최외곽을 따라 띠 모양으로 강하게 집중되어 있다. "
            "중심부는 거의 영향받지 않았다.", height=110)

    k = st.slider("가져올 사례 수 (k)", 3, 10, 5)
    st.divider()
    st.caption(f"라우팅 기준값 τ = **{TAU:.4f}** · dev 절반에서 선택")

if not query.strip():
    st.info("왼쪽에서 질의를 고르거나 입력하세요.")
    st.stop()

st.markdown("##### 질의")
st.info(query)

# --------------------------------------------------------------------------
# 검색 + CI
# --------------------------------------------------------------------------
hits = R.search(query, k=max(k, conf.K_DECAY), exclude=exclude)
if not hits:
    st.warning("검색 결과가 없습니다.")
    st.stop()

# 질의의 근거 수치: 고른 사례면 그 값, 직접 입력이면 CI 의 수치 항목을 못 쓴다
q_case = by_id.get(exclude) or (by_id.get(c) if mode != "직접 입력" else None)
has_evidence = q_case is not None

if has_evidence:
    score = ci.score(q_case["evidence"], hits)
    CI, route = score["CI"], ("AUTO" if score["CI"] >= TAU else "ESCALATE")
else:
    score, CI, route = None, None, None

c1, c2 = st.columns([1, 1.6])

with c1:
    st.markdown("##### 신뢰도")
    if has_evidence:
        st.metric("CI", f"{CI:.3f}", delta=f"{CI - TAU:+.3f} vs 기준")
        if route == "AUTO":
            st.success("**AUTO** — 자동 처리. LLM 이 검색된 사례만 근거로 조치안 작성")
        else:
            st.error("**ESCALATE** — 엔지니어 확인 요망. LLM 을 호출하지 않음")
        st.markdown("**하위 신호**")
        for key, label in [("num_min", "수치 근접 (가중 0.7)"),
                           ("num_median", "수치 중앙값 (0.1)"),
                           ("decay_inv", "유사도 감쇠 (0.2)")]:
            st.progress(float(np.clip(score[key], 0, 1)), text=f"{label} — {score[key]:.3f}")
    else:
        st.warning(
            "직접 입력한 문장은 **근거 수치가 없어 CI 를 계산할 수 없습니다.** "
            "CI 의 80% 가 수치 근거 거리라서입니다. 실제 운영에서는 새 웨이퍼의 "
            "측정값이 함께 들어오므로 계산됩니다."
        )

with c2:
    st.markdown("##### 검색된 유사 사례")
    tbl = pd.DataFrame([{
        "순위": i + 1, "사례": h["case_id"], "결함 유형": h["defect_type"],
        "유사도": round(h["similarity"], 3), "심각도": h["severity"],
        "불량률": f"{100*h['evidence']['defect_density']:.1f}%",
    } for i, h in enumerate(hits[:k])])
    if truth:
        tbl["정답 일치"] = np.where(tbl["결함 유형"] == truth, "O", "")
    st.dataframe(tbl, hide_index=True, use_container_width=True)
    if truth:
        n_ok = int((tbl["결함 유형"] == truth).sum())
        st.caption(f"실제 결함 유형 **{truth}** · 상위 {k}건 중 일치 {n_ok}건")

# --------------------------------------------------------------------------
# 진단 + 근거
# --------------------------------------------------------------------------
st.divider()
d1, d2 = st.columns([1, 1.6])

with d1:
    st.markdown("##### 진단 정보")
    st.caption(
        "대표성·일관성은 **판별에 쓰지 않는다.** 측정해보니 AUROC 0.52 / 0.37 "
        "(일관성은 역방향)로, '검색기가 자신 있는가'를 잴 뿐 '질의가 처음 보는 "
        "유형인가'를 재지 않았다. 엔지니어 참고용으로만 보여준다."
    )
    diag = ci._diagnostics(hits[:conf.K_REPORT])
    st.dataframe(pd.DataFrame([
        {"항목": "검색된 결함 유형 수", "값": diag["n_types"]},
        {"항목": "최다 유형", "값": diag["top_type"]},
        {"항목": "서로 다른 원인 수", "값": diag["n_causes"]},
        {"항목": "대표성 (진단용)", "값": diag["representativeness"]},
        {"항목": "일관성 (진단용)", "값": diag["consistency"]},
    ]), hide_index=True, use_container_width=True)

with d2:
    st.markdown("##### 근거 수치 비교")
    if has_evidence:
        fields = conf.NUMERIC_FIELDS
        top = hits[0]
        cmp = pd.DataFrame([{
            "지표": f,
            "질의": round(q_case["evidence"][f], 3),
            "최근접 사례": round(top["evidence"][f], 3),
            "차이": round(abs(q_case["evidence"][f] - top["evidence"][f]), 3),
        } for f in fields])
        st.dataframe(cmp, hide_index=True, use_container_width=True)
        st.caption(
            f"CI 의 핵심 신호는 이 차이다. 문장으로는 비슷해 보여도 수치가 다르면 "
            f"'처음 보는 유형'으로 판정된다 (최근접 사례 {top['case_id']})."
        )
    else:
        st.caption("직접 입력 모드에서는 비교할 근거 수치가 없습니다.")

# --------------------------------------------------------------------------
# 조치안 (AUTO 일 때만)
# --------------------------------------------------------------------------
st.divider()
st.markdown("##### 조치")
if has_evidence and route == "AUTO":
    top = hits[0]
    st.success(f"자동 처리 — 아래는 최근접 사례 **{top['case_id']}** 가 제시하는 조치다.")
    st.markdown(f"**추정 원인**  \n{top['suspected_cause']}")
    st.markdown(f"**권장 조치**  \n{top['recommended_action']}")
    st.caption(
        "이 데모는 LLM 을 호출하지 않는다. 실제 파이프라인(06_answer.py)에서는 "
        "Claude 가 검색된 사례만 근거로 조치안을 쓰고, 인용한 사례 ID 가 실제 "
        "검색 결과 안에 있는지 코드가 다시 검증한다 (검증 통과율 1.000)."
    )
elif has_evidence:
    st.error(
        "**엔지니어 확인이 필요합니다.** 과거 사례로 설명되지 않는 패턴이라 "
        "자동 조치안을 생성하지 않습니다. 아래 검색 결과는 참고 자료로만 제공됩니다."
    )
    st.caption("ESCALATE 로 분류된 건은 LLM 을 호출하지 않아 비용도 들지 않는다.")
else:
    st.caption("CI 를 계산할 수 없어 라우팅 판정을 내리지 않았습니다.")
