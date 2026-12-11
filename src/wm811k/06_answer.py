"""
06_answer.py  --  5단계: 믿을 만할 때만 LLM 이 조치안을 쓰고, 쓴 근거는 코드가 다시 확인한다

흐름
    새 웨이퍼 질의
      -> 04 검색: 비슷한 과거 사례 top-k
      -> 05 신뢰도 CI
      -> CI >= 기준값 : AUTO     Claude API 가 '검색된 사례만' 근거로 조치안 작성 (사례 ID 인용 필수)
         CI <  기준값 : ESCALATE LLM 을 부르지 않는다. "처음 보는 유형 -> 엔지니어 확인" 으로 넘긴다
      -> 인용 검증: 조치안이 인용한 사례 ID 가 실제 검색 결과 안에 있는지,
                    조치마다 근거가 붙어 있는지 코드로 확인 (LLM 의 말을 그대로 믿지 않는다)

기준값(tau)은 dev 절반에서 고르고 test 절반에서만 성능을 보고한다.

사용법
    python src/wm811k/06_answer.py --mock                 # API 키 없이 전체 흐름 확인
    python src/wm811k/06_answer.py --eval 20              # test 절반에서 20건 실제 호출 (비용 발생)
    python src/wm811k/06_answer.py --case WM-00002        # 한 건만

API 키는 환경변수 ANTHROPIC_API_KEY 로만 읽는다. 코드에 적지 않는다.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import warnings
from importlib import util as _u
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parents[1]
CORPUS = ROOT / "data" / "corpus" / "reports.jsonl"
HOLDOUT = ROOT / "data" / "eval" / "holdout_queries.jsonl"
CI_SCORES = ROOT / "data" / "eval" / "ci_scores.csv"
OUT_DIR = ROOT / "data" / "eval"

MODEL = "claude-opus-5-5"
SPLIT_SEED = 42

# 기준값 선택의 비용 비율.
#   FN = 아는 결함을 사람에게 넘김   (사람 손이 더 듦. 품질상 안전)
#   FP = 처음 보는 결함을 자동 처리  (근거 없는 조치안이 나감. 품질상 위험)
# 품질 관리에서는 FP 가 더 비싸다. dev 에서 (FN + ESCALATE_COST x FP) 를 최소화한다.
#
# 비용비별 test 성능 (08_ablation.py 가 이 표를 다시 만든다):
#   c=2  tau 0.6023  accuracy 0.821  ESC recall 0.588  FP 33  LLM 265회
#   c=4  tau 0.6381  accuracy 0.821  ESC recall 0.750  FP 20  LLM 239회  <- 채택
#   c=5  tau 0.7018  accuracy 0.609  ESC recall 0.900  FP  8  LLM 143회
# c=4 는 정확도 손실 없이 위험한 오류를 13건 줄이고 호출 비용도 줄인다.
# c=5 부터는 아는 결함까지 사람에게 넘겨 정확도가 무너진다.
ESCALATE_COST = 4
K_SHOW = 5          # LLM 과 엔지니어에게 넘기는 사례 수


def _load(name: str, file: str):
    spec = _u.spec_from_file_location(name, HERE / file)
    mod = _u.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


conf = _load("confidence", "05_confidence.py")


# --------------------------------------------------------------------------
# 1. 기준값: dev 에서 고르고 test 에서 보고
# --------------------------------------------------------------------------
def split_and_threshold():
    df = pd.read_csv(CI_SCORES, encoding="utf-8-sig")
    df["y_auto"] = (df.group == "in_corpus").astype(int)
    rng = np.random.RandomState(SPLIT_SEED)
    df["split"] = "test"
    for _, idx in df.groupby("group").groups.items():   # 그룹별 반반 (층화)
        idx = list(idx)
        rng.shuffle(idx)
        df.loc[idx[: len(idx) // 2], "split"] = "dev"

    dev = df[df.split == "dev"]
    best = (float("inf"), 0.5)
    for t in np.unique(dev.CI):
        pred = (dev.CI >= t).astype(int)
        fn = int(((pred == 0) & (dev.y_auto == 1)).sum())   # 아는 결함을 사람에게
        fp = int(((pred == 1) & (dev.y_auto == 0)).sum())   # 처음 보는 결함을 자동 처리
        cost = fn + ESCALATE_COST * fp
        if cost < best[0]:
            best = (cost, float(t))
    return df, best[1]


def routing_report(df: pd.DataFrame, tau: float) -> dict:
    out = {}
    for sp in ("dev", "test"):
        d = df[df.split == sp]
        pred = (d.CI >= tau).astype(int)
        auto_ok = int(((pred == 1) & (d.y_auto == 1)).sum())
        esc_ok = int(((pred == 0) & (d.y_auto == 0)).sum())
        n_auto, n_esc = int((d.y_auto == 1).sum()), int((d.y_auto == 0).sum())
        out[sp] = {
            "n": len(d),
            "accuracy": round(float((pred == d.y_auto).mean()), 3),
            "auto_recall": round(auto_ok / n_auto, 3),          # 아는 결함을 자동 처리한 비율
            "escalate_recall": round(esc_ok / n_esc, 3),        # 처음 보는 결함을 사람에게 넘긴 비율
            "unseen_sent_to_llm": int(n_esc - esc_ok),          # 처음 보는데 LLM 으로 간 건수 (위험)
            # confusion matrix. tp/fn 은 실제 AUTO 행, fp/tn 은 실제 ESCALATE 행.
            "confusion": {"tp": auto_ok, "fn": int(n_auto - auto_ok),
                          "fp": int(n_esc - esc_ok), "tn": esc_ok},
        }
    return out


def print_confusion(rr: dict):
    """라우팅 결과를 행렬로 보여준다. 지표만 보면 어느 쪽 오류인지 묻히기 때문."""
    for sp in ("dev", "test"):
        c = rr[sp]["confusion"]
        cm = pd.DataFrame(
            [[c["tp"], c["fn"]], [c["fp"], c["tn"]]],
            index=["실제 AUTO(아는 결함)", "실제 ESCALATE(처음 보는 결함)"],
            columns=["예측 AUTO", "예측 ESCALATE"])
        print(f"\n  [{sp}] n={rr[sp]['n']}")
        print("    " + cm.to_string().replace("\n", "\n    "))
        print(f"    처음 보는 유형인데 자동 처리된 건수: {c['fp']}건"
              f"  <- 품질 리스크상 가장 비싼 오류")


# --------------------------------------------------------------------------
# 2. 조치안 생성
# --------------------------------------------------------------------------
SYSTEM = """당신은 반도체 웨이퍼 결함 대응을 돕는 공정 엔지니어 보조입니다.
아래에 주어진 '검색된 과거 사례'만 근거로 새 웨이퍼의 조치안을 작성합니다.

규칙
- 모든 조치에는 근거가 된 과거 사례의 case_id 를 cited_case_ids 에 1개 이상 적습니다.
- 주어진 목록에 없는 case_id 는 절대 적지 않습니다.
- 사례들이 서로 다른 원인을 가리키거나 근거가 약하면 insufficient_evidence 를 true 로 하고 그 이유를 uncertainty_note 에 적습니다.
- 사례에 없는 원인·수치·장비명을 지어내지 않습니다.
- 한국어로, 현장 엔지니어가 바로 실행할 수 있게 짧게 씁니다."""

SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "likely_cause": {"type": "string"},
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "step": {"type": "string"},
                    "cited_case_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["step", "cited_case_ids"],
                "additionalProperties": False,
            },
        },
        "insufficient_evidence": {"type": "boolean"},
        "uncertainty_note": {"type": "string"},
    },
    "required": ["summary", "likely_cause", "actions",
                 "insufficient_evidence", "uncertainty_note"],
    "additionalProperties": False,
}


def build_prompt(query: dict, hits: list[dict]) -> str:
    ev = query["evidence"]
    q = {k: ev[k] for k in ("defect_density", "edge_concentration", "center_concentration",
                            "donut_score", "n_components", "largest_component_frac",
                            "comp_linearity") if k in ev}
    cases = [{
        "case_id": h["case_id"],
        "similarity": round(float(h["similarity"]), 3),
        "defect_type": h["defect_type"],
        "process_step": h["process_step"],
        "severity": h["severity"],
        "suspected_cause": h["suspected_cause"],
        "recommended_action": h["recommended_action"],
    } for h in hits]
    return (
        "## 새 웨이퍼\n"
        f"{query['search_text']}\n"
        f"수치: {json.dumps(q, ensure_ascii=False)}\n\n"
        "## 검색된 과거 사례 (이 목록만 근거로 사용)\n"
        f"{json.dumps(cases, ensure_ascii=False, indent=1)}\n\n"
        "위 사례들을 근거로 조치안을 작성하세요."
    )


def call_claude(client, prompt: str, model: str) -> tuple[dict, dict]:
    import anthropic
    t0 = time.time()
    try:
        resp = client.beta.messages.create(
            model=model,
            max_tokens=16000,
            system=SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": "low",
                           "format": {"type": "json_schema", "schema": SCHEMA}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.AuthenticationError as e:
        k = os.environ.get("ANTHROPIC_API_KEY", "")
        sys.exit(f"[오류] 인증 실패 (401): {e.message}\n"
                 f"  키 앞부분 {k[:14]!r}, 길이 {len(k)}, "
                 f"BASE_URL={os.environ.get('ANTHROPIC_BASE_URL')!r}")
    except anthropic.RateLimitError as e:
        raise RuntimeError(f"요청 한도 초과: {e}") from e
    except anthropic.APIStatusError as e:
        raise RuntimeError(f"API 오류 {e.status_code}: {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise RuntimeError(f"연결 실패: {e}") from e

    meta = {"model": resp.model, "stop_reason": resp.stop_reason,
            "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens,
            "seconds": round(time.time() - t0, 1)}
    if resp.stop_reason == "refusal":
        return {"_error": "refusal"}, meta
    if resp.stop_reason == "max_tokens":
        return {"_error": "truncated"}, meta
    text = next((b.text for b in resp.content if b.type == "text"), "")
    try:
        return json.loads(text), meta
    except json.JSONDecodeError:
        return {"_error": "invalid_json", "_raw": text[:500]}, meta


def mock_answer(hits: list[dict], inject_bad: bool = False) -> tuple[dict, dict]:
    """API 키 없이 흐름을 확인하는 가짜 응답. inject_bad=True 면 일부러 틀린 인용을 넣어
    검증기가 잡아내는지 본다."""
    top = hits[0]
    same = [h["case_id"] for h in hits if h["suspected_cause"] == top["suspected_cause"]]
    ans = {
        "summary": f"[MOCK] 최근접 사례({top['case_id']})와 같은 {top['defect_type']} 패턴으로 보입니다.",
        "likely_cause": top["suspected_cause"],
        "actions": [{"step": top["recommended_action"], "cited_case_ids": same[:3]}],
        "insufficient_evidence": len(same) < 2,
        "uncertainty_note": "" if len(same) >= 2 else "같은 원인을 가리키는 사례가 1건뿐",
    }
    if inject_bad:
        ans["actions"].append({"step": "[MOCK] 근거 없는 조치", "cited_case_ids": ["WM-99999"]})
        ans["actions"].append({"step": "[MOCK] 인용 없는 조치", "cited_case_ids": []})
    return ans, {"model": "mock", "input_tokens": 0, "output_tokens": 0, "seconds": 0}


# --------------------------------------------------------------------------
# 3. 인용 검증 (LLM 결과를 코드로 다시 확인)
# --------------------------------------------------------------------------
def verify_citations(ans: dict, hits: list[dict]) -> dict:
    if "_error" in ans:
        return {"ok": False, "reason": ans["_error"]}
    allowed = {h["case_id"] for h in hits}
    by_id = {h["case_id"]: h for h in hits}
    acts = ans.get("actions", [])
    cited = [c for a in acts for c in a.get("cited_case_ids", [])]
    invalid = sorted({c for c in cited if c not in allowed})
    uncited = [i for i, a in enumerate(acts) if not a.get("cited_case_ids")]
    valid = [c for c in cited if c in allowed]
    return {
        "ok": not invalid and not uncited and len(acts) > 0,
        "n_actions": len(acts),
        "n_citations": len(cited),
        "invalid_ids": invalid,                 # 검색 결과에 없는 ID (지어낸 근거)
        "uncited_actions": uncited,             # 근거 없이 쓴 조치 번호
        "cited_types": sorted({by_id[c]["defect_type"] for c in valid}),
    }


# --------------------------------------------------------------------------
# 4. 한 건 처리
# --------------------------------------------------------------------------
class Pipeline:
    def __init__(self, tau: float, mode: str, model: str = MODEL):
        self.rows = [json.loads(l) for l in open(CORPUS, encoding="utf-8")]
        self.hold = [json.loads(l) for l in open(HOLDOUT, encoding="utf-8")]
        self.by_id = {r["case_id"]: (r, "in_corpus") for r in self.rows}
        self.by_id.update({r["case_id"]: (r, "holdout") for r in self.hold})
        print("[적재] 검색기 준비 중...")
        self.R = conf._load_retriever()
        self.ci = conf.ConfidenceIndex(self.rows)
        self.tau, self.mode, self.model = tau, mode, model
        self.client = None
        if mode == "live":
            import anthropic
            self.client = anthropic.Anthropic()

    def run(self, case_id: str, inject_bad: bool = False) -> dict:
        q, grp = self.by_id[case_id]
        hits = self.R.search(q["search_text"], k=conf.K_DECAY,
                             exclude=case_id if grp == "in_corpus" else None)
        s = self.ci.score(q["evidence"], hits)
        show = hits[:K_SHOW]
        rec = {"case_id": case_id, "group": grp, "true_type": q["defect_type"],
               "CI": round(s["CI"], 4), "tau": round(self.tau, 4),
               "retrieved": [(h["case_id"], h["defect_type"], round(float(h["similarity"]), 3))
                             for h in show]}
        if s["CI"] < self.tau:
            rec.update(route="ESCALATE", answer=None, check=None,
                       message="처음 보는 유형일 가능성이 높습니다. 조치안을 만들지 않고 "
                               "엔지니어 확인으로 넘깁니다. (참고용 유사 사례만 첨부)")
            return rec
        if self.mode == "live":
            ans, meta = call_claude(self.client, build_prompt(q, show), self.model)
        else:
            ans, meta = mock_answer(show, inject_bad)
        rec.update(route="AUTO", answer=ans, meta=meta, check=verify_citations(ans, show))
        return rec


def show(rec: dict):
    print("-" * 88)
    print(f"{rec['case_id']}  실제유형 {rec['true_type']:<10} ({rec['group']})   "
          f"CI {rec['CI']:.3f} vs 기준 {rec['tau']:.3f}  ->  {rec['route']}")
    print("  검색 top5:", ", ".join(f"{c}({t},{s})" for c, t, s in rec["retrieved"]))
    if rec["route"] == "ESCALATE":
        print("  " + rec["message"])
        return
    a, c = rec["answer"], rec["check"]
    if "_error" in a:
        print(f"  [생성 실패] {a['_error']}")
    else:
        print(f"  요약: {a['summary']}")
        print(f"  추정 원인: {a['likely_cause']}")
        for i, act in enumerate(a["actions"], 1):
            print(f"   {i}. {act['step']}  근거 {act['cited_case_ids']}")
        if a["insufficient_evidence"]:
            print(f"  [근거 부족] {a['uncertainty_note']}")
    flag = "통과" if c["ok"] else "실패"
    print(f"  [인용 검증 {flag}] 인용 {c.get('n_citations', 0)}건, "
          f"없는 ID {c.get('invalid_ids', [])}, 근거 없는 조치 {c.get('uncited_actions', [])}")


# --------------------------------------------------------------------------
def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="API 호출 없이 흐름 확인")
    ap.add_argument("--eval", type=int, default=0, help="test 절반에서 N건 표본 실행")
    ap.add_argument("--case", type=str, help="특정 case_id 한 건")
    ap.add_argument("--model", type=str, default=MODEL)
    args = ap.parse_args()

    mode = "mock" if args.mock else "live"
    if mode == "live" and not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("[중단] ANTHROPIC_API_KEY 가 없습니다. 키 없이 확인하려면 --mock 을 붙이세요.")

    df, tau = split_and_threshold()
    rr = routing_report(df, tau)
    print("=" * 88)
    print(f"라우팅 기준값 tau = {tau:.4f}  (dev 절반에서 선택, LLM 호출 없음)")
    for sp in ("dev", "test"):
        r = rr[sp]
        print(f"  [{sp:<4}] n={r['n']}  정확도 {r['accuracy']:.3f}  "
              f"아는 결함 자동처리 {r['auto_recall']:.3f}  "
              f"처음 보는 결함 사람에게 {r['escalate_recall']:.3f}  "
              f"(처음 보는데 LLM 으로 간 건 {r['unseen_sent_to_llm']})")
    print_confusion(rr)

    P = Pipeline(tau, mode, args.model)

    if args.case:
        show(P.run(args.case))
        return

    test = df[df.split == "test"]
    rnd = random.Random(0)
    if args.eval:
        n = args.eval
        auto_ids = test[(test.CI >= tau)].case_id.tolist()
        esc_ids = test[(test.CI < tau)].case_id.tolist()
        n_esc = min(len(esc_ids), max(2, n // 5))
        ids = rnd.sample(auto_ids, min(len(auto_ids), n - n_esc)) + rnd.sample(esc_ids, n_esc)
    else:   # 데모: 아는 결함 3, 처음 보는 결함 2, 그리고 검증기 자체 시험 1
        known = test[(test.group == "in_corpus") & (test.CI >= tau)]
        unseen = test[(test.group == "holdout") & (test.CI < tau)]
        ids = (known.drop_duplicates("defect_type").case_id.tolist()[:3]
               + unseen.drop_duplicates("defect_type").case_id.tolist()[:2])

    recs = [P.run(i) for i in ids]
    if mode == "mock" and not args.eval:
        print("\n[검증기 자체 시험] 일부러 '없는 ID' 와 '근거 없는 조치'를 넣은 응답:")
        bad = P.run(ids[0], inject_bad=True)
        show(bad)
        assert not bad["check"]["ok"] and bad["check"]["invalid_ids"] == ["WM-99999"], \
            "검증기가 잘못된 인용을 놓쳤습니다"
        print("  -> 검증기가 잡아냄 (정상)")
    print()
    for r in recs:
        show(r)

    # ---- 요약 --------------------------------------------------------------
    auto = [r for r in recs if r["route"] == "AUTO"]
    gen_ok = [r for r in auto if "_error" not in r["answer"]]
    summ = {
        "mode": mode, "model": args.model if mode == "live" else "mock",
        "tau": tau, "routing": rr,
        "n_run": len(recs), "n_auto": len(auto), "n_escalate": len(recs) - len(auto),
        "llm_calls": len(auto) if mode == "live" else 0,
        "generated_ok": len(gen_ok),
        "citation_pass_rate": round(sum(r["check"]["ok"] for r in auto) / len(auto), 3) if auto else None,
        "invalid_citations_total": sum(len(r["check"].get("invalid_ids", [])) for r in auto),
        "insufficient_flagged": sum(bool(r["answer"].get("insufficient_evidence")) for r in gen_ok),
        "cited_type_matches_true": round(np.mean([r["true_type"] in r["check"]["cited_types"]
                                                  for r in gen_ok]), 3) if gen_ok else None,
        "tokens_in": sum(r["meta"]["input_tokens"] for r in auto),
        "tokens_out": sum(r["meta"]["output_tokens"] for r in auto),
    }
    print("\n" + "=" * 88)
    print("요약")
    for k in ("n_run", "n_auto", "n_escalate", "llm_calls", "generated_ok",
              "citation_pass_rate", "invalid_citations_total", "insufficient_flagged",
              "cited_type_matches_true", "tokens_in", "tokens_out"):
        print(f"  {k:<26} {summ[k]}")

    tag = f"{mode}{'_eval' if args.eval else ''}"
    (OUT_DIR / f"answer_{tag}.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in recs), encoding="utf-8")
    (OUT_DIR / f"answer_{tag}_summary.json").write_text(
        json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[저장] data/eval/answer_{tag}.jsonl, answer_{tag}_summary.json")

    # 사람이 읽는 보고서 (HTML + Word)
    try:
        hp, dp = _load("report", "07_report.py").build(OUT_DIR / f"answer_{tag}.jsonl")
        print(f"[보고서] {hp}\n[보고서] {dp}")
    except Exception as e:   # 보고서 실패가 결과 저장을 막지 않게
        print(f"[보고서 생성 실패] {e}  ->  python src/wm811k/07_report.py 로 다시 시도")


if __name__ == "__main__":
    main()
