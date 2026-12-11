"""
05_confidence.py  --  4단계: 검색 결과를 얼마나 믿을 수 있는지 점수로 만든다

검색기는 답이 있든 없든 언제나 k 건을 내놓는다. '찾아왔다'와 '믿을 만하다'는
별개다. 이 파일이 그 둘을 분리한다.

--------------------------------------------------------------------------
설계 근거 (실측으로 정한 것이지 감으로 정한 게 아니다)
--------------------------------------------------------------------------
680건(사례집 520 + 홀드아웃 160)에 대해 후보 신호들의 판별력(AUC)을 쟀다.
AUC 1.0 = 익숙한 이슈와 처음 보는 이슈를 완벽히 구분, 0.5 = 무용.

    num_min       0.837   찾아온 것 중 수치가 가장 가까운 사례와의 거리
    num_mean      0.781
    sim_kth       0.698   k 등의 유사도
    sim_top       0.682   최고 유사도
    sim_band      0.569
    type_purity   0.475   <- 거꾸로
    cause_purity  0.365   <- 거꾸로

처음 설계했던 대표성(R)·일관성(C)은 **판별에 쓰지 않는다**. 둘은
'검색이 자신 있는가'를 재는 지표지 '질의가 처음 보는 것인가'를 재지 않는다.
실제로 Near-full(사례집에 없음)은 Random 5건을 깔끔하게 끌어와 R=1.00,
C=1.00 이 나왔다. 약한 신호를 섞으면 좋은 신호를 망친다는 것도 확인했다
(N 단독 0.779 vs 넷을 섞은 CI 0.545).

그래서 CI 는 '수치 근거가 실제로 맞는가' 중심으로 만든다. 임베딩에서 일부러
뺐던 숫자가 여기서 제 역할을 한다. R·C 는 엔지니어가 판단할 때 보라고
진단 정보로는 계속 제공한다.

가중치는 dev 절반에서 고르고 test 절반으로만 검증했다 (test AUC 0.864).

--------------------------------------------------------------------------
사용법
  python src/wm811k/05_confidence.py --calibrate   # 최초 1회 (보정값 생성)
  python src/wm811k/05_confidence.py               # 채점
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data" / "corpus" / "reports.jsonl"
HOLDOUT = ROOT / "data" / "eval" / "holdout_queries.jsonl"
CALIB = ROOT / "data" / "index" / "ci_calibration.json"

# --- 설정 (dev 절반에서 선택) ---------------------------------------------
CI_WEIGHTS = {"num_min": 0.7, "num_median": 0.1, "decay_inv": 0.2}
K_REPORT = 5       # 엔지니어에게 보여줄 사례 수
K_DECAY = 10       # 유사도 감쇠를 볼 범위
NUMERIC_FIELDS = ["defect_density", "edge_concentration", "center_concentration",
                  "donut_score", "largest_component_frac", "comp_fill",
                  "comp_linearity"]
N_SIM = 2000
RNG = np.random.default_rng(0)


class ConfidenceIndex:
    def __init__(self, corpus_rows: list[dict]):
        types = [r["defect_type"] for r in corpus_rows]
        self.type_names = sorted(set(types))
        cnt = pd.Series(types).value_counts().reindex(self.type_names).fillna(0)
        self.prior = (cnt / cnt.sum()).to_numpy()

        ev = pd.DataFrame([r["evidence"] for r in corpus_rows])[NUMERIC_FIELDS]
        self.scale = ev.std(ddof=0).replace(0, 1.0).to_numpy()
        self._null: dict[int, np.ndarray] = {}
        # 감쇠 정규화 기준. 사례집 질의에서만 뽑는다(홀드아웃을 보면 누출).
        self.decay_lo, self.decay_hi = 0.0, 0.1
        if CALIB.exists():
            c = json.loads(CALIB.read_text(encoding="utf-8"))
            self.decay_lo, self.decay_hi = c["decay_lo"], c["decay_hi"]

    # ---------------- 판별에 쓰는 신호 ----------------
    def _numeric(self, query_ev: dict, hits: list[dict]) -> dict:
        q = np.array([query_ev[f] for f in NUMERIC_FIELDS], float)
        H = np.array([[h["evidence"][f] for f in NUMERIC_FIELDS] for h in hits], float)
        d = np.linalg.norm((H - q) / self.scale, axis=1) / np.sqrt(len(NUMERIC_FIELDS))
        return {"num_min": 1 / (1 + d.min()), "num_median": 1 / (1 + np.median(d)),
                "_d_min": float(d.min()), "_d_med": float(np.median(d))}

    def _decay(self, hits: list[dict]) -> dict:
        s = np.array([h["similarity"] for h in hits])
        raw = float(s.max() - s.min())
        inv = 1 - (raw - self.decay_lo) / max(self.decay_hi - self.decay_lo, 1e-9)
        return {"decay_inv": float(np.clip(inv, 0, 1)), "_decay_raw": raw}

    # ---------------- 진단용 (판별에는 쓰지 않음) ----------------
    def _null_dist(self, k: int) -> np.ndarray:
        if k not in self._null:
            draws = RNG.choice(len(self.prior), size=(N_SIM, k), p=self.prior)
            exp = self.prior * k
            self._null[k] = np.sort(np.array([
                (((np.bincount(d, minlength=len(self.prior)) - exp) ** 2)
                 / np.maximum(exp, 1e-9)).sum() for d in draws]))
        return self._null[k]

    def _diagnostics(self, hits: list[dict]) -> dict:
        t = [h["defect_type"] for h in hits]
        idx = {x: i for i, x in enumerate(self.type_names)}
        obs = np.bincount([idx[x] for x in t], minlength=len(self.type_names))
        exp = self.prior * len(hits)
        stat = float((((obs - exp) ** 2) / np.maximum(exp, 1e-9)).sum())
        p = float((self._null_dist(len(hits)) >= stat).mean())
        causes = [h["suspected_cause"] for h in hits]
        return {
            "representativeness": round(1 - p, 3),      # 진단용
            "consistency": round(pd.Series(causes).value_counts().iloc[0] / len(hits), 3),
            "chi2": round(stat, 2), "chi2_p": round(p, 4),
            "n_types": int((obs > 0).sum()), "n_causes": len(set(causes)),
            "top_type": pd.Series(t).value_counts().index[0],
        }

    # ---------------- 종합 ----------------
    def score(self, query_ev: dict, hits: list[dict]) -> dict:
        if not hits:
            return {"CI": 0.0, "detail": {"note": "검색 결과 없음"}}
        sig = {**self._numeric(query_ev, hits), **self._decay(hits)}
        ci = sum(w * sig[k] for k, w in CI_WEIGHTS.items())
        return {"CI": float(ci),
                **{k: round(float(sig[k]), 4) for k in CI_WEIGHTS},
                "diagnostics": self._diagnostics(hits[:K_REPORT]),
                "detail": {k: round(v, 4) for k, v in sig.items() if k.startswith("_")}}


# --------------------------------------------------------------------------
def _load_retriever():
    from importlib import util as _u
    spec = _u.spec_from_file_location("retrieve", Path(__file__).parent / "04_retrieve.py")
    mod = _u.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Retriever()


def run_all(R, ci, rows, hold):
    recs = []
    for src, grp in ((rows, "in_corpus"), (hold, "holdout")):
        for r in src:
            hits = R.search(r["search_text"], k=K_DECAY,
                            exclude=r["case_id"] if grp == "in_corpus" else None)
            s = ci.score(r["evidence"], hits)
            recs.append({"group": grp, "defect_type": r["defect_type"],
                         "case_id": r["case_id"], "CI": s["CI"],
                         **{k: s[k] for k in CI_WEIGHTS},
                         "representativeness": s["diagnostics"]["representativeness"],
                         "consistency": s["diagnostics"]["consistency"],
                         "retrieved_top_type": s["diagnostics"]["top_type"]})
    return pd.DataFrame(recs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true",
                    help="사례집 질의로 감쇠 정규화 기준을 다시 만든다")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(CORPUS, encoding="utf-8")]
    hold = [json.loads(l) for l in open(HOLDOUT, encoding="utf-8")]
    print("[적재] 검색기 준비 중...")
    R = _load_retriever()
    ci = ConfidenceIndex(rows)

    if args.calibrate or not CALIB.exists():
        print("[보정] 사례집 질의의 유사도 감쇠 분포를 측정 중...")
        raws = []
        for r in rows:
            hits = R.search(r["search_text"], k=K_DECAY, exclude=r["case_id"])
            s = np.array([h["similarity"] for h in hits])
            raws.append(float(s.max() - s.min()))
        lo, hi = float(np.percentile(raws, 5)), float(np.percentile(raws, 95))
        CALIB.write_text(json.dumps({"decay_lo": lo, "decay_hi": hi}, indent=2),
                         encoding="utf-8")
        ci.decay_lo, ci.decay_hi = lo, hi
        print(f"[보정] 감쇠 5%~95% = {lo:.4f} ~ {hi:.4f}  -> {CALIB}")

    print(f"[적재] 사례집 {len(rows)}건, 홀드아웃 {len(hold)}건\n")

    # --- 개별 사례 ---------------------------------------------------------
    print("=" * 92)
    print("사례별 CI")
    print("=" * 92)
    for label, src, types in (("사례집에 있는 결함 (CI 높아야 정상)", rows,
                               ["Edge-Ring", "Center", "Scratch", "Loc"]),
                              ("처음 보는 결함 (CI 낮아야 정상)", hold,
                               ["Donut", "Near-full"])):
        print(f"\n[{label}]")
        for t in types:
            q = next(r for r in src if r["defect_type"] == t)
            hits = R.search(q["search_text"], k=K_DECAY,
                            exclude=q["case_id"] if src is rows else None)
            s = ci.score(q["evidence"], hits)
            d = s["diagnostics"]
            print(f"  {t:<12} CI {s['CI']:.3f}   "
                  f"수치근접 {s['num_min']:.2f}  감쇠 {s['decay_inv']:.2f}   "
                  f"[진단] 검색된 유형 {d['n_types']}종(최다 {d['top_type']}), "
                  f"원인 {d['n_causes']}종")

    # --- 전수 평가 ---------------------------------------------------------
    print("\n" + "=" * 92)
    print("전수 평가")
    print("=" * 92)
    df = run_all(R, ci, rows, hold)
    print("\n[그룹별 평균]")
    cols = ["CI"] + list(CI_WEIGHTS) + ["representativeness", "consistency"]
    print(df.groupby("group")[cols].mean().round(3).to_string())

    from sklearn.metrics import roc_auc_score
    y = (df.group == "in_corpus").astype(int)
    print("\n[판별력 AUC]  1.0=완벽, 0.5=무용, 0.5미만=거꾸로")
    for c in cols:
        a = roc_auc_score(y, df[c])
        tag = "  <- 진단용. 판별에 쓰지 않음" if c in ("representativeness", "consistency") else ""
        print(f"  {c:<18} {a:.3f}{tag}")

    print("\n[결함 유형별 평균 CI]")
    print(df.groupby(["group", "defect_type"])["CI"].agg(["mean", "count"])
          .round(3).to_string())

    out = ROOT / "data" / "eval" / "ci_scores.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
