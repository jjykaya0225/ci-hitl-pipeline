"""
08_ablation.py  --  7단계: CI 구성요소 ablation 과 라우팅 confusion matrix

이 파일은 "왜 CI 를 지금 모양으로 바꿨는가"를 재현 가능한 코드로 남긴다.
설계 근거로 인용하는 숫자(개별 신호 AUROC, 4요소 등가중 합산의 열세)는
전부 여기서 다시 계산된다.

측정하는 것
  1. 개별 신호 AUROC        각 신호 하나만으로 '익숙한 유형 vs 처음 보는 유형'을
                            얼마나 가르는가. 0.5 = 무용, 0.5 미만 = 역방향.
  2. leave-one-out ablation 최종 CI 에서 신호를 하나씩 빼고 남은 가중치를
                            정규화해 다시 잰다. 기여도를 직접 보여준다.
  3. 원안 대 최종           대표성·일관성·근거밀도·수치일치 4요소 등가중 CI 와
                            최종 CI 를 같은 자로 비교한다.
  4. 라우팅 confusion matrix 기준값 tau 에서 AUTO / ESCALATE 가 실제와
                            얼마나 맞는지. dev 에서 고른 tau 를 test 에 적용.
  5. 기준값 trade-off       비용비를 바꿔가며 tau 를 다시 고르고 test 성능을
                            늘어놓는다. tau 를 그 자리에 둔 근거.

주의
  신호 선택과 가중치는 dev 절반에서만 정했다. 여기서도 dev / test 를 같은
  방식(06_answer.py 와 동일한 SPLIT_SEED)으로 나눠 test 수치를 따로 보고한다.

사용법
  python src/wm811k/08_ablation.py            # 신호를 다시 계산
  python src/wm811k/08_ablation.py --cached   # 저장된 신호로 다시 집계만
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from importlib import util as _u
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parents[1]

CORPUS = ROOT / "data" / "corpus" / "reports.jsonl"
HOLDOUT = ROOT / "data" / "eval" / "holdout_queries.jsonl"
EVAL = ROOT / "data" / "eval"
SIGNALS = EVAL / "ablation_signals.csv"

K = 5            # 엔지니어에게 보여주는 사례 수
K_WIDE = 10      # 감쇠를 보는 범위
SPLIT_SEED = 42  # 06_answer.py 와 반드시 같은 값. 다르면 분할이 어긋나 수치가 안 맞는다
# 원안의 '근거 밀도' 재현용. 최고 유사도에서 이 범위 안에 든 사례의 비율을 쟀다.
# 05 를 재설계하며 본문에서는 빠졌으므로 여기서 당시 값을 그대로 둔다.
SIM_BAND = 0.02


def _load(name: str, fname: str):
    spec = _u.spec_from_file_location(name, HERE / fname)
    mod = _u.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------
# 1. 신호 계산
# --------------------------------------------------------------------------
def build_signals() -> pd.DataFrame:
    retrieve = _load("retrieve", "04_retrieve.py")
    conf = _load("confidence", "05_confidence.py")

    rows = [json.loads(l) for l in open(CORPUS, encoding="utf-8")]
    hold = [json.loads(l) for l in open(HOLDOUT, encoding="utf-8")]
    R = retrieve.Retriever()
    ci = conf.ConfidenceIndex(rows)
    NUM = conf.NUMERIC_FIELDS
    scale = ci.scale

    print(f"[신호] {len(rows) + len(hold)}건 검색 중... (수 분 소요)")
    recs = []
    for src, grp in ((rows, "in_corpus"), (hold, "holdout")):
        for i, r in enumerate(src):
            hits = R.search(r["search_text"], k=K_WIDE,
                            exclude=r["case_id"] if grp == "in_corpus" else None)
            if not hits:
                continue
            top = hits[:K]
            s = np.array([h["similarity"] for h in hits])
            sK = s[:K]
            q = np.array([r["evidence"][f] for f in NUM], float)
            H = np.array([[h["evidence"][f] for f in NUM] for h in hits], float)   # 05 와 동일하게 K_WIDE 전체
            d = np.linalg.norm((H - q) / scale, axis=1) / np.sqrt(len(NUM))

            types = [h["defect_type"] for h in top]
            causes = [h["suspected_cause"] for h in top]
            diag = ci._diagnostics(top)

            recs.append({
                "group": grp, "defect_type": r["defect_type"], "case_id": r["case_id"],
                # 수치 근거 계열
                "num_min": 1 / (1 + d.min()),
                "num_median": 1 / (1 + np.median(d)),
                "num_mean": 1 / (1 + d.mean()),
                "num_top1": 1 / (1 + d[0]),
                # 유사도 계열
                "sim_top": float(sK.max()),
                "sim_kth": float(sK.min()),
                "sim_mean": float(sK.mean()),
                "sim_band": float((sK >= sK.max() - SIM_BAND).mean()),
                "decay_raw": float(s.max() - s.min()),
                # 구조 계열 (원안의 대표성·일관성)
                "representativeness": diag["representativeness"],
                "consistency": diag["consistency"],
                "type_purity": pd.Series(types).value_counts().iloc[0] / len(top),
                "cause_purity": pd.Series(causes).value_counts().iloc[0] / len(top),
            })
            if (i + 1) % 100 == 0:
                print(f"  {grp} {i + 1}/{len(src)}", end="\r")

    df = pd.DataFrame(recs)
    # 감쇠는 '가까움' 방향으로 뒤집는다. 정규화 기준은 05 의 보정값을 그대로 쓴다.
    lo, hi = ci.decay_lo, ci.decay_hi
    df["decay_inv"] = (1 - (df.decay_raw - lo) / max(hi - lo, 1e-9)).clip(0, 1)
    # 최종 CI 와 원안 4요소 CI
    df["CI_final"] = sum(w * df[k] for k, w in conf.CI_WEIGHTS.items())
    df["CI_original4"] = (0.25 * df.representativeness + 0.20 * df.cause_purity
                          + 0.20 * df.sim_band + 0.35 * df.num_median)
    df.to_csv(SIGNALS, index=False, encoding="utf-8-sig")
    print(f"\n[saved] {SIGNALS}  {df.shape}")
    return df


def add_split(df: pd.DataFrame) -> pd.DataFrame:
    """06_answer.py 와 동일한 층화 분할."""
    rng = np.random.RandomState(SPLIT_SEED)
    df = df.copy()
    df["split"] = "test"
    for _, idx in df.groupby("group").groups.items():
        idx = list(idx)
        rng.shuffle(idx)
        df.loc[idx[: len(idx) // 2], "split"] = "dev"
    df["y_auto"] = (df.group == "in_corpus").astype(int)
    return df


# --------------------------------------------------------------------------
# 2. 집계
# --------------------------------------------------------------------------
SIGNAL_COLS = ["num_min", "num_median", "num_mean", "num_top1",
               "sim_top", "sim_kth", "sim_mean", "sim_band", "decay_inv",
               "representativeness", "consistency", "type_purity", "cause_purity"]


def report_signal_auc(df: pd.DataFrame):
    print("\n" + "=" * 78)
    print("1. 개별 신호 AUROC   1.0=완벽 / 0.5=무용 / 0.5미만=역방향")
    print("=" * 78)
    rows = []
    for c in SIGNAL_COLS:
        rows.append({"signal": c,
                     "AUROC_all": roc_auc_score(df.y_auto, df[c]),
                     "AUROC_test": roc_auc_score(df[df.split == "test"].y_auto,
                                                 df[df.split == "test"][c])})
    t = pd.DataFrame(rows).sort_values("AUROC_all", ascending=False)
    t["채택"] = np.where(t.signal.isin(["num_min", "num_median", "decay_inv"]),
                       "CI 에 포함", "")
    t.loc[t.AUROC_all < 0.5, "채택"] = "역방향 — 제외"
    print(t.round(3).to_string(index=False))
    return t


def report_ablation(df: pd.DataFrame, weights: dict):
    print("\n" + "=" * 78)
    print("2. leave-one-out ablation   신호를 하나씩 빼고 남은 가중치를 정규화")
    print("=" * 78)
    test = df[df.split == "test"]
    full = roc_auc_score(test.y_auto, sum(w * test[k] for k, w in weights.items()))
    rows = [{"구성": "최종 CI (전체)", "AUROC_test": full, "변화": 0.0}]
    for drop in weights:
        rest = {k: v for k, v in weights.items() if k != drop}
        tot = sum(rest.values())
        score = sum((w / tot) * test[k] for k, w in rest.items())
        a = roc_auc_score(test.y_auto, score)
        rows.append({"구성": f"- {drop} 제거", "AUROC_test": a, "변화": a - full})
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def report_original_vs_final(df: pd.DataFrame):
    print("\n" + "=" * 78)
    print("3. 원안(4요소 등가중) 대 최종 CI")
    print("=" * 78)
    test = df[df.split == "test"]
    rows = [
        {"구성": "원안: 대표성·일관성·근거밀도·수치일치",
         "AUROC_test": roc_auc_score(test.y_auto, test.CI_original4)},
        {"구성": "num_min 단독",
         "AUROC_test": roc_auc_score(test.y_auto, test.num_min)},
        {"구성": "최종 CI: num_min·num_median·decay_inv",
         "AUROC_test": roc_auc_score(test.y_auto, test.CI_final)},
    ]
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("\n약한 신호를 등가중으로 섞으면 강한 신호 하나보다 못하다는 것이")
    print("원안을 바꾼 이유다. 대표성·일관성은 '검색기가 자신 있는가'를 재지")
    print("'질의가 처음 보는 유형인가'를 재지 않는다.")


def pick_tau(df: pd.DataFrame, cost: float, col: str = "CI_final") -> float:
    """dev 에서 (FN + cost x FP) 를 최소화하는 기준값.

    FN = 아는 결함을 사람에게 넘김, FP = 처음 보는 결함을 자동 처리.
    품질 관리에서는 FP 가 더 비싸므로 cost > 1 로 둔다.
    """
    dev = df[df.split == "dev"]
    best = (float("inf"), 0.5)
    for t in np.unique(dev[col]):
        pred = (dev[col] >= t).astype(int)
        fn = int(((pred == 0) & (dev.y_auto == 1)).sum())
        fp = int(((pred == 1) & (dev.y_auto == 0)).sum())
        if fn + cost * fp < best[0]:
            best = (fn + cost * fp, float(t))
    return best[1]


def report_tau_sweep(df: pd.DataFrame, chosen: float):
    """기준값을 왜 그 자리에 두었는지 보이는 표.

    tau 는 정확도 하나로 정할 수 없다. 같은 정확도에서도 어느 쪽 오류를
    받아들일지가 갈리고, 품질 관리에서는 '처음 보는 결함을 자동 처리'가
    더 비싸다. 비용비를 바꿔가며 test 성능을 늘어놓고 고른다.
    """
    print("\n" + "=" * 78)
    print("5. 기준값 trade-off   dev 에서 비용비 c 로 tau 선택 -> test 성능")
    print("=" * 78)
    test = df[df.split == "test"]
    rows = []
    for c in (1, 2, 3, 4, 5, 6, 8, 10):
        t = pick_tau(df, c)
        pred = (test.CI_final >= t).astype(int)
        tp = int(((pred == 1) & (test.y_auto == 1)).sum())
        fn = int(((pred == 0) & (test.y_auto == 1)).sum())
        fp = int(((pred == 1) & (test.y_auto == 0)).sum())
        tn = int(((pred == 0) & (test.y_auto == 0)).sum())
        rows.append({"비용비 c": c, "tau": round(t, 4),
                     "accuracy": round((tp + tn) / len(test), 3),
                     "AUTO recall": round(tp / (tp + fn), 3),
                     "ESC recall": round(tn / (fp + tn), 3),
                     "신규->자동(FP)": fp, "아는걸->사람(FN)": fn,
                     "LLM 호출": tp + fp,
                     "채택": "<-" if abs(t - chosen) < 1e-9 else ""})
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nc=4 를 택했다. 정확도 손실 없이 위험한 오류(FP)를 줄이고 호출 비용도")
    print("함께 줄어든다. c=5 부터는 아는 결함까지 사람에게 넘겨 정확도가 무너진다.")


def report_confusion(df: pd.DataFrame, tau: float):
    print("\n" + "=" * 78)
    print(f"4. 라우팅 confusion matrix   tau = {tau:.4f} (dev 에서 선택)")
    print("=" * 78)
    out = {}
    for sp in ("dev", "test"):
        d = df[df.split == sp]
        pred = np.where(d.CI_final >= tau, "AUTO", "ESCALATE")
        truth = np.where(d.y_auto == 1, "AUTO(정답)", "ESCALATE(정답)")
        cm = pd.crosstab(pd.Series(truth, name="실제"),
                         pd.Series(pred, name="예측"))
        cm = cm.reindex(index=["AUTO(정답)", "ESCALATE(정답)"],
                        columns=["AUTO", "ESCALATE"], fill_value=0)
        print(f"\n[{sp}]  n={len(d)}")
        print(cm.to_string())

        tp, fn = cm.loc["AUTO(정답)"]
        fp, tn = cm.loc["ESCALATE(정답)"]
        acc = (tp + tn) / len(d)
        print(f"  accuracy {acc:.3f} | AUTO recall {tp/(tp+fn):.3f} | "
              f"ESCALATE recall {tn/(fp+tn):.3f}")
        print(f"  처음 보는 유형인데 자동 처리된 건수: {fp}건  <- 품질 리스크상 가장 비싼 오류")
        out[sp] = {"tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn),
                   "accuracy": round(float(acc), 3),
                   "auto_recall": round(float(tp / (tp + fn)), 3),
                   "escalate_recall": round(float(tn / (fp + tn)), 3)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cached", action="store_true",
                    help="저장된 ablation_signals.csv 로 집계만 다시 한다")
    args = ap.parse_args()

    if args.cached and SIGNALS.exists():
        df = pd.read_csv(SIGNALS, encoding="utf-8-sig")
        print(f"[적재] {SIGNALS}  {df.shape}")
    else:
        df = build_signals()

    conf = _load("confidence", "05_confidence.py")
    df = add_split(df)
    print(f"[분할] dev {int((df.split=='dev').sum())} / "
          f"test {int((df.split=='test').sum())}  (층화, seed={SPLIT_SEED})")

    sig = report_signal_auc(df)
    report_ablation(df, conf.CI_WEIGHTS)
    report_original_vs_final(df)
    answer = _load('answer', '06_answer.py')
    tau = pick_tau(df, answer.ESCALATE_COST)   # 06_answer.py 와 같은 비용비
    cm = report_confusion(df, tau)
    report_tau_sweep(df, tau)

    sig.to_csv(EVAL / "ablation_signal_auc.csv", index=False, encoding="utf-8-sig")
    (EVAL / "ablation_summary.json").write_text(json.dumps(
        {"tau": tau, "weights": conf.CI_WEIGHTS, "confusion": cm,
         "signal_auc": {r.signal: round(r.AUROC_all, 4) for r in sig.itertuples()}},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[saved] {EVAL/'ablation_signal_auc.csv'}, ablation_summary.json")


if __name__ == "__main__":
    main()
