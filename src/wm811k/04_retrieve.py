"""
04_retrieve.py  --  3단계: 신규 이슈가 들어오면 과거 유사 사례를 찾아온다

검색기(Retriever)를 만든다. 4단계 CI 는 이 결과를 받아 신뢰도를 매긴다.

  질의를 만드는 두 가지 경로
    1) 웨이퍼 측정값으로 질의    : 실제 운영 모습. 새 웨이퍼의 수치를
                                   describe_pattern() 으로 문장화해 검색한다.
    2) 사람이 쓴 문장으로 질의    : "엣지 쪽에 링 모양 불량이 많다" 같은 입력.

    두 경로 모두 사례집과 **같은 규칙**(describe.py)을 쓰거나 같은 모델로
    임베딩된다. 색인과 질의가 다른 방식으로 만들어지면 검색이 망가진다.

  반환값에 similarity 를 그대로 담는 이유
    4단계에서 근거 밀도(1등과 k등의 격차, 유사 사례 수)를 계산해야 한다.
    유사도 절대값은 판단 기준이 못 된다 — 사례집 내부 질의 0.980 vs
    홀드아웃 질의 0.967 로 차이가 거의 없다는 것을 03 단계에서 확인했다.

사용법
  python src/wm811k/04_retrieve.py          # 데모 실행
  from importlib import import_module       # 다른 파일에서 쓸 때는 아래 참고
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from describe import describe_pattern   # noqa: E402  사례집과 같은 문장 규칙

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data" / "corpus" / "reports.jsonl"
HOLDOUT = ROOT / "data" / "eval" / "holdout_queries.jsonl"
INDEX_DIR = ROOT / "data" / "index"
FEATURES = ROOT / "data" / "interim" / "wm811k_features.parquet"

DEFAULT_K = 5


class Retriever:
    """저장된 FAISS 색인에서 유사 사례를 찾아온다."""

    def __init__(self):
        import faiss
        from sentence_transformers import SentenceTransformer

        self.manifest = json.loads(
            (INDEX_DIR / "manifest.json").read_text(encoding="utf-8"))
        # faiss.read_index 는 한글 경로를 못 연다. 바이트로 읽어 역직렬화한다.
        blob = np.frombuffer((INDEX_DIR / "faiss.index").read_bytes(), dtype="uint8")
        self.index = faiss.deserialize_index(blob)
        self.rows = [json.loads(l) for l in open(CORPUS, encoding="utf-8")]
        self.model = SentenceTransformer(self.manifest["model"])
        self.field = self.manifest["embedded_field"]

        assert self.index.ntotal == len(self.rows), "색인과 사례집 건수 불일치"
        assert [r["case_id"] for r in self.rows] == self.manifest["case_ids"], \
            "색인 순서와 사례집 순서가 어긋남 — 03_embed.py 를 다시 실행할 것"

    # --- 질의 만들기 -------------------------------------------------------
    def query_from_features(self, feature_row: pd.Series) -> str:
        """새 웨이퍼의 측정값 -> 질의 문장. 사례집과 동일한 규칙을 쓴다."""
        return " ".join(describe_pattern(feature_row))

    # --- 검색 --------------------------------------------------------------
    def search(self, query: str, k: int = DEFAULT_K,
               exclude: str | None = None) -> list[dict]:
        """질의 문장으로 유사 사례 k 건을 찾는다.

        exclude: 제외할 case_id. 사례집 자기 자신을 질의로 쓸 때 쓴다.
        """
        if not query.strip():
            return []
        qv = self.model.encode([query], normalize_embeddings=True).astype("float32")
        n = k + (1 if exclude else 0)
        sims, idxs = self.index.search(qv, min(n, self.index.ntotal))

        out = []
        for sim, i in zip(sims[0], idxs[0]):
            r = self.rows[i]
            if exclude and r["case_id"] == exclude:
                continue
            out.append({
                "case_id": r["case_id"],
                "defect_type": r["defect_type"],
                "process_step": r["process_step"],
                "severity": r["severity"],
                "similarity": float(sim),
                "suspected_cause": r["suspected_cause"],
                "recommended_action": r["recommended_action"],
                "hypothesis": r.get("hypothesis", "primary"),
                "evidence": r["evidence"],
                "search_text": r[self.field],
            })
            if len(out) == k:
                break
        return out


# --------------------------------------------------------------------------
def _show(title: str, query: str, hits: list[dict], truth: str | None = None):
    print(f"\n{'=' * 74}\n{title}")
    if truth:
        print(f"실제 결함 유형: {truth}")
    print(f"질의: \"{query}\"")
    print(f"{'-' * 74}")
    if not hits:
        print("  (검색 결과 없음)")
        return
    for rank, h in enumerate(hits, 1):
        mark = "O" if truth and h["defect_type"] == truth else " "
        print(f"  {rank}위 {mark} 유사도 {h['similarity']:.3f}  "
              f"{h['case_id']}  {h['defect_type']:<10} {h['severity']}")
    types = pd.Series([h["defect_type"] for h in hits]).value_counts()
    causes = len({h["suspected_cause"] for h in hits})
    print(f"  -> 유형 분포 {types.to_dict()} | 서로 다른 원인 {causes}종 | "
          f"유사도 {hits[0]['similarity']:.3f}~{hits[-1]['similarity']:.3f}")


def main():
    print("[적재] 색인과 모델을 읽는 중...")
    R = Retriever()
    print(f"[적재] 사례 {R.index.ntotal}건, 모델 {R.manifest['model']}")
    print(f"       임베딩 필드: {R.field}")

    # 1) 사례집에 있는 유형으로 질의 — 잘 찾아와야 정상
    known = R.rows[2]
    _show("[사례 1] 사례집에 있는 유형으로 검색",
          known[R.field], R.search(known[R.field], exclude=known["case_id"]),
          truth=known["defect_type"])

    # 2) 홀드아웃(처음 보는 결함)으로 질의 — 여기서 CI 가 낮아야 한다
    hold = [json.loads(l) for l in open(HOLDOUT, encoding="utf-8")]
    for t in ("Donut", "Near-full"):
        h = next(x for x in hold if x["defect_type"] == t)
        _show(f"[사례 2] 처음 보는 결함으로 검색 — {t} (사례집에 없음)",
              h[R.field], R.search(h[R.field]), truth=t)

    # 3) 웨이퍼 측정값에서 질의를 만들어 검색 — 실제 운영 경로
    feats = pd.read_parquet(FEATURES)
    row = feats[feats.label == "Edge-Ring"].iloc[0]
    q = R.query_from_features(row)
    _show("[사례 3] 새 웨이퍼의 측정값으로 질의를 만들어 검색 (실제 운영 경로)",
          q, R.search(q), truth=row["label"])

    # 4) 사람이 직접 쓴 문장으로 검색
    free = "웨이퍼 가장자리를 따라 링 모양으로 불량이 몰려 있고 가운데는 깨끗하다."
    _show("[사례 4] 엔지니어가 직접 쓴 문장으로 검색", free, R.search(free))

    print(f"\n{'=' * 74}")
    print("관찰: [사례 2] 의 유사도는 [사례 1] 과 별로 다르지 않다.")
    print("      처음 보는 결함인데도 검색기는 자신 있게 5건을 내놓는다.")
    print("      대신 '유형 분포가 흩어지는가', '원인이 몇 종으로 갈리는가' 가")
    print("      다르게 나타난다. 4단계 CI 는 바로 이것을 점수로 만든다.")


if __name__ == "__main__":
    main()
