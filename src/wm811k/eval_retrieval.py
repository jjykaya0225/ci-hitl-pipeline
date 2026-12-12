"""
eval_retrieval.py  --  사례집이 '검색 가능한' 상태인지 채점한다

02_build_corpus.py 의 문장을 고칠 때마다 이걸 돌려 개선 여부를 확인한다.

두 가지를 나눠서 측정한다.
  누출 포함 : 질의로 리포트 전체(text)를 넣는다. 본문 첫 줄에 결함 유형이
              적혀 있으므로 정답이 노출된 상태다. 높게 나오는 게 당연하며
              이 숫자는 성능 근거로 쓰면 안 된다.
  공정      : 질의로 관측 문장(narrative)만 넣는다. 결함 유형/원인/조치를
              가린 상태이므로 실제 신규 이슈가 들어오는 모습에 가깝다.
              ** 이 숫자가 올라가야 진짜 개선이다. **

사용법
  python src/wm811k/eval_retrieval.py
"""
from __future__ import annotations
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data" / "corpus" / "reports.jsonl"
MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
K = 5


def precision_at_k(Q, V, labels, k=K, exclude_self=True):
    S = Q @ V.T
    if exclude_self:
        np.fill_diagonal(S, -1.0)
    top = np.argsort(-S, axis=1)[:, :k]
    return (labels[top] == labels[:, None])


def main():
    from sentence_transformers import SentenceTransformer

    rows = [json.loads(l) for l in open(CORPUS, encoding="utf-8")]
    labels = np.array([r["defect_type"] for r in rows])
    print(f"사례집 {len(rows)}건, 결함 유형 {len(set(labels))}종")

    model = SentenceTransformer(MODEL)

    # search_text(말 문장만)가 있으면 그걸 쓴다. 숫자 문장은 520건이 모두
    # 같은 문형이라 평균 풀링에서 공통 성분이 벡터를 지배해 버리고, 정작
    # 유형을 가르는 서술이 묻힌다. 숫자는 리포트와 CI 근거로만 남긴다.
    if "search_text" in rows[0]:
        field = "search_text"
        print("검색 필드: search_text (말 문장만)")
    else:
        field = "narrative"
        print("검색 필드: narrative  <- search_text 가 없다. 02_build_corpus.py 확인")

    V = model.encode([r[field] for r in rows],
                     normalize_embeddings=True, batch_size=32)
    Q = V if field == "search_text" else model.encode(
        [r["narrative"] for r in rows], normalize_embeddings=True, batch_size=32)

    # 무작위 기준은 측정과 같은 조건이어야 한다. precision@k 는 질의 자신을
    # 후보에서 빼므로(fill_diagonal/exclude), 기준값도 자기 자신을 뺀
    # (같은 유형 수 - 1) / (전체 - 1) 로 계산한다. 포함해서 재면 0.148,
    # 제외하면 0.146 이고, 무작위 검색 몬테카를로 2000회가 후자와 일치한다.
    n = len(labels)
    chance = float(np.mean([((labels == l).sum() - 1) / (n - 1) for l in labels]))
    fair = precision_at_k(Q, V, labels).mean()

    # 참고용 누출 기준선: 리포트 전체(text)를 색인·질의하면 본문 첫 줄의
    # 결함 유형 글자를 보고 맞히므로 높게 나온다. 성능 근거로 쓰면 안 된다.
    T = model.encode([r["text"] for r in rows],
                     normalize_embeddings=True, batch_size=32)
    leaked = precision_at_k(T, T, labels).mean()

    print()
    print(f"  공정      precision@{K} : {fair:.3f}   <- 이 값을 올려야 한다")
    print(f"  무작위 기준             : {chance:.3f}")
    print(f"  (누출 기준선            : {leaked:.3f}  — 정답이 본문에 적힌 상태. 참고용)")
    print()

    hit = precision_at_k(Q, V, labels).mean(1)
    per = (pd.DataFrame({"label": labels, f"p@{K}": hit})
           .groupby("label")[f"p@{K}"].agg(["mean", "count"]).round(3))
    print("[결함 유형별 — 공정 기준]")
    print(per.to_string())

    print()
    if fair < chance * 1.5:
        print("판정: 검색이 사실상 작동하지 않는다. 관측 문장에 판별 가능한 서술이 없다.")
    elif fair < 0.5:
        print("판정: 개선됐으나 아직 약하다. 유형을 가르는 서술을 더 넣을 것.")
    else:
        print("판정: 검색이 의미 있게 작동한다.")


if __name__ == "__main__":
    main()
