"""
03_embed.py  --  2단계: 사례집을 검색 가능한 벡터로 만들어 저장

문장 -> 숫자 목록(임베딩) -> FAISS 보관함.

  무엇을 임베딩하는가:
    search_text (말 문장만) 를 쓴다. narrative/text 에는 520건이 모두 같은
    문형인 숫자 문장이 들어 있어, 평균 풀링에서 그 공통 성분이 벡터를 장악하고
    정작 유형을 가르는 서술이 묻힌다. 실측으로 precision@5 가 0.151 대 0.583
    으로 갈렸다. 숫자는 리포트 본문과 4단계 CI 근거로만 남긴다.

  홀드아웃은 절대 색인하지 않는다:
    Donut, Near-full 은 '과거에 없던 신종 리스크' 역할이다. 색인에 들어가면
    5단계 에스컬레이션 실험이 통째로 무의미해진다.

출력
  data/index/faiss.index    FAISS 색인 (520건)
  data/index/vectors.npy    임베딩 원본 (재계산 없이 재사용)
  data/index/manifest.json  색인 순서 -> case_id 매핑 + 설정
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data" / "corpus" / "reports.jsonl"
HOLDOUT = ROOT / "data" / "eval" / "holdout_queries.jsonl"
INDEX_DIR = ROOT / "data" / "index"
INDEX_DIR.mkdir(parents=True, exist_ok=True)

MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
FIELD = "search_text"
K = 5


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def load_index():
    """저장해 둔 색인과 매니페스트를 되읽는다. 4단계 이후에서 이 함수를 쓴다.

    faiss.read_index 는 한글 경로를 열지 못하므로 바이트로 읽어 역직렬화한다.
    """
    import faiss
    blob = np.frombuffer((INDEX_DIR / "faiss.index").read_bytes(), dtype="uint8")
    index = faiss.deserialize_index(blob)
    manifest = json.loads((INDEX_DIR / "manifest.json").read_text(encoding="utf-8"))
    return index, manifest


def main():
    import faiss
    from sentence_transformers import SentenceTransformer

    rows = load(CORPUS)
    labels = np.array([r["defect_type"] for r in rows])
    print(f"[적재] 사례집 {len(rows)}건, 결함 유형 {len(set(labels))}종")
    missing = [r["case_id"] for r in rows if not r.get(FIELD)]
    if missing:
        raise SystemExit(f"[error] {FIELD} 가 비어 있는 사례 {len(missing)}건. "
                         f"02_build_corpus.py 를 먼저 실행하세요. 예: {missing[:3]}")

    print(f"[모델] {MODEL}")
    model = SentenceTransformer(MODEL)

    print(f"[임베딩] {FIELD} 필드를 벡터로 변환 중...")
    V = model.encode([r[FIELD] for r in rows],
                     normalize_embeddings=True,   # 내적 = 코사인 유사도가 되도록
                     batch_size=32, show_progress_bar=False).astype("float32")
    print(f"[임베딩] 완료: {V.shape}  (문서 {V.shape[0]}건 x 차원 {V.shape[1]})")

    index = faiss.IndexFlatIP(V.shape[1])        # IP = 내적
    index.add(V)
    print(f"[색인] FAISS 에 {index.ntotal}건 적재")

    # --- 검증 1: 자기 자신(또는 글자가 똑같은 사례)을 1등으로 찾는가 ------
    # search_text 는 정해진 문장들의 조합이라 글자가 완전히 같은 사례가 여럿
    # 나온다(520건 -> 308종). 그 경우 유사도가 모두 1.0 이라 FAISS 가 동점 중
    # 아무거나 1등으로 내놓는다. 정상이므로 '글자가 같은가'로 판정한다.
    texts = [r[FIELD] for r in rows]
    D, I = index.search(V, 1)
    same_text = np.array([texts[i] == t for i, t in zip(I[:, 0], texts)])
    print(f"\n[검증1] 1등이 자기 자신과 동일한 내용인 비율: {same_text.mean():.3f}  "
          f"(평균 유사도 {D[:, 0].mean():.4f})")
    print(f"        서로 다른 {FIELD}: {len(set(texts))}종 / {len(texts)}건")
    if same_text.mean() < 0.99:
        print("        -> 1.0 이 아니면 순서가 어긋났거나 정규화를 빠뜨린 것")

    # --- 검증 2: 같은 결함 유형을 찾아오는가 ------------------------------
    D, I = index.search(V, K + 1)
    I = I[:, 1:]                                  # 자기 자신 제외
    hit = (labels[I] == labels[:, None])
    # 무작위 기준은 측정과 같은 조건이어야 한다. precision@k 는 질의 자신을
    # 후보에서 빼므로(fill_diagonal/exclude), 기준값도 자기 자신을 뺀
    # (같은 유형 수 - 1) / (전체 - 1) 로 계산한다. 포함해서 재면 0.148,
    # 제외하면 0.146 이고, 무작위 검색 몬테카를로 2000회가 후자와 일치한다.
    n = len(labels)
    chance = float(np.mean([((labels == l).sum() - 1) / (n - 1) for l in labels]))
    print(f"[검증2] precision@{K}: {hit.mean():.3f}   (무작위 {chance:.3f})")

    # --- 검증 3: 홀드아웃은 색인에 없는가 ---------------------------------
    hrows = load(HOLDOUT)
    hlab = {r["defect_type"] for r in hrows}
    leaked = hlab & set(labels)
    print(f"[검증3] 홀드아웃 {len(hrows)}건 {sorted(hlab)} 가 색인에 섞였는가: "
          f"{'섞임! ' + str(leaked) if leaked else '없음 (정상)'}")

    # 홀드아웃이 실제로 '낯설게' 보이는지 미리 확인 — 4단계 CI 의 예고편
    HQ = model.encode([r[FIELD] for r in hrows],
                      normalize_embeddings=True, batch_size=32).astype("float32")
    hD, _ = index.search(HQ, K)
    DK, _ = index.search(V, K + 1)
    in_top = DK[:, 1:].max(1).mean()
    out_top = hD.max(1).mean()
    htexts = [r[FIELD] for r in hrows]
    exact = sum(t in set(texts) for t in htexts)
    print(f"        사례집 내부 질의의 최고 유사도 평균 : {in_top:.3f}")
    print(f"        홀드아웃 질의의 최고 유사도 평균   : {out_top:.3f}")
    print(f"        홀드아웃 중 사례집과 글자가 완전히 같은 건: {exact}/{len(hrows)}"
          f" ({100*exact/len(hrows):.0f}%)")
    print(f"\n        [4단계 설계에 반영할 것] 두 값의 차이가 {in_top-out_top:.3f} 로 매우 작다.")
    print("        유사도 절대값만으로는 '처음 보는 결함'을 가려낼 수 없다는 뜻이다.")
    print("        CI 는 대표성(검색된 유형 분포)·일관성·근거 밀도를 함께 봐야 한다.")

    # --- 저장 -------------------------------------------------------------
    # faiss.write_index 는 C++ 파일 입출력이라 한글이 든 경로에 쓰지 못한다
    # (Illegal byte sequence). 바이트로 직렬화해 파이썬으로 저장하면 된다.
    blob = faiss.serialize_index(index)
    (INDEX_DIR / "faiss.index").write_bytes(blob.tobytes())
    np.save(INDEX_DIR / "vectors.npy", V)
    manifest = {
        "model": MODEL,
        "embedded_field": FIELD,
        "dim": int(V.shape[1]),
        "n_docs": int(index.ntotal),
        "holdout_types": sorted(hlab),
        # FAISS 는 '3번째 문서'라고만 답한다. 3번이 누구인지는 여기서 찾는다.
        "case_ids": [r["case_id"] for r in rows],
        "defect_types": [r["defect_type"] for r in rows],
    }
    (INDEX_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # 저장한 것이 실제로 되읽히는지 확인 (한글 경로 우회가 제대로 됐는지)
    rt_index, rt_manifest = load_index()
    probe = V[:20]
    orig_D, orig_I = index.search(probe, K)       # 원본 색인과
    rt_D, rt_I = rt_index.search(probe, K)        # 되읽은 색인을 같은 조건으로 비교
    ok = (rt_index.ntotal == index.ntotal
          and (rt_I == orig_I).all()
          and np.allclose(rt_D, orig_D))
    print(f"\n[검증4] 저장 -> 재적재 왕복: {'정상' if ok else '불일치!'}  "
          f"({rt_index.ntotal}건, case_id {len(rt_manifest['case_ids'])}개)")

    print(f"\n[saved] {INDEX_DIR / 'faiss.index'}")
    print(f"[saved] {INDEX_DIR / 'vectors.npy'}  {V.shape}")
    print(f"[saved] {INDEX_DIR / 'manifest.json'}  (색인 순서 -> case_id 매핑)")

    # --- 검색 예시 --------------------------------------------------------
    q = rows[0]
    D, I = index.search(V[:1], 4)
    print(f"\n[예시] 질의: {q['case_id']} ({q['defect_type']})")
    print(f"       \"{q[FIELD]}\"")
    for rank, (d, i) in enumerate(zip(D[0][1:], I[0][1:]), 1):
        print(f"  {rank}위  유사도 {d:.3f}  {rows[i]['case_id']}  {rows[i]['defect_type']}")


if __name__ == "__main__":
    main()
