"""
02_build_corpus.py  --  측정 수치 -> 트러블슈팅 리포트 코퍼스

1단계의 마지막. 680장의 측정 수치를 엔지니어가 읽는 문장으로 바꿔 RAG 검색
대상 사례집을 만든다.

  홀드아웃:  Near-full, Donut 은 사례집에서 완전히 제외하고 평가용 쿼리로만
             쓴다. '과거에 없던 신종 리스크'를 만들어 HITL 에스컬레이션이
             실제로 작동하는지 시험하기 위함이다.

  근거의 출처 구분 (중요):
    measured   - 웨이퍼맵에서 실제로 계산한 값. 불량률, 엣지 집중도, lot 재발 등
    attributed - WM-811K 에 없는 정보. 결함 패턴 -> 공정/원인/조치 매핑은
                 반도체 도메인 상식으로 붙인 것이지 데이터가 말해준 게 아니다.
    리포트마다 provenance 필드로 둘을 명시한다. 포트폴리오에서 이 구분이
    없으면 '지어낸 데이터'로 읽힌다.

출력
  data/corpus/reports.jsonl          사례집 (홀드아웃 제외)
  data/eval/holdout_queries.jsonl    홀드아웃 2종 = 신종 리스크 쿼리
  data/eval/routing_ground_truth.csv 라우팅 정답지
  outputs/사례집_미리보기.csv
  outputs/사례집_샘플.txt
"""
from __future__ import annotations   # 반드시 파일의 첫 번째 코드여야 한다
import json
import random
import sys
from pathlib import Path

print("실행 중인 파이썬:", sys.executable)

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from describe import describe_pattern   # 문장 생성 규칙은 describe.py 한 곳에만 둔다

ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim"
CORPUS = ROOT / "data" / "corpus"
EVAL = ROOT / "data" / "eval"
VIEW = ROOT / "outputs"
for d in (CORPUS, EVAL, VIEW):
    d.mkdir(parents=True, exist_ok=True)

HOLDOUT = {"Near-full", "Donut"}
SEED = 0

# --- 도메인 귀속 매핑 (attributed — 데이터가 아니라 도메인 상식) ------------
DOMAIN = {
    "Center": dict(
        step="증착/CMP",
        cause="웨이퍼 중심부의 막 두께 또는 연마량 불균일. 회전 기반 공정에서 중심축 근처는 "
              "선속도가 낮아 중심-엣지 편차가 생기기 쉽다.",
        action="증착 챔버 중심부 가스 분사 노즐 점검, CMP 패드 컨디셔닝 이력 확인, "
               "중심-엣지 두께 프로파일 재측정",
        verify="후속 3개 lot 의 중심부 불량률이 기준선 이하로 복귀하는지 확인"),
    "Edge-Ring": dict(
        step="식각/세정",
        cause="웨이퍼 최외곽 링 영역의 공정 균일도 이상. 엣지 배제(edge exclusion) 설정, "
              "포커스 링 마모, 또는 세정 시 엣지 비드 잔류가 전형적 원인.",
        action="포커스 링 마모도 및 교체 주기 확인, 엣지 배제 폭 설정값 검토, "
               "베벨 세정 레시피 점검",
        verify="포커스 링 교체 후 엣지 집중도가 0.5 이하로 떨어지는지 확인"),
    "Edge-Loc": dict(
        step="식각/핸들링",
        cause="가장자리 특정 각도 구간에만 나타나는 국부 이상. 척 클램프 접촉 자국이나 "
              "특정 방향의 가스 흐름 편중이 의심된다.",
        action="척 클램프 3점 접촉 위치와 결함 각도 대조, 챔버 배기 방향 점검, "
               "웨이퍼 로딩 각도(notch orientation) 이력 확인",
        verify="클램프 정비 후 동일 각도 구간 재발 여부를 5개 lot 추적"),
    "Loc": dict(
        step="공정 전반",
        cause="웨이퍼 내 특정 위치에 국한된 결함 덩어리. 장비 내 국부 파티클 소스나 "
              "특정 위치의 온도/압력 편차가 원인일 수 있다.",
        action="결함 좌표를 챔버 내 물리적 위치로 역매핑, 해당 구간 파티클 카운트 측정, "
               "직전 PM(예방정비) 이력 대조",
        verify="파티클 카운트 정상화 및 동일 좌표 재발 없음을 3개 lot 확인"),
    "Random": dict(
        step="공정 전반",
        cause="특정 패턴 없이 웨이퍼 전면에 흩어진 결함. 파티클 오염이 지배적이며 "
              "클린룸 환경, 가스 라인 필터, 또는 이송 경로 오염이 후보다.",
        action="챔버 파티클 카운트 및 클린룸 파티클 모니터 확인, 가스 라인 필터 교체 주기 점검, "
               "웨이퍼 이송 경로 청정도 검사",
        verify="파티클 소스 제거 후 전면 불량률이 기준선으로 복귀하는지 확인"),
    "Scratch": dict(
        step="핸들링/이송",
        cause="가늘고 긴 선형 결함. 이송 로봇 암, 척 표면 이물, 또는 카세트 슬롯과의 "
              "물리적 접촉으로 발생하는 기계적 스크래치.",
        action="이송 로봇 암 패드 마모 및 얼라인 점검, 척 표면 이물 검사, "
               "카세트 슬롯 변형 여부 확인",
        verify="로봇 티칭 재조정 후 선형 결함 재발 없음을 5개 lot 추적"),
    "none": dict(
        step="해당 없음",
        cause="유의미한 공간 패턴이 없는 산발적 불량. 통상 변동 범위로 판단된다.",
        action="별도 조치 불요. 정기 모니터링 유지",
        verify="다음 정기 리뷰에서 추세 확인"),
    "Donut": dict(
        step="증착/식각",
        cause="중심과 최외곽은 정상인데 중간 반경 영역에만 링 형태로 결함이 집중. "
              "회전 속도와 가스 흐름의 상호작용으로 특정 반경에 정체 구간이 생긴 경우.",
        action="회전 속도 프로파일 및 가스 유량 재검토, 중간 반경 두께 측정",
        verify="레시피 조정 후 중간 반경 결함 밀도 정상화 확인"),
    "Near-full": dict(
        step="공정 전반",
        cause="웨이퍼 거의 전면이 불량. 단일 공정의 미세 편차가 아니라 레시피 오적용, "
              "장비 심각 고장, 또는 이전 공정 누락 등 치명적 사건.",
        action="해당 lot 전량 홀드, 장비 인터락 이력 및 레시피 적용 로그 즉시 확인, "
               "동일 장비 처리 lot 전수 검사",
        verify="근본 원인 확정 및 장비 재가동 승인 전까지 생산 중단"),
}

# --- 대안 가설 (attributed) ------------------------------------------------
# 같은 결함 패턴을 보고도 엔지니어마다 다른 원인을 지목한다. 모든 리포트가
# 동일한 원인 문장을 쓰면 CI 의 Consistency 가 항상 1.0 이 되어 측정 자체가
# 무의미해지므로, 유형별로 그럴듯한 대안 가설을 섞는다. ALT_RATIO 만큼의
# 사례가 대안 가설을 갖는다.
ALT_RATIO = 0.30
ALT = {
    "Center": [
        ("스핀 코터 중심부 도포 불균일. 레지스트 토출량 또는 스핀 가속 프로파일 이상이 "
         "중심에 두께 편차를 남긴 경우.",
         "스핀 코터 토출 노즐 정렬 및 토출량 캘리브레이션, 스핀 가속 레시피 검토"),
        ("웨이퍼 척의 중심부 진공 흡착 불량으로 인한 국부 열전달 편차.",
         "척 진공 홀 막힘 점검, 웨이퍼 후면 접촉 상태 및 척 온도 맵 측정"),
    ],
    "Edge-Ring": [
        ("엣지 링 영역의 플라즈마 시스 왜곡. 챔버 상부 전극과 포커스 링 간 높이 편차가 "
         "외곽 식각률을 끌어올린 경우.",
         "상부 전극-포커스 링 갭 실측, 플라즈마 균일도 맵 재취득"),
        ("베벨 세정 후 엣지 건조 불량으로 인한 워터마크 잔류.",
         "스핀 건조 회전수 및 질소 퍼지 유량 점검, 엣지 건조 시간 연장 검토"),
    ],
    "Edge-Loc": [
        ("웨이퍼 노치 정렬 오차로 특정 각도가 반복적으로 동일 위치에 놓인 경우.",
         "얼라이너 노치 검출 정밀도 점검, 최근 lot 의 노치 각도 산포 분석"),
        ("챔버 배기구 방향의 가스 흐름 편중.",
         "배기 컨덕턴스 균형 점검, 챔버 내 유동 시뮬레이션 결과와 결함 각도 대조"),
    ],
    "Loc": [
        ("직전 공정 장비의 특정 챔버에서 유입된 파티클. 챔버별 이력 분리가 필요하다.",
         "lot 의 챔버 경유 이력 추출, 챔버별 결함 발생률 비교"),
        ("포토 마스크 국부 오염 또는 결함이 동일 위치에 전사된 경우.",
         "해당 레이어 마스크 검사 이력 확인, 동일 마스크 사용 lot 간 결함 좌표 일치 여부 대조"),
    ],
    "Random": [
        ("웨이퍼 이송 중 정전기 방전(ESD)에 의한 산발적 손상.",
         "이오나이저 동작 상태 점검, 이송 경로 정전기 전위 측정"),
        ("가스 라인 내부 입자 발생. 필터 후단 오염이 의심된다.",
         "가스 라인 필터 차압 확인 및 후단 파티클 측정, MFC 이력 점검"),
    ],
    "Scratch": [
        ("CMP 슬러리 내 이상 응집 입자에 의한 긁힘.",
         "슬러리 입도 분포 측정, 슬러리 공급 라인 필터 점검"),
        ("웨이퍼 카세트 슬롯 변형으로 인한 삽입/취출 시 접촉.",
         "카세트 슬롯 치수 검사 및 노후 카세트 교체, 로봇 삽입 깊이 재티칭"),
    ],
    "none": [],
    "Donut": [],
    "Near-full": [],
}

# 서술 다양성 — 같은 문형만 반복하면 검색이 문장 형식만 보고 맞히게 되어
# retrieval 성능이 부풀려진다. 관측 문장을 여러 변형으로 돌려쓴다.
OBS_TEMPLATES = [
    "총 {n_die:,}개 die 중 {n_defect:,}개가 불량으로 판정되어 불량률 {pct:.1f}% 를 기록했다.",
    "웨이퍼 전체 {n_die:,} die 기준 불량 {n_defect:,}개, 불량률 {pct:.1f}% 로 집계되었다.",
    "검사 결과 {n_die:,}개 die 가운데 {n_defect:,}개에서 불량이 확인됐다 (불량률 {pct:.1f}%).",
]
SPATIAL_TEMPLATES = [
    "공간 분포를 보면 불량 die 의 {edge:.0f}% 가 외곽부(r>0.8), {center:.0f}% 가 중심부(r<0.3)에 위치한다.",
    "결함 위치는 외곽 {edge:.0f}%, 중심 {center:.0f}% 로 분포한다.",
    "반경 방향 분포상 외곽부에 {edge:.0f}%, 중심부에 {center:.0f}% 가 몰려 있다.",
]
SHAPE_TEMPLATES = [
    "최대 결함 덩어리가 전체 불량의 {frac:.0f}% 를 차지하며, 덩어리 채움률 {fill:.2f} / 선형성 {lin:.2f} 의 형상을 보인다.",
    "결함은 {ncomp}개 덩어리로 나뉘고 그 중 최대 덩어리가 {frac:.0f}% 를 차지한다 (채움률 {fill:.2f}, 선형성 {lin:.2f}).",
    "형상 지표는 채움률 {fill:.2f}, 선형성 {lin:.2f} 이며 최대 덩어리 비중은 {frac:.0f}% 다.",
]


def severity(df: pd.DataFrame) -> pd.Series:
    """심각도 3등급 = 절대 수율 영향 + 같은 결함 유형 내 상대 심각도 + 계통성.

    전체 불량률 순위만 쓰면 유형별 불량률 차이가 워낙 커서(Near-full 87% vs
    Scratch 10%) 심각도가 결함 유형의 복사본이 되어 버린다. 같은 Edge-Ring
    안에서도 경미한 건과 심각한 건이 갈려야 스코어카드로서 의미가 있으므로,
    유형 내 상대 순위를 절반 비중으로 섞는다.
    """
    d = df["defect_density"]
    absolute = d.rank(pct=True)                              # 유형 간 비교
    within = d.groupby(df["label"]).rank(pct=True)           # 유형 내 비교
    systematic = df["label"].isin(["Center", "Edge-Ring", "Donut", "Edge-Loc"])
    score = 0.40 * absolute + 0.45 * within + 0.15 * systematic.astype(float)
    return pd.cut(score.rank(pct=True), [0, .5, .8, 1.0],
                  labels=["Low", "Medium", "High"], include_lowest=True)


def build_narrative(r: pd.Series, rng: random.Random) -> str:
    obs = rng.choice(OBS_TEMPLATES).format(
        n_die=int(r.n_die), n_defect=int(r.n_defect), pct=100 * r.defect_density)
    spa = rng.choice(SPATIAL_TEMPLATES).format(
        edge=100 * r.edge_concentration, center=100 * r.center_concentration)
    shp = rng.choice(SHAPE_TEMPLATES).format(
        frac=100 * r.largest_component_frac, fill=r.comp_fill,
        lin=r.comp_linearity, ncomp=int(r.n_components))
    return " ".join([obs, spa, shp] + describe_pattern(r))


def main():
    rng = random.Random(SEED)
    df = pd.read_parquet(INTERIM / "wm811k_features.parquet")
    df["severity"] = severity(df)

    # lot 재발: 같은 lot 에서 2장 이상 불량 웨이퍼가 나온 경우 (measured)
    lot_n = df.groupby("lotName")["wafer_id"].transform("size")
    df["lot_wafer_count"] = lot_n
    df["recurrence"] = lot_n > 1

    records = []
    for _, r in df.iterrows():
        dom = DOMAIN[r["label"]]
        # 일부 사례는 대안 가설을 채택한다 (CI Consistency 가 측정 가능해지도록)
        alts = ALT.get(r["label"], [])
        if alts and rng.random() < ALT_RATIO:
            cause, action = rng.choice(alts)
            hypothesis = "alternative"
        else:
            cause, action = dom["cause"], dom["action"]
            hypothesis = "primary"
        rec = {
            "case_id": r["wafer_id"],
            "defect_type": r["label"],
            "process_step": dom["step"],
            "severity": str(r["severity"]),
            "lot_id": r["lotName"],
            "recurrence": bool(r["recurrence"]),
            "evidence": {
                "n_die": int(r["n_die"]),
                "n_defect": int(r["n_defect"]),
                "defect_density": round(float(r["defect_density"]), 4),
                "edge_concentration": round(float(r["edge_concentration"]), 3),
                "center_concentration": round(float(r["center_concentration"]), 3),
                "donut_score": round(float(r["donut_score"]), 3),
                "n_components": int(r["n_components"]),
                "largest_component_frac": round(float(r["largest_component_frac"]), 3),
                "comp_fill": round(float(r["comp_fill"]), 3),
                "comp_linearity": round(float(r["comp_linearity"]), 3),
                "lot_wafer_count": int(r["lot_wafer_count"]),
            },
            "narrative": build_narrative(r, rng),
            "search_text": " ".join(describe_pattern(r)),   # 검색 전용. 숫자 제외
            "suspected_cause": cause,
            "recommended_action": action,
            "verification": dom["verify"],
            "hypothesis": hypothesis,
            "provenance": {
                "measured": ["evidence.*", "defect_type", "lot_id", "recurrence", "narrative"],
                "attributed": ["process_step", "suspected_cause",
                               "recommended_action", "verification"],
                "note": "defect_type 은 WM-811K 원본 라벨. process_step 이하는 결함 패턴에 "
                        "대한 반도체 도메인 상식 매핑이며 데이터에서 유도된 값이 아님.",
            },
        }
        # 검색 대상이 될 본문 (임베딩 입력)
        rec["text"] = (
            f"[결함 유형] {rec['defect_type']}  [공정] {rec['process_step']}  "
            f"[심각도] {rec['severity']}\n"
            f"[관측] {rec['narrative']}\n"
            f"[추정 원인] {rec['suspected_cause']}\n"
            f"[권장 조치] {rec['recommended_action']}\n"
            f"[검증 방법] {rec['verification']}"
        )
        records.append(rec)

    corpus = [r for r in records if r["defect_type"] not in HOLDOUT]
    holdout = [r for r in records if r["defect_type"] in HOLDOUT]

    def dump(path, rows):
        with open(path, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    dump(CORPUS / "reports.jsonl", corpus)
    dump(EVAL / "holdout_queries.jsonl", holdout)

    # 라우팅 정답지: 홀드아웃 = 에스컬레이션이 정답
    gt = pd.DataFrame([{
        "case_id": r["case_id"],
        "defect_type": r["defect_type"],
        "severity": r["severity"],
        "in_corpus": r["defect_type"] not in HOLDOUT,
        "expected_routing": "ESCALATE" if r["defect_type"] in HOLDOUT else "AUTO",
    } for r in records])
    gt.to_csv(EVAL / "routing_ground_truth.csv", index=False, encoding="utf-8-sig")

    print(f"[사례집] {len(corpus)}건  (검색 대상)")
    print(pd.Series([r["defect_type"] for r in corpus]).value_counts().to_string())
    print(f"\n[홀드아웃] {len(holdout)}건  (신종 리스크 쿼리 — 사례집에 없음)")
    print(pd.Series([r["defect_type"] for r in holdout]).value_counts().to_string())
    print("\n[심각도 분포 — 사례집]")
    print(pd.crosstab(pd.Series([r["defect_type"] for r in corpus]),
                      pd.Series([r["severity"] for r in corpus])).to_string())
    print(f"\n[재발(같은 lot 복수 불량)] {sum(r['recurrence'] for r in corpus)}건 / {len(corpus)}건")

    print("\n[원인 가설 분포] 같은 결함 유형 안에서도 원인 해석이 갈리도록 섞은 결과")
    print(pd.crosstab(pd.Series([r["defect_type"] for r in corpus]),
                      pd.Series([r["hypothesis"] for r in corpus])).to_string())

    # 사람이 볼 수 있는 형태로도 저장
    prev = pd.DataFrame([{
        "case_id": r["case_id"], "결함유형": r["defect_type"],
        "공정": r["process_step"], "심각도": r["severity"],
        "lot": r["lot_id"], "재발": r["recurrence"],
        "불량률(%)": round(100 * r["evidence"]["defect_density"], 1),
        "관측": r["narrative"],
    } for r in corpus])
    prev.to_csv(VIEW / "사례집_미리보기.csv", index=False, encoding="utf-8-sig")

    with open(VIEW / "사례집_샘플.txt", "w", encoding="utf-8") as fh:
        fh.write("사례집 샘플 — 결함 유형별 1건씩\n" + "=" * 70 + "\n\n")
        seen = set()
        for r in corpus:
            if r["defect_type"] in seen:
                continue
            seen.add(r["defect_type"])
            fh.write(f"### {r['case_id']}  (lot {r['lot_id']})\n{r['text']}\n\n"
                     f"{'-' * 70}\n\n")
    print(f"\n[saved] {CORPUS / 'reports.jsonl'}")
    print(f"[saved] {EVAL / 'holdout_queries.jsonl'}, routing_ground_truth.csv")
    print(f"[saved] {VIEW / '사례집_미리보기.csv'}, 사례집_샘플.txt")


if __name__ == "__main__":
    main()
