"""
describe.py  --  측정 수치를 '말'로 옮기는 규칙 (단일 출처)

사례집을 만들 때(02_build_corpus.py)와 새 이슈를 검색할 때(04_retrieve.py)가
**반드시 같은 규칙**으로 문장을 만들어야 한다. 양쪽이 조금이라도 다르면
색인과 질의가 어긋나 검색이 망가진다. 그래서 규칙을 이 파일 한 곳에만 둔다.

임계값은 실제 680장의 사분위수와 결함 유형별 평균에서 뽑은 값이다.
"""
from __future__ import annotations

import pandas as pd


def describe_pattern(r: pd.Series) -> list[str]:
    """수치를 '말'로 옮긴다. 검색은 이 문장들을 보고 유형을 구분한다.

    규칙: 해당하는 조건이 없으면 아무 문장도 넣지 않는다.
          모든 리포트에 전부 넣으면 다시 다 비슷해진다.
    """
    p = []

    # ② 외곽 집중 — Edge-Ring 을 살리는 문장
    if r.edge_concentration > 0.70:
        p.append("결함이 웨이퍼 최외곽을 따라 띠 모양으로 강하게 집중되어 있다.")
    elif r.edge_concentration > 0.52:
        p.append("결함이 가장자리 쪽으로 뚜렷하게 치우쳐 있다.")
    elif r.edge_concentration < 0.30:
        p.append("가장자리는 대체로 깨끗하다.")

    # ③ 중심 집중 — Center 를 살리는 문장
    # TODO: r.center_concentration  > 0.18 / 0.11~0.18 / < 0.07
    if r.center_concentration > 0.18:
        p.append("결함이 웨이퍼 중심부에 뭉쳐 있다.")
    elif r.center_concentration > 0.11:
        p.append("중심부에도 결함이 다소 관찰된다.")
    elif r.center_concentration < 0.07:
        p.append("중심부는 거의 영향받지 않았다.")

    # ④ 중간 반경 링
    # TODO: r.donut_score  > 1.2 / 0.9~1.2 / < 0.35
    if r.donut_score > 1.2:
        p.append("중심과 최외곽은 정상인데 중간 반경 영역에만 고리 형태로 결함이 몰려 있다.")
    elif r.donut_score > 0.9:
        p.append("중간 반경대에 결함이 다소 집중된다.")
    elif r.donut_score < 0.35:
        p.append("특정 반경대에 몰리는 경향은 없다.")

    # ⑤ 형상 — Scratch 를 살리는 문장 (두 값을 같이 봐야 한다)
    # TODO: r.comp_linearity 와 r.comp_fill 조합
    if r.comp_linearity > 0.85 and r.comp_fill < 0.30:
        p.append("가늘고 긴 선 형태로, 한 방향으로 길게 이어진 흔적이다.")
    elif r.comp_linearity > 0.85 and r.comp_fill >= 0.30:
        p.append("길쭉한 형태이나 폭이 있는 덩어리다.")
    elif r.comp_fill > 0.55:
        p.append("결함이 빈틈없이 꽉 찬 덩어리를 이룬다.")
    elif r.comp_fill < 0.15:
        p.append("결함이 매우 얇게 퍼져 선이나 띠에 가깝다.")

    # ⑥ 방향 쏠림 — Edge-Loc 과 Edge-Ring 을 가르는 문장
    # TODO: r.angular_entropy  < 0.92 / > 0.98
    if r.angular_entropy < 0.92:
        p.append("결함이 특정 방향 한 구간에만 몰려 있다.")
    elif r.angular_entropy > 0.98:
        p.append("결함이 전 방향에 고르게 나타난다.")


    # ⑦ 덩어리 구조
    # TODO: r.largest_component_frac  > 0.75 / 0.25~0.75 / < 0.15
    if r.largest_component_frac > 0.75:
        p.append("결함이 하나의 큰 덩어리로 이어져 있다.")
    elif r.largest_component_frac > 0.25:
        p.append("몇 개의 덩어리로 나뉘어 있다.")
    elif r.largest_component_frac < 0.15:
        p.append("결함이 잘게 흩어져 있고 뭉친 곳이 없다.")

    # ① 불량 규모
    # TODO: r.defect_density  5단계
    if r.defect_density < 0.12:
        p.append("불량이 극히 국소적으로만 발생했다.")
    elif r.defect_density < 0.20:
        p.append("불량 규모는 경미한 수준이다.")
    elif r.defect_density < 0.35:
        p.append("웨이퍼의 상당 면적에서 불량이 확인된다.")
    elif r.defect_density < 0.60:
        p.append("불량이 웨이퍼 전반에 광범위하게 퍼져 있다.")
    elif r.defect_density > 0.60:
        p.append("웨이퍼 대부분의 die가 불량으로, 사실상 전면 손실이다. ")

    return p
