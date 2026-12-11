"""
02_station_map.py  --  센서 -> 가상 공정단계(Station) 매핑

센서 이름은 익명이지만 센서 간 상관 구조는 실재한다. 다만 SECOM 의 상관 구조는
'크고 조밀한 블록'이 아니라 '작고 단단한 클리크 다수 + 독립 센서 다수'다.
(|corr|>=0.7 파트너 수 중앙값 2개, 전체 쌍의 0.73% 만이 >0.7)

따라서 average linkage 를 거리 임계로 잘라 응집도 높은 클리크를 추출하고,
그 중 큰 것부터 STA-01.. 로 명명한다. 어느 클리크에도 충분히 붙지 않는 센서는
억지로 배정하지 않고 STA-IND(독립 센서군)로 둔다.

  주의: STA-XX 는 데이터에서 유도된 '상관 블록'이며 실제 장비/공정 단계명이
        아니다. 리포트와 README 에 반드시 그렇게 명시할 것.

출력
  data/interim/station_map.json      sensor -> station
  data/interim/stations_summary.csv  station 별 크기/응집도
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim"

# --- 튜닝 파라미터 -------------------------------------------------------
T_CUT        = 0.45   # 1-|corr| 거리 임계. 낮출수록 더 단단한 클리크만 남는다
MIN_CLIQUE   = 5      # station 으로 승격할 최소 클리크 크기
N_STATIONS   = 10     # 사용할 station 개수 (큰 클리크 순)
ASSIGN_FLOOR = 0.35   # 잔여 센서를 station 에 흡수할 최소 평균 |corr|
# ------------------------------------------------------------------------


def build_corr(Z: pd.DataFrame) -> pd.DataFrame:
    corr = Z.corr(method="pearson").fillna(0.0)
    np.fill_diagonal(corr.values, 1.0)
    return corr


def tight_cliques(corr: pd.DataFrame) -> pd.Series:
    """average linkage + 거리 임계로 응집도 높은 센서 클리크 추출."""
    D = 1.0 - corr.abs().values
    D = np.clip((D + D.T) / 2, 0.0, None)      # 대칭화 + 부동소수 음수 방지
    np.fill_diagonal(D, 0.0)
    L = linkage(squareform(D, checks=False), method="average")
    lab = fcluster(L, t=T_CUT, criterion="distance")
    return pd.Series(lab, index=corr.index, name="clique")


def mean_abs_corr(corr: pd.DataFrame, members) -> float:
    if len(members) < 2:
        return np.nan
    sub = corr.loc[members, members].values
    iu = np.triu_indices(len(members), k=1)
    return float(np.abs(sub[iu]).mean())


def main():
    Z = pd.read_parquet(INTERIM / "z_scores.parquet")
    corr = build_corr(Z)
    print(f"[load] Z={Z.shape}")

    A = corr.abs().values.copy()
    np.fill_diagonal(A, 0.0)
    iu = np.triu_indices(len(A), 1)
    print(f"[구조] |corr|>0.7 인 쌍 {int((A[iu]>0.7).sum()):,} / {len(iu[0]):,} "
          f"({100*(A[iu]>0.7).mean():.2f}%)  |  파트너 0개 센서 {int(((A>=0.7).sum(1)==0).sum())}")

    clique = tight_cliques(corr)
    sizes = clique.value_counts()
    seeds = sizes[sizes >= MIN_CLIQUE].index[:N_STATIONS]
    print(f"[clique] t={T_CUT} -> 총 {len(sizes)}개, 크기>={MIN_CLIQUE} 인 것 "
          f"{int((sizes>=MIN_CLIQUE).sum())}개, station 으로 채택 {len(seeds)}개")

    station = pd.Series("STA-IND", index=corr.index, name="station")
    for i, c in enumerate(seeds):
        station[clique.index[clique == c]] = f"STA-{i+1:02d}"

    # 잔여 센서 흡수: 가장 상관이 높은 station 에, 단 ASSIGN_FLOOR 이상일 때만
    absorbed = 0
    leftovers = station.index[station == "STA-IND"]
    for s in leftovers:
        best, best_v = None, ASSIGN_FLOOR
        for st in [f"STA-{i+1:02d}" for i in range(len(seeds))]:
            members = station.index[(station == st) & (station.index != s)]
            v = corr.loc[s, members].abs().mean()
            if v > best_v:
                best, best_v = st, v
        if best:
            station[s] = best
            absorbed += 1
    print(f"[assign] 잔여 {len(leftovers)}개 중 {absorbed}개 흡수, "
          f"{int((station=='STA-IND').sum())}개는 STA-IND 유지")

    rows = []
    for st in sorted(station.unique()):
        members = station.index[station == st]
        rows.append({
            "station": st,
            "n_sensors": len(members),
            "mean_abs_intra_corr": mean_abs_corr(corr, members),
            "example_sensors": ", ".join(members[:5]),
        })
    summary = pd.DataFrame(rows)
    print("\n[station 요약]")
    print(summary.round(3).to_string(index=False))
    print(f"\n[커버리지] station 귀속 센서 {int((station!='STA-IND').sum())}/{len(station)}")

    station.to_json(INTERIM / "station_map.json", indent=2, force_ascii=False)
    summary.to_csv(INTERIM / "stations_summary.csv", index=False)
    print(f"[saved] {INTERIM/'station_map.json'}")


if __name__ == "__main__":
    main()
