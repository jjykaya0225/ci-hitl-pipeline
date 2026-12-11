"""
03_failure_modes.py  --  fail 사례의 센서 이탈 패턴 -> Failure Mode(FM) 유도

SECOM 에는 결함 유형 라벨이 없다. fail 로트들이 '어떤 센서 조합에서 어떻게
벗어났는가'로 군집화하여 FM-01.. 이라는 결함 유형 분류를 만든다.
이 FM 라벨이 이후 RAG 코퍼스의 결함 유형 메타데이터이자 retrieval 평가의
ground truth 가 된다.

군집화 축
  station 블록은 446 센서 중 119 개만 덮으므로(STA-IND 327) 군집 축으로는 약하다.
  대신 pass/fail 판별력이 큰 상위 센서를 축으로 삼고, station 은 FM 지문을
  서술하는 facet 으로 사용한다.
  (라벨을 특징 선택에 쓰지만 이는 예측 모델이 아니라 분류 체계 구축이다.
   FM 을 retrieval 평가의 정답으로 쓰는 것과 순환하지 않는다.)

출력
  data/interim/fm_assignments.csv   case_id, fm, severity, 근거 수치
  data/interim/fm_fingerprints.json FM 별 지문(지배 센서/station/시기)
  data/interim/fm_k_search.csv      k 탐색 결과
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim"

# --- 튜닝 파라미터 -------------------------------------------------------
N_DISC_SENSORS = 40    # 군집 축으로 쓸 판별 센서 수 (secom.names 베이스라인과 동일)
K_RANGE        = range(3, 9)
OUT_OF_SPEC_Z  = 3.0   # 이탈로 간주할 |z| 임계
TOP_SENSORS    = 5     # FM 지문에 기록할 상위 센서 수
BURST_HOURS    = 24    # 같은 이벤트로 묶어볼 시간 창
# ------------------------------------------------------------------------


def select_discriminative(Z, is_fail, n):
    """pass/fail Welch t-검정 |t| 상위 n 센서."""
    t, p = stats.ttest_ind(Z[is_fail], Z[~is_fail], equal_var=False, axis=0)
    rank = pd.Series(np.abs(t), index=Z.columns).sort_values(ascending=False)
    sel = rank.index[:n]
    print(f"[select] 판별 센서 {n}개  |t| 범위 {rank.iloc[n-1]:.2f} ~ {rank.iloc[0]:.2f}  "
          f"(p<0.01 인 센서 총 {int((p<0.01).sum())}개)")
    return list(sel), rank


def search_k(F):
    rows, labelings = [], {}
    for k in K_RANGE:
        for name, model in [("kmeans", KMeans(n_clusters=k, n_init=20, random_state=0)),
                            ("ward", AgglomerativeClustering(n_clusters=k, linkage="ward"))]:
            lab = model.fit_predict(F)
            sizes = np.bincount(lab)
            rows.append({"k": k, "algo": name,
                         "silhouette": silhouette_score(F, lab),
                         "min_size": int(sizes.min()), "max_size": int(sizes.max())})
            labelings[(k, name)] = lab
    return pd.DataFrame(rows), labelings


def severity_score(row):
    """이탈 크기 + 동시 이탈 폭 + 시간 군집성 의 합성 점수."""
    return (np.log1p(row["max_abs_z"]) * 2.0
            + np.log1p(row["n_out_of_spec"])
            + np.log1p(row["same_day_fail_count"]))


def main():
    Z = pd.read_parquet(INTERIM / "z_scores.parquet")
    cases = pd.read_csv(INTERIM / "cases.csv", parse_dates=["ts"])
    station = pd.read_json(INTERIM / "station_map.json", typ="series")
    is_fail = (cases["label"] == 1).to_numpy()
    print(f"[load] Z={Z.shape}  fail={int(is_fail.sum())}")

    sel, rank = select_discriminative(Z, is_fail, N_DISC_SENSORS)
    Zf = Z.loc[is_fail, sel]                      # 104 x 40 (부호 유지)
    F = StandardScaler().fit_transform(Zf.values)

    table, labelings = search_k(F)
    print("\n[k 탐색]")
    print(table.pivot(index="k", columns="algo",
                      values=["silhouette", "min_size"]).round(3).to_string())

    valid = table[table.min_size >= 5]             # 너무 작은 군집은 배제
    if valid.empty:
        valid = table
        print("[warn] 모든 조합에서 5 미만 군집 발생 — 크기 제약 무시")
    best = valid.loc[valid.silhouette.idxmax()]
    labels = labelings[(int(best.k), best.algo)]
    print(f"\n[선택] k={int(best.k)} ({best.algo})  silhouette={best.silhouette:.3f}")

    # 크기 내림차순으로 FM 번호 재부여
    order = pd.Series(labels).value_counts().index
    remap = {old: f"FM-{i+1:02d}" for i, old in enumerate(order)}
    fm = pd.Series([remap[l] for l in labels], index=Zf.index, name="fm")

    # --- 사례별 근거 수치 -------------------------------------------------
    fail_cases = cases.loc[is_fail].set_index("case_id")
    Zfull = Z.loc[is_fail]
    ev = pd.DataFrame({
        "fm": fm,
        "ts": fail_cases["ts"],
        "max_abs_z": Zfull.abs().max(axis=1),
        "n_out_of_spec": (Zfull.abs() > OUT_OF_SPEC_Z).sum(axis=1),
    })
    day = ev["ts"].dt.date
    ev["same_day_fail_count"] = day.map(day.value_counts())
    ev["severity_raw"] = ev.apply(severity_score, axis=1)
    ev["severity"] = pd.qcut(ev["severity_raw"], [0, .5, .8, 1.0],
                             labels=["Low", "Medium", "High"])

    # --- FM 지문 ----------------------------------------------------------
    fingerprints = {}
    for f in sorted(fm.unique()):
        m = fm == f
        prof = Zf[m].mean(axis=0)
        top = prof.abs().sort_values(ascending=False).index[:TOP_SENSORS]
        fingerprints[f] = {
            "n_cases": int(m.sum()),
            "top_sensors": [
                {"sensor": s, "mean_z": round(float(prof[s]), 2),
                 "station": str(station.get(s, "STA-IND"))} for s in top],
            "dominant_stations": pd.Series(
                [station.get(s, "STA-IND") for s in top]).value_counts().to_dict(),
            "mean_max_abs_z": round(float(ev.loc[m, "max_abs_z"].mean()), 2),
            "mean_n_out_of_spec": round(float(ev.loc[m, "n_out_of_spec"].mean()), 1),
            "severity_mix": ev.loc[m, "severity"].value_counts().to_dict(),
            "period": [str(ev.loc[m, "ts"].min().date()), str(ev.loc[m, "ts"].max().date())],
        }

    print("\n[FM 지문]")
    for f, d in fingerprints.items():
        tops = ", ".join(f"{t['sensor']}({t['mean_z']:+.1f},{t['station']})"
                         for t in d["top_sensors"])
        print(f"  {f}  n={d['n_cases']:3d}  max|z|={d['mean_max_abs_z']:5.1f}  "
              f"이탈센서={d['mean_n_out_of_spec']:5.1f}  {d['period'][0]}~{d['period'][1]}")
        print(f"         {tops}")

    print("\n[FM x 월]")
    print(pd.crosstab(ev["fm"], ev["ts"].dt.to_period("M")).to_string())
    print("\n[FM x 심각도]")
    print(pd.crosstab(ev["fm"], ev["severity"]).to_string())

    rarest = min(fingerprints, key=lambda f: fingerprints[f]["n_cases"])
    print(f"\n[홀드아웃 후보] 최소 빈도 FM = {rarest} "
          f"(n={fingerprints[rarest]['n_cases']}) -> 04 에서 코퍼스 제외 대상")

    ev.reset_index().to_csv(INTERIM / "fm_assignments.csv", index=False)
    (INTERIM / "fm_fingerprints.json").write_text(
        json.dumps(fingerprints, indent=2, ensure_ascii=False), encoding="utf-8")
    table.to_csv(INTERIM / "fm_k_search.csv", index=False)
    rank.to_csv(INTERIM / "sensor_discriminative_rank.csv", header=["abs_t"])
    print(f"\n[saved] {INTERIM/'fm_assignments.csv'}, fm_fingerprints.json")


if __name__ == "__main__":
    main()
