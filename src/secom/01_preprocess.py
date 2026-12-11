"""
01_preprocess.py  --  SECOM -> "정상 대비 이탈량(z-score)" 행렬

수행 내용
  1) secom.data / secom_labels.data 로드, 시간순 정렬, case_id 부여
  2) 상수 컬럼 / 결측 과다 컬럼 제거
  3) 시간순 rolling median 으로 결측 대체
  4) pass(-1) 집단의 median/MAD 를 기준으로 robust z-score 산출

출력
  data/interim/cases.csv          case_id, ts, label
  data/interim/z_scores.parquet   case_id x sensor  (robust z)
  data/interim/sensor_stats.csv   센서별 필터링/스케일 정보
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
INTERIM.mkdir(parents=True, exist_ok=True)

# --- 튜닝 파라미터 -------------------------------------------------------
NAN_COL_THRESHOLD = 0.50   # 이 비율을 넘게 결측인 센서는 제거
ROLLING_WINDOW    = 51     # 결측 대체용 시간축 rolling median 창 크기
Z_CLIP            = 50.0   # 수치 안정성을 위한 z 클리핑
MAD_SCALE         = 1.4826 # MAD -> sigma 환산 상수 (정규분포 가정)
# ------------------------------------------------------------------------


def load_raw():
    X = pd.read_csv(RAW / "secom.data", sep=" ", header=None)
    X.columns = [f"S{c:03d}" for c in X.columns]
    y = pd.read_csv(RAW / "secom_labels.data", sep=" ", header=None,
                    names=["label", "ts"], quotechar='"')
    y["ts"] = pd.to_datetime(y["ts"], format="%d/%m/%Y %H:%M:%S")
    assert len(X) == len(y), "feature/label 행 수 불일치"
    return X, y


def make_case_ids(ts: pd.Series) -> pd.Series:
    """SECOM-YYYYMMDD-NNN  (같은 날 내 일련번호)"""
    day = ts.dt.strftime("%Y%m%d")
    seq = day.groupby(day).cumcount() + 1
    return day.str.cat(seq.map("{:03d}".format), sep="-").radd("SECOM-")


def filter_columns(X: pd.DataFrame):
    nan_ratio = X.isna().mean()
    n_unique = X.nunique(dropna=True)

    drop_const = n_unique <= 1
    drop_nan = nan_ratio > NAN_COL_THRESHOLD
    keep = ~(drop_const | drop_nan)

    stats = pd.DataFrame({
        "nan_ratio": nan_ratio,
        "n_unique": n_unique,
        "drop_constant": drop_const,
        "drop_high_nan": drop_nan,
        "kept_stage1": keep,
    })
    print(f"[filter] 상수 컬럼 제거      : {int(drop_const.sum())}")
    print(f"[filter] 결측>{NAN_COL_THRESHOLD:.0%} 컬럼 제거 : {int(drop_nan.sum())}")
    print(f"[filter] 1차 생존 컬럼      : {int(keep.sum())} / {X.shape[1]}")
    return X.loc[:, keep], stats


def impute_rolling_median(X: pd.DataFrame) -> pd.DataFrame:
    """시간순으로 정렬된 X 에 대해 중심 rolling median 으로 결측 대체.
    공정 드리프트가 있는 센서에서 전체 median 대체보다 왜곡이 적다."""
    rolled = X.rolling(window=ROLLING_WINDOW, center=True, min_periods=1).median()
    out = X.fillna(rolled)
    remaining = out.isna().sum().sum()
    if remaining:
        out = out.fillna(X.median())          # rolling 으로도 못 채운 경우
    print(f"[impute] 대체 전 결측 셀 {X.isna().values.sum():,} "
          f"-> rolling 후 {remaining:,} -> 최종 {out.isna().values.sum():,}")
    return out


def robust_zscore(X: pd.DataFrame, is_pass: np.ndarray, stats: pd.DataFrame):
    """pass 집단의 median/MAD 를 기준으로 전체 행을 표준화.

    기준을 pass 집단으로 두는 것이 핵심. 그래야 z 가 '정상 공정 대비 이탈'을
    의미하고, fail 행의 z 가 fail 자신에 의해 희석되지 않는다.
    """
    P = X.loc[is_pass]
    center = P.median()
    mad = (P - center).abs().median() * MAD_SCALE

    # MAD == 0 (pass 집단 내 값이 거의 상수) 인 센서 처리
    zero_mad = mad <= 0
    fallback_std = P.std(ddof=0)
    scale = mad.where(~zero_mad, fallback_std)
    dead = scale <= 0                       # 표준편차마저 0 -> 판별력 없음
    n_fb, n_dead = int((zero_mad & ~dead).sum()), int(dead.sum())
    print(f"[zscore] MAD=0 -> std 대체 : {n_fb}   |   척도 0 으로 제거 : {n_dead}")

    Z = (X.loc[:, ~dead] - center[~dead]) / scale[~dead]
    Z = Z.clip(-Z_CLIP, Z_CLIP)

    stats.loc[Z.columns, "pass_center"] = center[~dead]
    stats.loc[Z.columns, "pass_scale"] = scale[~dead]
    stats["mad_zero_fallback"] = stats.index.isin(mad.index[zero_mad & ~dead])
    stats["dropped_no_scale"] = stats.index.isin(scale.index[dead])
    stats["kept_final"] = stats.index.isin(Z.columns)
    print(f"[zscore] 최종 센서 수 : {Z.shape[1]}")
    return Z, stats


def main():
    X, y = load_raw()
    print(f"[load] X={X.shape}  pass={int((y.label==-1).sum())}  fail={int((y.label==1).sum())}")

    order = y["ts"].argsort(kind="stable")          # 시간순 정렬
    X, y = X.iloc[order].reset_index(drop=True), y.iloc[order].reset_index(drop=True)

    cases = pd.DataFrame({
        "case_id": make_case_ids(y["ts"]),
        "ts": y["ts"],
        "label": y["label"],
        "outcome": np.where(y["label"] == 1, "fail", "pass"),
    })
    assert cases.case_id.is_unique, "case_id 중복"

    Xk, stats = filter_columns(X)
    Xi = impute_rolling_median(Xk)
    Z, stats = robust_zscore(Xi, (y["label"] == -1).to_numpy(), stats)

    Z.index = cases["case_id"]
    Z.to_parquet(INTERIM / "z_scores.parquet")
    cases.to_csv(INTERIM / "cases.csv", index=False)
    stats.to_csv(INTERIM / "sensor_stats.csv", index_label="sensor")

    # 정상성 점검: pass 집단의 |z| 중앙값은 0.67 (=정규분포의 MAD) 부근이어야 한다
    is_fail = (cases["label"] == 1).to_numpy()
    print(f"\n[check] median |z|  pass={Z[~is_fail].abs().values.mean():.3f}  "
          f"fail={Z[is_fail].abs().values.mean():.3f}")
    print(f"[check] |z|>3 센서 수 평균  pass={(Z[~is_fail].abs()>3).sum(1).mean():.1f}  "
          f"fail={(Z[is_fail].abs()>3).sum(1).mean():.1f}")
    print(f"\n[saved] {INTERIM/'z_scores.parquet'}  {Z.shape}")


if __name__ == "__main__":
    main()
