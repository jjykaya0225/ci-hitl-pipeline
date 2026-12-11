"""
01_load.py  --  LSWMD.pkl 적재 -> 라벨 정규화 -> 층화 표본 -> 기하 특징 추출

WM-811K 원본(LSWMD.pkl)은 811,457장 중 약 172,950장에만 failureType 라벨이 있고,
그 중 대부분이 'none' 이다. RAG 코퍼스에는 수백 건이면 충분하므로 클래스별로
층화 표본을 뽑은 뒤에만 특징을 계산한다.

  주의: 원본 pkl 은 약 3.5GB 이고 적재 시 RAM 을 4~8GB 쓴다.

사용법
  python src/wm811k/01_load.py                      # 기본: 클래스당 최대 80장
  python src/wm811k/01_load.py --per-class 200
  python src/wm811k/01_load.py --keep-none 40       # 'none' 클래스 표본 수

출력
  data/interim/wm811k_labeled_counts.csv   전체 라벨 분포 (표본 추출 전)
  data/interim/wm811k_features.parquet     표본 + 기하 특징
"""
from __future__ import annotations
import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import wafer_features            # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"

PKL_CANDIDATES = ["LSWMD.pkl", "WM811K.pkl", "wm811k.pkl"]
SEED = 0


def find_pkl() -> Path:
    for name in PKL_CANDIDATES:
        p = RAW / name
        if p.exists():
            return p
    hits = list(RAW.glob("*.pkl"))
    if hits:
        return hits[0]
    raise SystemExit(
        f"[error] {RAW} 에서 LSWMD.pkl 을 찾지 못했습니다.\n"
        f"        Kaggle: kaggle datasets download -d qingyi/wm811k-wafer-map -p data/raw\n"
        f"        받은 zip 을 풀어 LSWMD.pkl 을 data/raw/ 에 두세요.")


def norm_label(v) -> str | None:
    """failureType 은 ''(빈 array) 또는 array([['Center']]) 형태로 저장돼 있다."""
    if v is None:
        return None
    a = np.asarray(v, dtype=object)
    if a.size == 0:
        return None
    s = str(a.ravel()[0]).strip()
    return s or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=80,
                    help="결함 클래스당 최대 표본 수 (none 제외)")
    ap.add_argument("--keep-none", type=int, default=40,
                    help="'none' 클래스 표본 수")
    ap.add_argument("--pkl", type=str, default=None,
                    help="LSWMD.pkl 경로 (기본: data/raw 에서 자동 탐색). "
                         "kagglehub 캐시를 그대로 가리키면 2GB 복사를 피할 수 있다")
    args = ap.parse_args()

    pkl = Path(args.pkl).expanduser() if args.pkl else find_pkl()
    if not pkl.exists():
        raise SystemExit(f'[error] 파일이 없습니다: {pkl}')
    print(f"[load] {pkl}  ({pkl.stat().st_size/1e9:.2f} GB) 적재 중... RAM 4~8GB 필요")
    df = pd.read_pickle(pkl)
    print(f"[load] {len(df):,} 행, 컬럼 {list(df.columns)}")

    df["label"] = df["failureType"].map(norm_label)
    labeled = df[df["label"].notna()].copy()
    counts = labeled["label"].value_counts()
    print(f"\n[라벨] 라벨 있는 웨이퍼 {len(labeled):,} / {len(df):,} "
          f"({100*len(labeled)/len(df):.1f}%)")
    print(counts.to_string())
    counts.to_csv(INTERIM / "wm811k_labeled_counts.csv", header=["n_wafers"])

    # 층화 표본 -------------------------------------------------------------
    parts = []
    for lab, grp in labeled.groupby("label"):
        n = args.keep_none if lab.lower() == "none" else args.per_class
        n = min(n, len(grp))
        parts.append(grp.sample(n=n, random_state=SEED))
    sample = pd.concat(parts).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    # 표본만 남기고 원본 811k 행을 즉시 메모리에서 해제 (RAM 절약의 핵심)
    del df, labeled, parts
    gc.collect()
    print("[mem] 원본 해제 완료")
    print(f"\n[표본] {len(sample):,} 장")
    print(sample["label"].value_counts().to_string())

    # 기하 특징 -------------------------------------------------------------
    print("\n[특징] 추출 중...")
    feats, bad = [], 0
    for i, wm in enumerate(sample["waferMap"]):
        try:
            feats.append(wafer_features(wm))
        except Exception as e:                      # 손상된 맵은 건너뛴다
            feats.append({})
            bad += 1
            if bad <= 3:
                print(f"  [warn] idx={i} 특징 계산 실패: {e}")
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(sample)}", end="\r")
    F = pd.DataFrame(feats)
    print(f"\n[특징] 완료. 실패 {bad}건, 특징 {F.shape[1]}개")

    # LSWMD.pkl 은 trainTestLabel 이 'trianTestLabel' 로 오타난 채 배포돼 있다.
    # 배포본마다 컬럼명이 달라 존재하는 것만 골라 쓴다.
    meta_wanted = ["lotName", "waferIndex", "dieSize",
                   "trainTestLabel", "trianTestLabel"]
    meta = [c for c in meta_wanted if c in sample.columns]
    missing = [c for c in meta_wanted if c not in sample.columns]
    if missing:
        print(f"[meta] 없는 컬럼 건너뜀: {missing}")
    M = sample[meta].reset_index(drop=True).copy()
    # failureType 과 마찬가지로 배열에 싸인 채 저장된 컬럼들을 스칼라로 편다
    for c in M.columns:
        if M[c].dtype == object:
            M[c] = M[c].map(lambda v: norm_label(v) if isinstance(v, np.ndarray) else v)
    out = pd.concat([
        sample[["label"]].reset_index(drop=True), M, F,
    ], axis=1).rename(columns={"trianTestLabel": "trainTestLabel"})
    out["wafer_id"] = [f"WM-{i:05d}" for i in range(len(out))]
    out = out.dropna(subset=["n_die"])

    # 라벨별 특징 프로파일 — 라벨이 특징으로 실제 구분되는지 즉시 확인
    key = ["defect_density", "center_concentration", "edge_concentration",
           "donut_score", "angular_entropy", "largest_component_frac", "linearity"]
    print("\n[라벨별 특징 평균]")
    print(out.groupby("label")[key].mean().round(3).to_string())

    # 표본 웨이퍼맵을 따로 저장해 둔다. 특징을 고칠 때마다 2GB 원본을
    # 다시 읽지 않아도 되도록 (02 이후 단계에서 그림 렌더링에도 쓴다).
    maps = pd.DataFrame({"wafer_id": out["wafer_id"].values,
                         "label": out["label"].values,
                         "waferMap": sample["waferMap"].values[:len(out)]})
    maps.to_pickle(INTERIM / "wm811k_sample_maps.pkl")
    print(f"[saved] {INTERIM/'wm811k_sample_maps.pkl'}  "
          f"({(INTERIM/'wm811k_sample_maps.pkl').stat().st_size/1e6:.1f} MB)")

    out.to_parquet(INTERIM / "wm811k_features.parquet", index=False)
    print(f"\n[saved] {INTERIM/'wm811k_features.parquet'}  {out.shape}")


if __name__ == "__main__":
    main()
