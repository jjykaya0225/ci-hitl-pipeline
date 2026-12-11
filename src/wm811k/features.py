"""
features.py  --  웨이퍼맵 -> 기하 특징 (RAG 리포트의 '근거 수치')

WM-811K 의 waferMap 은 가변 크기 2D 배열이며 값의 의미는
    0 = 웨이퍼 밖,  1 = 정상 die,  2 = 불량 die

CNN 을 학습하지 않는다. 제공된 failureType 라벨을 결함 유형으로 그대로 쓰고,
여기서는 리포트에 넣을 '실측 근거 수치'만 계산한다. SECOM 파이프라인에서
z-score 가 하던 역할을 이 특징들이 대신한다.

자가검증:  python src/wm811k/features.py
    알려진 패턴(center/donut/edge-ring/edge-loc/loc/scratch/random/near-full)을
    합성해 각 특징이 패턴을 실제로 구분하는지 표로 출력한다.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage

EPS = 1e-9
RADIAL_BINS = (0.0, 0.33, 0.66, 1.01)   # center / mid / edge
ANGLE_BINS = 12


def _polar(die_mask: np.ndarray):
    """die 영역을 단위원으로 정규화한 극좌표 (r, theta) 격자."""
    ys, xs = np.nonzero(die_mask)
    cy, cx = ys.mean(), xs.mean()
    Y, X = np.mgrid[0:die_mask.shape[0], 0:die_mask.shape[1]]
    dy, dx = Y - cy, X - cx
    r = np.hypot(dy, dx)
    rmax = r[die_mask].max() + EPS
    return r / rmax, np.arctan2(dy, dx)


def wafer_features(wm: np.ndarray) -> dict:
    wm = np.asarray(wm)
    die = wm > 0
    defect = wm == 2
    n_die = int(die.sum())
    n_def = int(defect.sum())

    f = {
        "n_die": n_die,
        "n_defect": n_def,
        "defect_density": n_def / (n_die + EPS),
        "map_height": int(wm.shape[0]),
        "map_width": int(wm.shape[1]),
    }
    if n_die == 0 or n_def == 0:
        f.update({k: 0.0 for k in
                  ["center_ratio", "mid_ratio", "edge_ratio", "edge_concentration",
                   "center_concentration", "donut_score", "angular_entropy",
                   "largest_component_frac", "linearity", "radial_dispersion"]})
        f["n_components"] = 0
        return f

    r, th = _polar(die)
    rd = r[defect]

    # 반경 구간별 결함 밀도 비율 (해당 구간의 die 수로 정규화)
    dens = []
    for lo, hi in zip(RADIAL_BINS[:-1], RADIAL_BINS[1:]):
        band = die & (r >= lo) & (r < hi)
        nb = band.sum()
        dens.append((defect & band).sum() / (nb + EPS) if nb else 0.0)
    tot = sum(dens) + EPS
    f["center_ratio"], f["mid_ratio"], f["edge_ratio"] = [d / tot for d in dens]

    f["edge_concentration"] = float((rd > 0.8).mean())
    f["center_concentration"] = float((rd < 0.3).mean())
    # 도넛: 중간 고리가 중심/최외곽 모두보다 진한 정도
    f["donut_score"] = float(dens[1] / (max(dens[0], dens[2]) + EPS))

    # 각도 분포 엔트로피 (낮을수록 한 방향에 몰림 = 국부 결함)
    hist, _ = np.histogram(th[defect], bins=ANGLE_BINS, range=(-np.pi, np.pi))
    p = hist / (hist.sum() + EPS)
    p = p[p > 0]
    f["angular_entropy"] = float(-(p * np.log(p)).sum() / np.log(ANGLE_BINS))

    # 연결 성분 (8-연결)
    lab, ncomp = ndimage.label(defect, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel())[1:]
    f["n_components"] = int(ncomp)
    f["largest_component_frac"] = float(sizes.max() / (n_def + EPS))

    # 선형성: 결함 좌표 PCA 의 고유값 비 (높을수록 선형 = 스크래치)
    ys, xs = np.nonzero(defect)
    if len(ys) >= 2:
        C = np.cov(np.vstack([ys, xs]).astype(float))
        ev = np.sort(np.linalg.eigvalsh(C))[::-1]
        f["linearity"] = float(1.0 - ev[1] / (ev[0] + EPS))
    else:
        f["linearity"] = 0.0

    f["radial_dispersion"] = float(rd.std())

    # 최대 연결성분만 떼어 형상을 본다. 전체 불량 픽셀로 계산한 linearity 는
    # 배경 잡음에 희석돼 Scratch(선)와 Loc(덩어리)를 못 가른다.
    big = lab == (np.argmax(sizes) + 1)
    ys2, xs2 = np.nonzero(big)
    if len(ys2) >= 3:
        C = np.cov(np.vstack([ys2, xs2]).astype(float))
        ev = np.sort(np.linalg.eigvalsh(C))[::-1]
        f["comp_linearity"] = float(1.0 - ev[1] / (ev[0] + EPS))
        h = ys2.max() - ys2.min() + 1
        w = xs2.max() - xs2.min() + 1
        f["comp_aspect"] = float(max(h, w) / min(h, w))
        f["comp_fill"] = float(len(ys2) / (h * w))   # 선이면 낮고 덩어리면 높다
    else:
        f["comp_linearity"] = f["comp_fill"] = 0.0
        f["comp_aspect"] = 1.0
    return f


# --------------------------------------------------------------------------
# 자가검증: 알려진 패턴을 합성해 특징이 실제로 구분하는지 확인
# --------------------------------------------------------------------------
def _blank(n=64, seed=0):
    Y, X = np.mgrid[0:n, 0:n]
    r = np.hypot(Y - (n - 1) / 2, X - (n - 1) / 2) / ((n - 1) / 2)
    wm = np.where(r <= 1.0, 1, 0).astype(int)
    return wm, r


def _synth(kind, n=64, seed=0):
    rng = np.random.default_rng(seed)
    wm, r = _blank(n)
    die = wm > 0
    Y, X = np.mgrid[0:n, 0:n]
    th = np.arctan2(Y - (n - 1) / 2, X - (n - 1) / 2)
    noise = rng.random(wm.shape) < 0.01          # 모든 맵에 옅은 배경 잡음
    m = {
        "center":    r < 0.25,
        "donut":     (r > 0.35) & (r < 0.55),
        "edge-ring": r > 0.88,
        "edge-loc":  (r > 0.85) & (np.abs(th - 0.6) < 0.5),
        "loc":       (np.hypot(Y - n * 0.35, X - n * 0.65) < n * 0.10),
        "scratch":   (np.abs((Y - (n - 1) / 2) - 0.8 * (X - (n - 1) / 2)) < 1.2) & (r < 0.9),
        "random":    rng.random(wm.shape) < 0.10,
        "near-full": r < 0.95,
        "none":      np.zeros_like(die),
    }[kind]
    wm[die & (m | noise)] = 2
    return wm


def _selftest():
    import pandas as pd
    kinds = ["center", "donut", "edge-ring", "edge-loc", "loc",
             "scratch", "random", "near-full", "none"]
    rows = {k: wafer_features(_synth(k)) for k in kinds}
    df = pd.DataFrame(rows).T
    cols = ["defect_density", "center_concentration", "edge_concentration",
            "donut_score", "angular_entropy", "n_components",
            "largest_component_frac", "linearity", "comp_linearity", "comp_fill"]
    print("[합성 패턴에 대한 특징값]")
    print(df[cols].round(3).to_string())

    checks = [
        ("center 는 center_concentration 최대",
         df.center_concentration.idxmax() == "center"),
        ("edge-ring 은 edge_concentration 최대",
         df.edge_concentration.idxmax() == "edge-ring"),
        ("donut 은 donut_score 최대",
         df.donut_score.idxmax() == "donut"),
        ("scratch 는 linearity 최대",
         df.linearity.idxmax() == "scratch"),
        ("edge-loc 은 edge-ring 보다 angular_entropy 낮음",
         df.loc["edge-loc", "angular_entropy"] < df.loc["edge-ring", "angular_entropy"]),
        ("loc 은 단일 성분 지배 (largest_component_frac > 0.7)",
         df.loc["loc", "largest_component_frac"] > 0.7),
        ("scratch 는 comp_linearity 최대 (최대성분 기준)",
         df.comp_linearity.idxmax() == "scratch"),
        ("scratch 는 loc 보다 comp_fill 낮음 (선 vs 덩어리)",
         df.loc["scratch", "comp_fill"] < df.loc["loc", "comp_fill"]),
        ("random 은 성분 수 최다",
         df.n_components.idxmax() == "random"),
        ("near-full 은 defect_density 최대",
         df.defect_density.idxmax() == "near-full"),
        ("none 은 defect_density 최소",
         df.defect_density.idxmin() == "none"),
    ]
    print("\n[판별력 검증]")
    ok = 0
    for name, passed in checks:
        print(f"  {'PASS' if passed else 'FAIL'}  {name}")
        ok += bool(passed)
    print(f"\n{ok}/{len(checks)} 통과")
    return ok == len(checks)


if __name__ == "__main__":
    import sys
    sys.exit(0 if _selftest() else 1)
