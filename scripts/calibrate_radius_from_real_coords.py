"""실제 전국 LOCALDATA 좌표(야간상권 92,237건 · 편의점 31,153건)에 cKDTree + 가우시안 거리 감쇠(σ=350m)를 적용해
지름 기준(30m / 50m / 150m / 300m / 500m / 1000m, 즉 반경 15m~500m) 실효 밀도 증가율과 차등 가중치를 학습하는 스크립트.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
WEIGHTS_JSON = DATA_DIR / "learned_scoring_weights.json"

DIAMETERS = (30, 50, 150, 300, 500, 1000)
REF_RADIUS = 300.0  # 기존 기본 반경(300m) 대비 비율
SIGMA_M = 350.0


def to_meters_xy(coords: list[list[float]]) -> np.ndarray:
    arr = np.asarray(coords, dtype=float)
    m_per_lat = 111_320.0
    m_per_lon = 111_320.0 * math.cos(math.radians(36.5))
    return np.column_stack([arr[:, 0] * m_per_lat, arr[:, 1] * m_per_lon])


def measure_decayed_scaling(xy: np.ndarray, sample_xy: np.ndarray) -> dict:
    tree = cKDTree(xy)
    radii = [d // 2 for d in DIAMETERS] + [300]
    eff_counts = {r: [] for r in radii}
    for pt in sample_xy:
        idx_max = tree.query_ball_point(pt, 500.0)
        if not idx_max:
            for r in radii:
                eff_counts[r].append(0.0)
            continue
        pts = xy[idx_max]
        dists = np.sqrt(((pts - pt) ** 2).sum(axis=1))
        w = np.exp(-(dists ** 2) / (2.0 * SIGMA_M ** 2))
        for r in radii:
            eff_counts[r].append(float(w[dists <= r].sum()))

    arrs = {r: np.asarray(eff_counts[r], dtype=float) for r in radii}
    valid = arrs[300] >= 0.5
    ref_mean = max(1e-6, float(np.mean(arrs[300][valid])))
    ratios = {d: float(np.mean(arrs[d // 2][valid]) / ref_mean) for d in DIAMETERS}
    return {
        "sigma_meters": SIGMA_M,
        "mean_decayed_counts_by_diameter": {str(d): round(float(np.mean(arrs[d // 2][valid])), 2) for d in DIAMETERS},
        "decayed_ratios_vs_base300m_radius": {str(d): round(ratios[d], 3) for d in DIAMETERS},
    }


def main() -> None:
    night_coords = json.loads((DATA_DIR / "localdata_night_coords.json").read_text(encoding="utf-8"))
    conv_coords = json.loads((DATA_DIR / "localdata_conv_coords.json").read_text(encoding="utf-8"))

    night_xy = to_meters_xy(night_coords)
    conv_xy = to_meters_xy(conv_coords)

    rng = np.random.default_rng(42)
    idx = rng.choice(len(conv_xy), size=min(1500, len(conv_xy)), replace=False)
    sample_xy = conv_xy[idx]

    night_stats = measure_decayed_scaling(night_xy, sample_xy)
    conv_stats = measure_decayed_scaling(conv_xy, sample_xy)

    weights = json.loads(WEIGHTS_JSON.read_text(encoding="utf-8"))
    caps = weights["learned_300m_caps"]

    new_profiles = {}
    for d in DIAMETERS:
        d_str = str(d)
        r = d // 2
        conv_scale = max(0.18, conv_stats["decayed_ratios_vs_base300m_radius"][d_str])
        night_scale = max(0.15, night_stats["decayed_ratios_vs_base300m_radius"][d_str])
        infra_scale = max(0.25, (r / REF_RADIUS) ** 0.55)
        new_profiles[d_str] = {
            "diameter_m": d,
            "radius_m": r,
            "sigma_m": SIGMA_M,
            "infra_scale_vs_base": round(infra_scale, 3),
            "conv_decayed_scale_vs_base": round(conv_scale, 3),
            "night_decayed_scale_vs_base": round(night_scale, 3),
            "police_unit_bonus": round(min(8.0, 4.0 / infra_scale), 2),
            "cctv_unit_bonus": round(0.25 / infra_scale, 3),
            "bell_unit_bonus": round(1.3 / infra_scale, 2),
            "convenience_unit_bonus": round(min(1.8, 0.4 / conv_scale), 3),
            "night_thresholds": [
                max(1.0, round(6.5 * night_scale, 1)),
                max(2.0, round(12.0 * night_scale, 1)),
                max(3.5, round(20.0 * night_scale, 1)),
            ],
            "caps": caps,
        }

    weights["distance_decay_scaling"] = {
        "mode": "diameter_based",
        "method": "Gaussian kernel exp(-d^2 / (2 * sigma^2))",
        "sigma_meters": SIGMA_M,
        "night_business": night_stats,
        "convenience_store": conv_stats,
    }
    weights["diameter_profiles"] = new_profiles
    weights["radius_profiles"] = new_profiles
    WEIGHTS_JSON.write_text(json.dumps(weights, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(new_profiles, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
