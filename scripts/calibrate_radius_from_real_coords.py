"""실제 전국 LOCALDATA 좌표(야간상권 92,237건 · 편의점 31,153건)에 cKDTree + 가우시안 거리 감쇠(σ=350m)를 적용해
150m / 300m / 500m / 1000m 반경별 실효 밀도 증가율과 차등 가중치를 학습하는 스크립트.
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

RADII = (150, 300, 500, 1000)
SIGMA_M = 350.0


def to_meters_xy(coords: list[list[float]]) -> np.ndarray:
    arr = np.asarray(coords, dtype=float)
    m_per_lat = 111_320.0
    m_per_lon = 111_320.0 * math.cos(math.radians(36.5))
    return np.column_stack([arr[:, 0] * m_per_lat, arr[:, 1] * m_per_lon])


def measure_decayed_scaling(xy: np.ndarray, sample_xy: np.ndarray) -> dict:
    tree = cKDTree(xy)
    eff_counts = {r: [] for r in RADII}
    for pt in sample_xy:
        idx_1000 = tree.query_ball_point(pt, 1000.0)
        if not idx_1000:
            for r in RADII:
                eff_counts[r].append(0.0)
            continue
        pts = xy[idx_1000]
        dists = np.sqrt(((pts - pt) ** 2).sum(axis=1))
        w = np.exp(-(dists ** 2) / (2.0 * SIGMA_M ** 2))
        for r in RADII:
            eff_counts[r].append(float(w[dists <= r].sum()))

    arrs = {r: np.asarray(eff_counts[r], dtype=float) for r in RADII}
    valid = arrs[300] >= 0.5
    ratios = {r: float(np.mean(arrs[r][valid]) / np.mean(arrs[300][valid])) for r in RADII}
    return {
        "sigma_meters": SIGMA_M,
        "mean_decayed_counts": {str(r): round(float(np.mean(arrs[r][valid])), 2) for r in RADII},
        "decayed_ratios_vs_300m": {str(r): round(ratios[r], 3) for r in RADII},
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
    for r in RADII:
        r_str = str(r)
        conv_scale = conv_stats["decayed_ratios_vs_300m"][r_str]
        night_scale = night_stats["decayed_ratios_vs_300m"][r_str]
        infra_scale = (r / 300.0) ** 0.55
        new_profiles[r_str] = {
            "radius_m": r,
            "sigma_m": SIGMA_M,
            "infra_scale_vs_300m": round(infra_scale, 3),
            "conv_decayed_scale_vs_300m": conv_scale,
            "night_decayed_scale_vs_300m": night_scale,
            "police_unit_bonus": round(4.0 / infra_scale, 2),
            "cctv_unit_bonus": round(0.25 / infra_scale, 3),
            "bell_unit_bonus": round(1.3 / infra_scale, 2),
            "convenience_unit_bonus": round(0.4 / conv_scale, 3),
            "night_thresholds": [
                max(2, round(6.5 * night_scale, 1)),
                max(4, round(12.0 * night_scale, 1)),
                max(6, round(20.0 * night_scale, 1)),
            ],
            "caps": caps,
        }

    weights["distance_decay_scaling"] = {
        "method": "Gaussian kernel exp(-d^2 / (2 * sigma^2))",
        "sigma_meters": SIGMA_M,
        "night_business": night_stats,
        "convenience_store": conv_stats,
    }
    weights["radius_profiles"] = new_profiles
    WEIGHTS_JSON.write_text(json.dumps(weights, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(weights["distance_decay_scaling"], ensure_ascii=False, indent=2))
    print("1000m night thresholds (decayed):", new_profiles["1000"]["night_thresholds"])


if __name__ == "__main__":
    main()
