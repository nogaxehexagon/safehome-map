"""안심동네 2계층 안전도 평가 모듈 (순수 Python).

계층 1 (구/시·군 평균 점수 계층): 시·군·구 단위 예측 범죄율 + 지역 시설 보조지표 (최소 40점 ~ 최대 80점)
계층 2 (핀 위치 반경 300m 보정 계층): 지도 핀 이동/클릭 위치 반경 300m 시설 접근성 별도 보정 (±20점 한도, 최종 0~100점)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


def grade_from_score(score: float) -> str:
    if score >= 72:
        return "1등급 (매우 안전)"
    if score >= 64:
        return "2등급 (안전)"
    if score >= 56:
        return "3등급 (보통)"
    if score >= 48:
        return "4등급 (주의)"
    return "5등급 (취약)"


def haversine_meters(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    earth_radius = 6_371_000.0
    d_lat = math.radians(lat2 - lat1)
    d_lng = math.radians(lng2 - lng1)
    a = (
        math.sin(d_lat / 2) ** 2
        + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(d_lng / 2) ** 2
    )
    return 2 * earth_radius * math.atan2(math.sqrt(a), math.sqrt(1 - a))


@dataclass
class Nearby300mFacilities:
    cctv_count_300m: int | None = None
    emergency_bell_count_300m: int | None = None
    police_facility_count_300m: int | None = None
    convenience_store_count_300m: int | None = None
    night_business_count_300m: int | None = None
    nearest_police_meters: int | None = None


def apply_property_300m_adjustment(regional_score: float, nearby: Nearby300mFacilities, radius_meters: int = 300) -> dict[str, Any]:
    """구 평균 점수(40~80점)에 핀 위치 300m 반경 시설 보정(±20점)을 적용해 위치 점수와 체감안전지수를 산출한다."""
    scale = max(0.5, radius_meters / 300.0)
    breakdown: list[dict[str, Any]] = []
    delta = 0.0

    if nearby.police_facility_count_300m is not None and nearby.police_facility_count_300m > 0:
        d = min(8.0, round(nearby.police_facility_count_300m * (4.0 / scale), 1))
        delta += d
        breakdown.append({"label": "300m 내 치안시설", "delta": d, "note": f"{nearby.police_facility_count_300m}개소 확인"})

    if nearby.cctv_count_300m is not None and nearby.cctv_count_300m > 0:
        d = min(5.1, round(nearby.cctv_count_300m * (0.25 / scale), 1))
        delta += d
        breakdown.append({"label": "300m 내 CCTV", "delta": d, "note": f"{nearby.cctv_count_300m}대 확인"})

    if nearby.emergency_bell_count_300m is not None and nearby.emergency_bell_count_300m > 0:
        d = min(5.1, round(nearby.emergency_bell_count_300m * (1.3 / scale), 1))
        delta += d
        breakdown.append({"label": "300m 내 비상벨", "delta": d, "note": f"{nearby.emergency_bell_count_300m}개소 확인"})

    if nearby.convenience_store_count_300m is not None and nearby.convenience_store_count_300m > 0:
        d = min(1.8, round(nearby.convenience_store_count_300m * (0.4 / scale), 1))
        delta += d
        breakdown.append({"label": "300m 내 편의점 접근성", "delta": d, "note": f"{nearby.convenience_store_count_300m}개소 (야간상권과 분리)"})

    if nearby.night_business_count_300m is not None and nearby.night_business_count_300m >= round(8 * scale):
        d = -11.4 if nearby.night_business_count_300m >= round(25 * scale) else (-7.2 if nearby.night_business_count_300m >= round(15 * scale) else -3.6)
        delta += d
        breakdown.append({"label": "300m 내 야간 상권 밀도", "delta": d, "note": f"{nearby.night_business_count_300m}개소 (주점·유흥·숙박)"})

    clamped_delta = round(max(-20.0, min(20.0, delta)), 1)
    final_score = round(max(0.0, min(100.0, regional_score + clamped_delta)), 1)

    # 핀 위치 기준 체감안전 참고지수 (0~100)
    perceived_base = 55.0
    perceived_delta = clamped_delta * 1.4
    pin_perceived = round(max(0.0, min(100.0, perceived_base + perceived_delta)), 1)

    return {
        "regional_score": round(regional_score, 1),
        "regional_grade": grade_from_score(regional_score),
        "micro_adjustment_300m": clamped_delta,
        "final_property_score": final_score,
        "final_property_grade": grade_from_score(final_score),
        "pin_perceived_safety_score": pin_perceived,
        "separated_indicators": {
            "convenience_accessibility_300m": nearby.convenience_store_count_300m,
            "night_business_density_300m": nearby.night_business_count_300m,
        },
        "adjustment_breakdown": breakdown,
    }


class SafetyEvaluator:
    def __init__(self, dataset_path: str | Path | None = None):
        if dataset_path is None:
            dataset_path = Path(__file__).resolve().parent / "data" / "safetyDataset.json"
        self.dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
        self.regions: list[dict[str, Any]] = self.dataset["regions"]

    def find_region(self, query: str) -> dict[str, Any] | None:
        q = query.strip().replace(" ", "")
        if not q:
            return None
        for region in self.regions:
            if (
                region["regionCode"] == q
                or region["regionName"].replace(" ", "") == q
                or q in region["standardRegionName"].replace(" ", "")
            ):
                return region
        return None

    def evaluate_property(self, region_query: str, nearby: Nearby300mFacilities | None = None) -> dict[str, Any]:
        region = self.find_region(region_query)
        if not region or not region.get("prediction2026"):
            raise ValueError(f"지역을 찾을 수 없습니다: {region_query}")

        pred = region["prediction2026"]
        regional_score = float(pred["calibratedSafetyScore"])
        two_layer = apply_property_300m_adjustment(regional_score, nearby or Nearby300mFacilities())

        return {
            "regionCode": region["regionCode"],
            "standardRegionName": region["standardRegionName"],
            "prediction2026": pred,
            "twoLayerScore": two_layer,
            "nearbyInput": asdict(nearby) if nearby else None,
        }
