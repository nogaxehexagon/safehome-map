"""안심동네 안전도 Python FastAPI 서버 (카카오맵 + 전국 LOCALDATA 실측 cKDTree 연동).

실행 방법:
    uvicorn safety_api:app --reload --port 8000
브라우저에서 http://localhost:8000 또는 http://127.0.0.1:8000 접속
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
from scipy.spatial import cKDTree

from safety_scoring import Nearby300mFacilities, SafetyEvaluator

BASE_DIR = Path(__file__).resolve().parent
STATIC_INDEX = BASE_DIR / "static" / "index.html"
KAKAO_HTML = BASE_DIR / "static" / "kakao_map.html"
CENTERS_JSON = BASE_DIR / "data" / "safetyCenters_all.json"
NIGHT_COORDS_JSON = BASE_DIR / "data" / "localdata_night_coords.json"
CONV_COORDS_JSON = BASE_DIR / "data" / "localdata_conv_coords.json"


def load_env_file() -> None:
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def _latlng_to_m(lat: float, lng: float) -> tuple[float, float]:
    return lat * 111_320.0, lng * 111_320.0 * math.cos(math.radians(36.5))


def _build_tree(path: Path) -> tuple[cKDTree | None, np.ndarray | None]:
    if not path.exists():
        return None, None
    pts = json.loads(path.read_text(encoding="utf-8"))
    if not pts:
        return None, None
    arr = np.asarray(pts, dtype=float)
    xy = np.column_stack([arr[:, 0] * 111_320.0, arr[:, 1] * 111_320.0 * math.cos(math.radians(36.5))])
    return cKDTree(xy), xy


def _query_gaussian_decayed(
    tree: cKDTree | None,
    xy: np.ndarray | None,
    qx: float,
    qy: float,
    radius: int,
    sigma_m: float = 350.0,
) -> tuple[int | None, float | None]:
    if tree is None or xy is None:
        return None, None
    idx = tree.query_ball_point([qx, qy], radius)
    cnt = len(idx)
    if cnt == 0:
        return 0, 0.0
    d = np.linalg.norm(xy[idx] - np.array([qx, qy]), axis=1)
    weighted = float(np.sum(np.exp(-(d ** 2) / (2.0 * sigma_m ** 2))))
    return cnt, round(weighted, 1)


load_env_file()

app = FastAPI(title="안심동네 안전도 ML API", version="2.4.0")
evaluator = SafetyEvaluator()
NIGHT_TREE, NIGHT_XY = _build_tree(NIGHT_COORDS_JSON)
CONV_TREE, CONV_XY = _build_tree(CONV_COORDS_JSON)


class Nearby300mRequest(BaseModel):
    cctv_count_300m: int | None = None
    emergency_bell_count_300m: int | None = None
    police_facility_count_300m: int | None = None
    convenience_store_count_300m: int | None = None
    night_business_count_300m: int | None = None
    nearest_police_meters: int | None = None
    radius_meters: int = 300


class PropertyScoreRequest(BaseModel):
    region: str
    nearby_300m: Nearby300mRequest | None = None


@app.get("/", include_in_schema=False)
def serve_map_app():
    kakao_key = os.environ.get("KAKAO_JS_KEY", "").strip()
    if kakao_key and "여기에" not in kakao_key and KAKAO_HTML.exists():
        html = KAKAO_HTML.read_text(encoding="utf-8").replace("__KAKAO_JS_KEY__", kakao_key)
        return HTMLResponse(content=html)
    if STATIC_INDEX.exists():
        return FileResponse(STATIC_INDEX)
    return {"message": "안심동네 안전도 ML API가 실행 중입니다. /docs 에서 API를 확인하세요."}


@app.get("/api/safety/nearby-real")
def nearby_real_facilities(
    lat: float = Query(...),
    lng: float = Query(...),
    radius: int = Query(300, ge=100, le=2000),
):
    """전국 LOCALDATA 실측 좌표 cKDTree에서 반경 내 실제 개수와 Gaussian 거리감쇠(σ=350m) 가중 합계를 조회한다."""
    qx, qy = _latlng_to_m(lat, lng)
    night_cnt, night_w = _query_gaussian_decayed(NIGHT_TREE, NIGHT_XY, qx, qy, radius, sigma_m=350.0)
    conv_cnt, conv_w = _query_gaussian_decayed(CONV_TREE, CONV_XY, qx, qy, radius, sigma_m=350.0)
    return {
        "lat": lat,
        "lng": lng,
        "radius_meters": radius,
        "sigma_meters": 350.0,
        "night_business_count": night_cnt,
        "night_business_weighted": night_w,
        "convenience_store_count": conv_cnt,
        "convenience_store_weighted": conv_w,
    }


@app.get("/api/safety/dataset")
def get_dataset():
    return evaluator.dataset


@app.get("/api/safety/centers")
def get_centers():
    if CENTERS_JSON.exists():
        return json.loads(CENTERS_JSON.read_text(encoding="utf-8"))
    return {"count": 0, "centers": []}


@app.get("/api/safety/model-status")
def model_status():
    return {
        "schemaVersion": evaluator.dataset["schemaVersion"],
        "historicalYears": evaluator.dataset["historicalYears"],
        "predictionTargetYear": evaluator.dataset["predictionTargetYear"],
        "regionCount": evaluator.dataset["regionCount"],
        "modelMetadata": evaluator.dataset["modelMetadata"],
    }


@app.get("/api/safety/report")
def region_report(region: str = Query(..., description="시·군·구 이름 또는 5자리 지역코드")):
    matched = evaluator.find_region(region)
    if not matched:
        raise HTTPException(status_code=404, detail=f"해당 시·군·구 데이터를 찾을 수 없습니다: {region}")
    return {
        "regionCode": matched["regionCode"],
        "regionName": matched["regionName"],
        "standardRegionName": matched["standardRegionName"],
        "latest": matched["latest"],
        "prediction2026": matched["prediction2026"],
        "history": matched["history"],
    }


@app.post("/api/safety/property-score")
def property_score(req: PropertyScoreRequest):
    radius = req.nearby_300m.radius_meters if req.nearby_300m else 300
    nearby = (
        Nearby300mFacilities(
            cctv_count_300m=req.nearby_300m.cctv_count_300m,
            emergency_bell_count_300m=req.nearby_300m.emergency_bell_count_300m,
            police_facility_count_300m=req.nearby_300m.police_facility_count_300m,
            convenience_store_count_300m=req.nearby_300m.convenience_store_count_300m,
            night_business_count_300m=req.nearby_300m.night_business_count_300m,
            nearest_police_meters=req.nearby_300m.nearest_police_meters,
        )
        if req.nearby_300m is not None
        else None
    )
    try:
        return evaluator.evaluate_property(req.region, nearby)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
