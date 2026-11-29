"""안심동네 안전도 Python FastAPI 서버 (카카오맵 자동 연동 + Leaflet 폴백).

실행 방법:
    uvicorn safety_api:app --reload --port 8000
브라우저에서 http://localhost:8000 또는 http://127.0.0.1:8000 접속
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from safety_scoring import Nearby300mFacilities, SafetyEvaluator

BASE_DIR = Path(__file__).resolve().parent
STATIC_INDEX = BASE_DIR / "static" / "index.html"
KAKAO_HTML = BASE_DIR / "static" / "kakao_map.html"
CENTERS_JSON = BASE_DIR / "data" / "safetyCenters_all.json"
EXT_VAL_JSON = BASE_DIR / "data" / "safety_external_validation_2025.csv"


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


load_env_file()

app = FastAPI(title="안심동네 안전도 ML API", version="2.2.0")
evaluator = SafetyEvaluator()


class Nearby300mRequest(BaseModel):
    cctv_count_300m: int | None = None
    emergency_bell_count_300m: int | None = None
    police_facility_count_300m: int | None = None
    convenience_store_count_300m: int | None = None
    night_business_count_300m: int | None = None
    nearest_police_meters: int | None = None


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
    nearby = (
        Nearby300mFacilities(**req.nearby_300m.model_dump())
        if req.nearby_300m is not None
        else None
    )
    try:
        return evaluator.evaluate_property(req.region, nearby)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
