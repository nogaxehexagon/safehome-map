from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
SOURCE = DATA_DIR / "safety_region_year_enriched.csv"
PRED_CSV = DATA_DIR / "safety_region_predictions_2026.csv"
RULES_JSON = DATA_DIR / "safety_calibration_rules.json"
METRICS_JSON = DATA_DIR / "safety_model_metrics.json"
OUTPUT = DATA_DIR / "safetyDataset.json"

NUMERIC_FIELDS = (
    "resident_population",
    "crime_total_count",
    "serious_crime_count",
    "violent_crime_count",
    "theft_count",
    "crime_rate_per_100k",
    "serious_crime_rate_per_100k",
    "violent_crime_rate_per_100k",
    "theft_rate_per_100k",
    "business_total_count_lag1",
    "convenience_store_count_lag1",
    "bar_count_lag1",
    "karaoke_count_lag1",
    "entertainment_business_count_lag1",
    "lodging_business_count_lag1",
    "night_business_count_lag1",
    "cctv_camera_count",
    "emergency_bell_count_snapshot_2026",
    "police_station_count",
    "precinct_police_box_count",
    "security_center_count",
)


def number(value: str | None):
    value = (value or "").strip()
    if not value:
        return None
    parsed = float(value.replace(",", ""))
    return int(parsed) if parsed.is_integer() else round(parsed, 6)


def project(row: dict[str, str]) -> dict:
    return {
        "regionCode": row["region_code"][:5],
        "regionName": row["region_name_source"],
        "standardRegionName": row["region_name_standard"],
        "year": int(row["year"]),
        "sourcePopulationReference": row["population_reference"],
        **{
            key: number(row.get(key))
            for key in NUMERIC_FIELDS
        },
    }


def main() -> None:
    with SOURCE.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    pred_by_code: dict[str, dict] = {}
    if PRED_CSV.exists():
        with PRED_CSV.open(encoding="utf-8-sig", newline="") as handle:
            for pr in csv.DictReader(handle):
                pred_by_code[pr["region_code"]] = {
                    "targetYear": int(pr["target_year"]),
                    "recommendedModel": pr["recommended_model"],
                    "baselinePredictedCrimeRatePer100k": number(pr["baseline_predicted_crime_rate_per_100k"]),
                    "mlPredictedCrimeRatePer100k": number(pr["ml_predicted_crime_rate_per_100k"]),
                    "recommendedPredictedCrimeRatePer100k": number(pr["recommended_predicted_crime_rate_per_100k"]),
                    "crimeRiskPercentileScore": number(pr["crime_risk_percentile_score"]),
                    "crimeBasePoints70": number(pr["crime_base_points_70"]),
                    "facilityAuxPoints30": number(pr["facility_aux_points_30"]),
                    "calibratedSafetyScore": number(pr["calibrated_safety_score"]),
                    "safetyGrade": pr["safety_grade"],
                    "perceivedSafetyReferenceScore": number(pr.get("perceived_safety_reference_score")),
                }

    rules = json.loads(RULES_JSON.read_text(encoding="utf-8")) if RULES_JSON.exists() else {}
    metrics = json.loads(METRICS_JSON.read_text(encoding="utf-8")) if METRICS_JSON.exists() else {}
    mois_by_code = {}
    ext_csv = DATA_DIR / "safety_external_validation_2025.csv"
    if ext_csv.exists():
        with ext_csv.open(encoding="utf-8-sig", newline="") as handle:
            for er in csv.DictReader(handle):
                mois_by_code[er["region_code"][:5]] = {
                    "crimeGrade": int(er["mois_2025_crime_grade"]),
                    "lifeSafetyGrade": int(er["mois_2025_life_safety_grade"]),
                }

    history: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["spatial_unit"] == "sigungu" and row["join_status"] == "matched":
            history[row["region_code"][:5]].append(project(row))

    regions = []
    for code, records in sorted(history.items()):
        records.sort(key=lambda item: item["year"])
        latest = records[-1]
        regions.append({
            "regionCode": code,
            "regionName": latest["regionName"],
            "standardRegionName": latest["standardRegionName"],
            "latestYear": latest["year"],
            "latest": latest,
            "prediction2026": pred_by_code.get(code),
            "mois2025": mois_by_code.get(code),
            "history": records,
        })

    payload = {
        "schemaVersion": 2,
        "source": "사용자 업로드 데이터셋 / safety_region_year_enriched.csv (2021-12-31 인구 보정 및 40~80 지역점수 반영)",
        "historicalYears": [2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025],
        "latestSnapshotYear": 2025,
        "predictionTargetYear": 2026,
        "currentFacilitySnapshot": "2026",
        "modelMetadata": {
            "recommendedModel": metrics.get("deployment_recommendation", {}).get("model", "persistence_baseline"),
            "researchMlModel": metrics.get("selected_model", "ElasticNet_alpha_0.5_l1_0.7"),
            "candidatesEvaluated": metrics.get("validation", {}).get("candidates_evaluated", 65),
            "baselineMae": metrics.get("baseline_persistence", {}).get("overall", {}).get("mae"),
            "baselineRmse": metrics.get("baseline_persistence", {}).get("overall", {}).get("rmse"),
            "researchMlMae": metrics.get("selected_model_result", {}).get("overall", {}).get("mae"),
            "rankedModelsTop5": metrics.get("ranked_models", [])[:5],
            "bestPerFamily": [
                next(r for r in metrics.get("ranked_models", []) if r["name"].startswith(pref))
                for pref in ("GradBoost_", "HuberRobust_", "ElasticNet_", "Ridge_", "PCA_", "KNN_", "BaggedTrees_")
                if any(r["name"].startswith(pref) for r in metrics.get("ranked_models", []))
            ],
            "calibration": rules.get("calibration"),
            "layerSeparation": rules.get("layerSeparation"),
        },
        "regionCount": len(regions),
        "regions": regions,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {OUTPUT} ({len(regions)} regions, schemaVersion=2)")


if __name__ == "__main__":
    main()
