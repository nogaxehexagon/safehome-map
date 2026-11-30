from __future__ import annotations

import csv
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_safety_model  # noqa: F401 - needed for unpickling model classes

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / 'data'
ENRICHED_CSV = DATA_DIR / 'safety_region_year_enriched.csv'
METRICS_JSON = DATA_DIR / 'safety_model_metrics.json'
PARAMS_JSON = DATA_DIR / 'safety_model_params.json'
OUT_PRED_CSV = DATA_DIR / 'safety_region_predictions_2026.csv'
OUT_RULES_JSON = DATA_DIR / 'safety_calibration_rules.json'

REGIONAL_MIN_SCORE = 40.0
REGIONAL_MAX_SCORE = 80.0


def num(value: str | None) -> float | None:
    if value is None:
        return None
    s = str(value).strip().replace(',', '')
    if not s:
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def predict_from_params(params: dict, X: np.ndarray) -> np.ndarray:
    medians = np.asarray(params['medians'], dtype=float)
    missing_cols = np.asarray(params['missing_cols'], dtype=int)
    means = np.asarray(params['means'], dtype=float)
    stds = np.asarray(params['stds'], dtype=float)
    coef = np.asarray(params['coefficients'], dtype=float)
    intercept = float(params['intercept'])

    nan_mask = np.isnan(X)
    X_imp = np.where(nan_mask, medians, X)
    X_full = np.hstack([X_imp, nan_mask[:, missing_cols].astype(float)]) if len(missing_cols) > 0 else X_imp
    Xs = (X_full - means) / stds
    return Xs @ coef + intercept


def percentile_lower_is_better(values: list[float], val: float) -> float:
    return sum(1 for v in values if v >= val) / len(values)


def percentile_higher_is_better(values: list[float], val: float) -> float:
    return sum(1 for v in values if v <= val) / len(values)


def safety_grade_1to5(score: float) -> str:
    """지역 점수(40~80) 또는 핀 최종 점수(0~100)에 대한 5등급 체계."""
    if score >= 72:
        return '1등급 (매우 안전)'
    if score >= 64:
        return '2등급 (안전)'
    if score >= 56:
        return '3등급 (보통)'
    if score >= 48:
        return '4등급 (주의)'
    return '5등급 (취약)'


def main() -> None:
    metrics = json.loads(METRICS_JSON.read_text(encoding='utf-8'))
    params = json.loads(PARAMS_JSON.read_text(encoding='utf-8')) if PARAMS_JSON.exists() else None
    recommended_model_name = metrics['deployment_recommendation']['model']

    with ENRICHED_CSV.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))

    latest_rows = [
        r for r in rows
        if int(r['year']) == 2025 and r['spatial_unit'] == 'sigungu' and r['join_status'] == 'matched'
    ]
    latest_rows.sort(key=lambda r: r['region_code'])

    # Merge 2025 features from 10y model-ready CSV if present
    ten_y_csv = DATA_DIR / 'safety_region_year_10y_model_ready.csv'
    if ten_y_csv.exists():
        with ten_y_csv.open(encoding='utf-8-sig', newline='') as f:
            ten_rows = {r['region_code']: r for r in csv.DictReader(f) if int(r['year']) == 2025 and r.get('region_code')}
        for r in latest_rows:
            tr = ten_rows.get(r['region_code'])
            if tr:
                for k in ('crime_rate_per_100k', 'serious_crime_rate_per_100k', 'violent_crime_rate_per_100k',
                          'theft_rate_per_100k', 'resident_population', 'convenience_store_count_lag1',
                          'bar_count_lag1', 'karaoke_count_lag1', 'entertainment_business_count_lag1',
                          'lodging_business_count_lag1', 'night_business_count_lag1',
                          'single_household_ratio', 'elderly_ratio', 'youth_ratio'):
                    if tr.get(k):
                        r[k] = tr[k]

    model_pkl = DATA_DIR / 'safety_model.pkl'
    if model_pkl.exists():
        class _Unpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module == '__main__' and hasattr(train_safety_model, name):
                    return getattr(train_safety_model, name)
                return super().find_class(module, name)
        with model_pkl.open('rb') as f:
            bundle = _Unpickler(f).load()
        model_obj = bundle['model']
        feature_names = bundle['feature_names']
        log_features = set(bundle['log_features'])
        X_list = []
        for r in latest_rows:
            feats = []
            for name in feature_names:
                v = num(r.get(name))
                if v is None:
                    feats.append(float('nan'))
                elif name in log_features:
                    feats.append(math.log1p(max(0.0, v)))
                else:
                    feats.append(v)
            X_list.append(feats)
        ml_preds = model_obj.predict(np.asarray(X_list, dtype=float))
    elif params is not None:
        feature_names = params['feature_names']
        log_features = set(params['log_features'])
        X_list = []
        for r in latest_rows:
            feats = []
            for name in feature_names:
                v = num(r.get(name))
                if v is None:
                    feats.append(float('nan'))
                elif name in log_features:
                    feats.append(math.log1p(max(0.0, v)))
                else:
                    feats.append(v)
            X_list.append(feats)
        ml_preds = predict_from_params(params, np.asarray(X_list, dtype=float))
    else:
        ml_preds = np.asarray([num(r['crime_rate_per_100k']) or 0.0 for r in latest_rows], dtype=float)

    baseline_rates = [num(r['crime_rate_per_100k']) for r in latest_rows]
    rec_rates: list[float] = []
    for i in range(len(latest_rows)):
        b_rate = baseline_rates[i] or 0.0
        m_rate = max(0.0, float(ml_preds[i]))
        rec_rates.append(b_rate if recommended_model_name == 'persistence_baseline' else m_rate)

    def valid_vals(key: str) -> list[float]:
        return [v for v in (num(r.get(key)) for r in latest_rows) if v is not None]

    police_totals: list[float | None] = []
    for r in latest_rows:
        parts = [num(r.get('police_station_count')), num(r.get('precinct_police_box_count')), num(r.get('security_center_count'))]
        valid_parts = [p for p in parts if p is not None]
        police_totals.append(sum(valid_parts) if valid_parts else None)

    dist_police = [v for v in police_totals if v is not None]
    dist_cctv = valid_vals('cctv_camera_count')
    dist_bell = valid_vals('emergency_bell_count_snapshot_2026')
    dist_conv = valid_vals('convenience_store_count_lag1')
    dist_night = valid_vals('night_business_count_lag1')

    FACILITY_SPECS = [
        ('police_facility_total', 14.0, dist_police),
        ('cctv_camera_count', 7.0, dist_cctv),
        ('emergency_bell_count_snapshot_2026', 4.0, dist_bell),
        ('convenience_store_count_lag1', 5.0, dist_conv),
    ]

    raw_0_100: list[float] = []
    perceived_scores: list[float] = []
    intermediate = []
    for i, r in enumerate(latest_rows):
        rec_rate = rec_rates[i]
        crime_rank = percentile_lower_is_better(rec_rates, rec_rate)
        crime_base = round(crime_rank * 70.0, 2)
        crime_risk = round((1.0 - crime_rank) * 100.0, 2)

        vals_map = {
            'police_facility_total': police_totals[i],
            'cctv_camera_count': num(r.get('cctv_camera_count')),
            'emergency_bell_count_snapshot_2026': num(r.get('emergency_bell_count_snapshot_2026')),
            'convenience_store_count_lag1': num(r.get('convenience_store_count_lag1')),
        }

        avail_weight = 0.0
        weighted_rank_sum = 0.0
        for key, w, dist in FACILITY_SPECS:
            val = vals_map[key]
            if val is not None and dist:
                rk = percentile_higher_is_better(dist, val)
                avail_weight += w
                weighted_rank_sum += rk * w

        facility_points = round((weighted_rank_sum / avail_weight) * 30.0, 2) if avail_weight > 0 else 0.0
        raw_score = crime_base + facility_points
        raw_0_100.append(raw_score)

        # 위치 기반 체감안전 참고지수 (0~100): 가시적 방범 인프라(CCTV·비상벨·치안시설·편의점) + 야간상권 밀도 분리 반영
        night_val = num(r.get('night_business_count_lag1'))
        night_calm_rank = percentile_lower_is_better(dist_night, night_val) if (night_val is not None and dist_night) else 0.5
        perceived = round((facility_points / 30.0) * 65.0 + night_calm_rank * 35.0, 1) if avail_weight > 0 else round(50.0, 1)
        perceived_scores.append(perceived)

        intermediate.append((crime_base, crime_risk, facility_points, raw_score, perceived))

    # 지역별 점수 범위: 최소 40점 ~ 최대 80점으로 정규화 (핀 300m 보정 여지 확보)
    min_raw = min(raw_0_100)
    max_raw = max(raw_0_100)
    span = max(1e-6, max_raw - min_raw)

    out_rows = []
    for i, r in enumerate(latest_rows):
        crime_base, crime_risk, facility_points, raw_score, perceived = intermediate[i]
        scaled_40_80 = round(REGIONAL_MIN_SCORE + ((raw_score - min_raw) / span) * (REGIONAL_MAX_SCORE - REGIONAL_MIN_SCORE), 1)
        scaled_40_80 = max(REGIONAL_MIN_SCORE, min(REGIONAL_MAX_SCORE, scaled_40_80))
        out_rows.append({
            'region_code': r['region_code'][:5],
            'region_name_standard': r['region_name_standard'],
            'base_year': 2025,
            'target_year': 2026,
            'recommended_model': recommended_model_name,
            'baseline_predicted_crime_rate_per_100k': round(baseline_rates[i] or 0.0, 4),
            'ml_predicted_crime_rate_per_100k': round(max(0.0, float(ml_preds[i])), 4),
            'recommended_predicted_crime_rate_per_100k': round(rec_rates[i], 4),
            'crime_risk_percentile_score': crime_risk,
            'crime_base_points_70': crime_base,
            'facility_aux_points_30': facility_points,
            'raw_score_0_100': round(raw_score, 2),
            'calibrated_safety_score': scaled_40_80,
            'safety_grade': safety_grade_1to5(scaled_40_80),
            'perceived_safety_reference_score': perceived,
            'convenience_store_count_lag1': r.get('convenience_store_count_lag1', ''),
            'night_business_count_lag1': r.get('night_business_count_lag1', ''),
        })

    with OUT_PRED_CSV.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    rules_doc = {
        'schemaVersion': 2,
        'baseYear': 2025,
        'targetPredictionYear': 2026,
        'recommendedModel': recommended_model_name,
        'researchMlModel': metrics['selected_model'],
        'regionalScoreRange': {'min': REGIONAL_MIN_SCORE, 'max': REGIONAL_MAX_SCORE},
        'layerSeparation': {
            'regionalLayer': '구/시·군 평균 점수: 최소 40점 ~ 최대 80점 범위로 정규화',
            'pinLocationLayer': '지도 핀 이동/클릭 위치 반경 300m 시설·야간상권 기반 ±20점 보정 (최종 0~100점 산출)',
        },
        'calibration': {
            'regionalMinScore': REGIONAL_MIN_SCORE,
            'regionalMaxScore': REGIONAL_MAX_SCORE,
            'rawMinScore': round(min_raw, 4),
            'rawMaxScore': round(max_raw, 4),
            'gradeThresholds': {
                '1등급 (매우 안전)': '>=72',
                '2등급 (안전)': '64~71.9',
                '3등급 (보통)': '56~63.9',
                '4등급 (주의)': '48~55.9',
                '5등급 (취약)': '<48',
            },
            'perceivedSafetyNote': '체감안전 참고지수는 가시적 방범 인프라와 야간상권 밀도를 분리 반영한 참고값이며, 행정안전부 지역안전지수·체감안전도는 외부 검증 전용으로 유지합니다.',
        },
        'regionCount': len(out_rows),
    }
    OUT_RULES_JSON.write_text(json.dumps(rules_doc, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"Wrote {len(out_rows)} predictions (range {REGIONAL_MIN_SCORE}~{REGIONAL_MAX_SCORE}) to {OUT_PRED_CSV.name}")


if __name__ == '__main__':
    main()
