from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from scipy.stats import spearmanr

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
PRED_CSV = DATA_DIR / "safety_region_predictions_2026.csv"
MOIS_JSON = DATA_DIR / "mois_safety_index_2025.json"
OUT_CSV = DATA_DIR / "safety_external_validation_2025.csv"
OUT_JSON = DATA_DIR / "safety_external_validation_2025.json"

SIDO_SHORT = {
    "서울특별시": "서울", "부산광역시": "부산", "대구광역시": "대구",
    "인천광역시": "인천", "광주광역시": "광주", "대전광역시": "대전",
    "울산광역시": "울산", "세종특별자치시": "세종", "경기도": "경기",
    "강원특별자치도": "강원", "충청북도": "충북", "충청남도": "충남",
    "전북특별자치도": "전북", "전라남도": "전남", "경상북도": "경북",
    "경상남도": "경남", "제주특별자치도": "제주",
}


def extract_grade_num(grade_str: str) -> int:
    m = re.search(r"(\d)등급", grade_str)
    return int(m.group(1)) if m else 3


def main() -> None:
    mois_rows = json.loads(MOIS_JSON.read_text(encoding="utf-8"))
    mois_by_key = {f"{r['sido']} {r['sigungu']}": r for r in mois_rows}

    with PRED_CSV.open(encoding="utf-8-sig", newline="") as f:
        preds = list(csv.DictReader(f))

    matched_rows = []
    for p in preds:
        parts = p["region_name_standard"].split()
        if len(parts) < 2:
            continue
        sido_s = SIDO_SHORT.get(parts[0], parts[0])
        sigungu = parts[1]
        key = f"{sido_s} {sigungu}"
        m = mois_by_key.get(key)
        if not m:
            continue
        our_grade = extract_grade_num(p["safety_grade"])
        our_score = float(p["calibrated_safety_score"])
        mois_crime = int(m["crime"])
        mois_life = int(m["life_safety"])
        matched_rows.append({
            "region_code": p["region_code"],
            "region_name_standard": p["region_name_standard"],
            "our_score_40_80": our_score,
            "our_grade": our_grade,
            "mois_2025_crime_grade": mois_crime,
            "mois_2025_life_safety_grade": mois_life,
            "grade_diff": abs(our_grade - mois_crime),
        })

    our_scores = [r["our_score_40_80"] for r in matched_rows]
    our_grades = [r["our_grade"] for r in matched_rows]
    mois_crimes = [r["mois_2025_crime_grade"] for r in matched_rows]

    # Higher our_score -> lower (better, 1=best) mois_crime_grade, so expect negative correlation
    rho_score, p_score = spearmanr(our_scores, mois_crimes)
    rho_grade, p_grade = spearmanr(our_grades, mois_crimes)
    exact_match = sum(1 for r in matched_rows if r["grade_diff"] == 0)
    within_1 = sum(1 for r in matched_rows if r["grade_diff"] <= 1)

    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(matched_rows[0].keys()))
        writer.writeheader()
        writer.writerows(matched_rows)

    summary = {
        "note": "행정안전부 2025년 지역안전지수(범죄·생활안전 분야)는 학습 정답값이 아닌 외부 검증용 지표로만 사용함",
        "matched_regions": len(matched_rows),
        "spearman_score_vs_mois_crime_grade": round(float(rho_score), 4),
        "spearman_score_pvalue": float(p_score),
        "spearman_grade_vs_mois_crime_grade": round(float(rho_grade), 4),
        "exact_grade_match_rate": round(exact_match / len(matched_rows), 4),
        "within_1_grade_match_rate": round(within_1 / len(matched_rows), 4),
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
