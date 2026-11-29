"""안심동네 안전도 ML 전체 파이프라인 실행 스크립트 (VS Code / Colab 공용).

실행:
    python run_pipeline.py
"""

from __future__ import annotations

import json
from pathlib import Path

from safety_scoring import Nearby300mFacilities, SafetyEvaluator
from scripts.build_safety_app_data import main as build_app_data
from scripts.predict_and_calibrate import main as predict_and_calibrate
from scripts.train_safety_model import main as train_model
from scripts.update_population_2021_end import main as update_population


def main() -> None:
    print("1. 2021년 연말 인구 보정 및 2020년 인구 참조 테이블 생성...")
    update_population()

    print("\n2. 시간순 롤링 교차검증 및 ML 모델 학습...")
    train_model()

    print("\n3. 2026년 예측 범죄율 및 0~100 안전점수 보정...")
    predict_and_calibrate()

    print("\n4. 앱/API 연동용 safetyDataset.json 생성...")
    build_app_data()

    print("\n5. 2계층 매물 안전도 평가 테스트 (예: 서울 강남구)...")
    evaluator = SafetyEvaluator(Path(__file__).resolve().parent / "data" / "safetyDataset.json")
    sample = evaluator.evaluate_property(
        "강남구",
        Nearby300mFacilities(
            cctv_count_300m=18,
            emergency_bell_count_300m=2,
            police_facility_count_300m=1,
            convenience_store_count_300m=4,
            night_business_count_300m=6,
        ),
    )
    print(json.dumps(sample, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
