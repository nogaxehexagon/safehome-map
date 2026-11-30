"""10년 치(2016~2025) 시·군·구 범죄·인구·인구구조(1인가구·청년·고령)·영업이력 통합 데이터셋 생성."""

from __future__ import annotations

import csv
import io
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
EXTRA_DIR = BASE_DIR / "extra_years"
UPLOADED_DIR = BASE_DIR.parent / "user_uploaded_files" / "ttl=63d" / "user_uploaded"

SIDO_NORMALIZE = {
    "서울": "서울특별시", "서울시": "서울특별시", "서울특별시": "서울특별시",
    "부산": "부산광역시", "부산시": "부산광역시", "부산광역시": "부산광역시",
    "대구": "대구광역시", "대구시": "대구광역시", "대구광역시": "대구광역시",
    "인천": "인천광역시", "인천시": "인천광역시", "인천광역시": "인천광역시",
    "광주": "광주광역시", "광주시": "광주광역시", "광주광역시": "광주광역시",
    "대전": "대전광역시", "대전시": "대전광역시", "대전광역시": "대전광역시",
    "울산": "울산광역시", "울산시": "울산광역시", "울산광역시": "울산광역시",
    "세종": "세종특별자치시", "세종시": "세종특별자치시", "세종특별자치시": "세종특별자치시",
    "경기": "경기도", "경기도": "경기도",
    "강원": "강원특별자치도", "강원도": "강원특별자치도", "강원특별자치도": "강원특별자치도",
    "충북": "충청북도", "충청북도": "충청북도",
    "충남": "충청남도", "충청남도": "충청남도",
    "전북": "전북특별자치도", "전라북도": "전북특별자치도", "전북특별자치도": "전북특별자치도",
    "전남": "전라남도", "전라남도": "전라남도",
    "경북": "경상북도", "경상북도": "경상북도",
    "경남": "경상남도", "경상남도": "경상남도",
    "제주": "제주특별자치도", "제주도": "제주특별자치도", "제주특별자치도": "제주특별자치도",
}

METRO_SIDOS = {
    "서울특별시", "부산광역시", "대구광역시", "인천광역시",
    "광주광역시", "대전광역시", "울산광역시", "세종특별자치시",
}


def read_csv_auto(path: Path, **kwargs) -> pd.DataFrame:
    for enc in ("cp949", "utf-8-sig", "euc-kr", "utf-8"):
        try:
            return pd.read_csv(path, encoding=enc, **kwargs)
        except Exception:
            continue
    raise ValueError(f"Cannot read CSV: {path}")


def canonical_key(sido: str, sigungu: str | None = None) -> str:
    s = SIDO_NORMALIZE.get(sido.strip(), sido.strip())
    if not sigungu or sigungu.strip() in ("", "소계", s):
        return s
    g = sigungu.strip()
    # Special fix: 군위군 moved from 경북 to 대구 in 2023 -> unify under 대구광역시 군위군 or keep consistent
    if g == "군위군":
        return "대구광역시 군위군"
    # Fix 부산 진구 -> 부산진구
    if s == "부산광역시" and g == "진구":
        g = "부산진구"
    # Fix 인천 남구 -> 미추홀구 (renamed in 2018)
    if s == "인천광역시" and g == "남구":
        g = "미추홀구"
    # Add 시/군 suffix if missing in 2016~2022 crime columns (e.g. 경기 고양 -> 경기도 고양시)
    if s not in METRO_SIDOS and not g.endswith(("시", "군", "구")):
        if g in {
            "연천", "가평", "양평", "홍천", "횡성", "영월", "평창", "정선", "철원", "화천", "양구", "인제", "고성", "양양",
            "보은", "옥천", "영동", "증평", "진천", "괴산", "음성", "단양", "금산", "부여", "서천", "청양", "예산", "태안", "홍성",
            "완주", "고창", "부안", "임실", "순창", "진안", "무주", "장수", "담양", "곡성", "구례", "고흥", "보성", "화순",
            "장흥", "강진", "해남", "영암", "무안", "함평", "영광", "장성", "완도", "진도", "신안",
            "의성", "청송", "영양", "영덕", "청도", "고령", "성주", "칠곡", "예천", "봉화", "울진", "울릉",
            "함안", "거창", "창녕", "하동", "합천", "남해", "함양", "산청", "의령", "기장", "달성", "강화", "옹진", "울주",
        }:
            g = g + "군"
        else:
            g = g + "시"
    return f"{s} {g}"


def parse_crime_col_to_key(col: str) -> str | None:
    col = col.strip()
    if col.startswith("외국") or col in ("범죄대분류", "범죄중분류", "기타도시", "도시이외"):
        return None
    if col in SIDO_NORMALIZE:
        return SIDO_NORMALIZE[col]
    # e.g. "서울종로구", "경기도고양시", "서울 종로구", "경기 고양"
    if " " in col:
        parts = col.split(None, 1)
        return canonical_key(parts[0], parts[1])
    for prefix in sorted(SIDO_NORMALIZE.keys(), key=len, reverse=True):
        if col.startswith(prefix):
            rest = col[len(prefix):]
            return canonical_key(prefix, rest)
    return None


def load_10y_crime() -> pd.DataFrame:
    files = {
        2016: EXTRA_DIR / "[범죄통계] 2016년 범죄발생지..csv",
        2017: EXTRA_DIR / "경찰청_범죄발생지(2017)..csv",
        2018: EXTRA_DIR / "경찰청_범죄 발생 지역별 통계_20181231.csv",
        2019: EXTRA_DIR / "경찰청_범죄 발생 지역별 통계_20191231.csv",
        2020: EXTRA_DIR / "경찰청_범죄 발생 지역별 통계_20201231 (1).csv",
        2021: EXTRA_DIR / "경찰청_범죄 발생 지역별 통계_20211231.csv",
        2022: EXTRA_DIR / "경찰청_범죄 발생 지역별 통계_20221231.csv",
        2023: EXTRA_DIR / "경찰청_범죄 발생 지역별 통계_20231231.csv",
        2024: EXTRA_DIR / "경찰청_범죄 발생 지역별 통계_20241231.csv",
        2025: EXTRA_DIR / "경찰청_범죄 발생 지역별 통계_20251231.csv",
    }
    records = []
    for yr, path in files.items():
        df = read_csv_auto(path)
        cat_col = df.columns[0]
        region_cols = [c for c in df.columns[2:] if parse_crime_col_to_key(c) is not None]
        # Aggregate per region_key
        sido_agg = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])  # total, serious, violent, theft
        for col in region_cols:
            key = parse_crime_col_to_key(col)
            vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
            total = float(vals.sum())
            serious = float(vals[df[cat_col].astype(str).str.contains("강력", na=False)].sum())
            violent = float(vals[df[cat_col].astype(str).str.contains("폭력", na=False)].sum())
            theft = float(vals[df[cat_col].astype(str).str.contains("절도", na=False)].sum())
            records.append({
                "region_key": key,
                "year": yr,
                "spatial_unit": "sido" if key in METRO_SIDOS else "sigungu",
                "crime_total_count": total,
                "serious_crime_count": serious,
                "violent_crime_count": violent,
                "theft_count": theft,
            })
            # Also aggregate 2023~2025 metro sigungu up to metro sido so 2022->2023 continuity holds!
            if yr >= 2023:
                sido_part = key.split()[0]
                if sido_part in METRO_SIDOS and sido_part != "세종특별자치시" and key != sido_part:
                    sido_agg[sido_part][0] += total
                    sido_agg[sido_part][1] += serious
                    sido_agg[sido_part][2] += violent
                    sido_agg[sido_part][3] += theft
        for skey, (tot, ser, vio, thf) in sido_agg.items():
            records.append({
                "region_key": skey,
                "year": yr,
                "spatial_unit": "sido",
                "crime_total_count": tot,
                "serious_crime_count": ser,
                "violent_crime_count": vio,
                "theft_count": thf,
            })
    out = pd.DataFrame(records).drop_duplicates(subset=["region_key", "year"], keep="first")
    return out


def parse_kospi_region_hierarchy(df: pd.DataFrame, region_col: str) -> list[str | None]:
    """KOSIS 시도->시군구 순서 테이블에서 각 행의 canonical region_key를 매핑한다."""
    sido_names = set(SIDO_NORMALIZE.keys()) | {"전남광주통합특별시"}
    cur_sido = None
    keys = []
    # Note: in KOSIS tables, 강원도/충북/... sit after 광역시들
    # Let's detect 시도 changes accurately
    for raw in df[region_col].astype(str):
        name = raw.strip()
        if name == "전국":
            keys.append(None)
            cur_sido = None
        elif name == "전남광주통합특별시":
            keys.append(None)
            cur_sido = "광주광역시"
        elif name in SIDO_NORMALIZE:
            cur_sido = SIDO_NORMALIZE[name]
            keys.append(cur_sido)
        else:
            if cur_sido is None:
                keys.append(None)
            else:
                # Special handling: when 전남광주통합특별시 is active, after 광산구 comes 전라남도 시군구 (목포시)
                if cur_sido == "광주광역시" and name == "목포시":
                    cur_sido = "전라남도"
                # Handle 제주시/서귀포시 after 제주특별자치도
                keys.append(canonical_key(cur_sido, name))
    return keys


def load_demographics_and_pop() -> pd.DataFrame:
    # 1. 고령인구비율 & 전체인구 (101_DT_1YL20631)
    df_e = read_csv_auto(EXTRA_DIR / "101_DT_1YL20631_20261130201644.csv")
    e_sub = df_e[df_e["항목"].astype(str).str.contains("고령인구비율")].copy()
    e_sub["region_key"] = parse_kospi_region_hierarchy(e_sub, "행정구역별")
    p_sub = df_e[df_e["항목"].astype(str).str.contains("전체인구")].copy()
    p_sub["region_key"] = parse_kospi_region_hierarchy(p_sub, "행정구역별")

    elder_map = {}  # (region_key, year) -> ratio
    pop_kosis_map = {}  # (region_key, year) -> pop
    for yr in range(2017, 2026):
        col = f"{yr}.12 월"
        if col in e_sub.columns:
            for rk, val in zip(e_sub["region_key"], pd.to_numeric(e_sub[col], errors="coerce")):
                if rk and pd.notna(val):
                    elder_map[(rk, yr)] = float(val)
        if col in p_sub.columns:
            for rk, val in zip(p_sub["region_key"], pd.to_numeric(p_sub[col], errors="coerce")):
                if rk and pd.notna(val):
                    pop_kosis_map[(rk, yr)] = float(val)
    # 2016 elderly ratio: use 2017.01 월 (1 month after 2016-12-31)
    if "2017.01 월" in e_sub.columns:
        for rk, val in zip(e_sub["region_key"], pd.to_numeric(e_sub["2017.01 월"], errors="coerce")):
            if rk and pd.notna(val):
                elder_map[(rk, 2016)] = float(val)

    # 2. 청년인구비율(19~39세) & 전체인구 (101_DT_1YL20643)
    df_y = read_csv_auto(EXTRA_DIR / "101_DT_1YL20643_20261130201809.csv")
    y_sub = df_y[df_y["청년인구비율 지표"].astype(str) == "청년인구비율(19~39세)"].copy()
    y_sub["region_key"] = parse_kospi_region_hierarchy(y_sub, "행정구역별")
    yp_sub = df_y[df_y["청년인구비율 지표"].astype(str) == "전체인구"].copy()
    yp_sub["region_key"] = parse_kospi_region_hierarchy(yp_sub, "행정구역별")

    youth_map = {}
    for yr in range(2016, 2026):
        col = f"{yr} 년"
        if col in y_sub.columns:
            for rk, val in zip(y_sub["region_key"], pd.to_numeric(y_sub[col], errors="coerce")):
                if rk and pd.notna(val):
                    youth_map[(rk, yr)] = float(val)
        if col in yp_sub.columns:
            for rk, val in zip(yp_sub["region_key"], pd.to_numeric(yp_sub[col], errors="coerce")):
                if rk and pd.notna(val) and (rk, yr) not in pop_kosis_map:
                    pop_kosis_map[(rk, yr)] = float(val)

    # 3. 1인가구비율 (2016~2025)
    df_s = read_csv_auto(EXTRA_DIR / "1인가구비율_시도_시_군_구__20261130201718.csv")
    single_map = {}
    for _, row in df_s.iloc[1:].iterrows():
        l1 = str(row["행정구역별(1)"]).strip()
        l2 = str(row["행정구역별(2)"]).strip()
        l3 = str(row["행정구역별(3)"]).strip()
        if l1 in ("전국", "행정구역별(1)"):
            continue
        if l1 == "전남광주통합특별시":
            if l2 == "소계":
                continue
            rk = canonical_key(l2, None if l3 == "소계" else l3)
        elif l2 == "소계":
            rk = canonical_key(l1, None)
        else:
            rk = canonical_key(l1, l2)
        for yr in range(2016, 2026):
            val = pd.to_numeric(row.get(str(yr)), errors="coerce")
            if pd.notna(val):
                single_map[(rk, yr)] = float(val)

    # 4. 2016~2020 December populations from 연령별인구현황_월간
    pop_monthly_files = {
        2016: EXTRA_DIR / "201607_201612_연령별인구현황_월간.csv",
        2017: EXTRA_DIR / "201707_201712_연령별인구현황_월간.csv",
        2018: EXTRA_DIR / "201807_201812_연령별인구현황_월간.csv",
        2019: EXTRA_DIR / "201907_201912_연령별인구현황_월간.csv",
        2020: EXTRA_DIR / "202007_202012_연령별인구현황_월간 (2).csv",
    }
    pop_exact_map = {}
    for yr, p in pop_monthly_files.items():
        df_m = read_csv_auto(p)
        col = f"{yr}년12월_계_총인구수"
        if col not in df_m.columns:
            continue
        for reg, val_raw in zip(df_m["행정구역"].astype(str), df_m[col]):
            m = re.match(r"^(.*?)\s*\((\d{10})\)", reg.strip())
            if not m:
                continue
            name_part, code10 = m.group(1).strip(), m.group(2)
            if code10 == "0000000000":
                continue
            parts = name_part.split()
            if len(parts) == 1:
                rk = canonical_key(parts[0], None)
            elif len(parts) == 2:
                rk = canonical_key(parts[0], parts[1])
            else:
                # Skip gu inside non-metro si like 수원시 장안구 (3 parts) unless needed; keep 2-part sigungu
                continue
            val = pd.to_numeric(str(val_raw).replace(",", ""), errors="coerce")
            if pd.notna(val) and val > 0:
                pop_exact_map[(rk, yr)] = float(val)

    # Load 2021~2024 populations from integrated CSV only for exact matching sigungu (not sub-gu of si)
    integ = pd.read_csv(DATA_DIR / "safety_region_year_integrated.csv")
    for _, r in integ.iterrows():
        std = str(r["region_name_standard"]).strip()
        parts = std.split()
        if len(parts) > 2:
            continue
        rk = canonical_key(parts[0], parts[1] if len(parts) == 2 else None)
        yr = int(r["year"])
        pop = pd.to_numeric(r["resident_population"], errors="coerce")
        if pd.notna(pop) and pop > 0 and (rk, yr) not in pop_kosis_map:
            pop_exact_map[(rk, yr)] = float(pop)

    # Ensure metro sido populations (especially 광주광역시) equal sum of their sigungu when available
    for yr in range(2016, 2026):
        for ms in METRO_SIDOS:
            if ms == "세종특별자치시":
                continue
            gu_pops = [
                (pop_kosis_map.get((k, yr)) or pop_exact_map.get((k, yr)))
                for k in set(x for x, _ in list(pop_kosis_map.keys()) + list(pop_exact_map.keys()))
                if k.startswith(ms + " ") and k != ms
            ]
            gu_pops = [v for v in gu_pops if v and v > 0]
            if len(gu_pops) >= 4:
                pop_kosis_map[(ms, yr)] = float(sum(gu_pops))

    # Aggregate 2023~2025 sigungu populations/ratios up to metro sido if missing
    all_keys = set(k for k, _ in list(pop_exact_map.keys()) + list(pop_kosis_map.keys()) + list(single_map.keys()))
    rows = []
    for rk in sorted(all_keys):
        for yr in range(2016, 2026):
            pop = pop_kosis_map.get((rk, yr)) or pop_exact_map.get((rk, yr))
            rows.append({
                "region_key": rk,
                "year": yr,
                "resident_population": pop,
                "single_household_ratio": single_map.get((rk, yr)),
                "elderly_ratio": elder_map.get((rk, yr)),
                "youth_ratio": youth_map.get((rk, yr)),
            })
    return pd.DataFrame(rows)


def extract_address_region_key(addr: str) -> str | None:
    if not addr or not isinstance(addr, str):
        return None
    parts = addr.strip().split()
    if len(parts) < 2:
        return None
    sido = SIDO_NORMALIZE.get(parts[0])
    if not sido:
        return None
    if sido == "세종특별자치시":
        return sido
    return canonical_key(sido, parts[1])


def load_localdata_lag1_history() -> pd.DataFrame:
    """9개 LOCALDATA 전국 파일에서 인허가일자·폐업일자 기준으로 2015~2024년 말 영업 중이던 업소 수를 복원한다."""
    targets = [
        ("식품 5.zip", "식품_휴게음식점.csv", "conv"),
        ("식품 1.zip", "식품_유흥주점영업.csv", "ent"),
        ("식품 1.zip", "식품_단란주점영업.csv", "bar"),
        ("식품 1.zip", "식품_관광유흥음식점업.csv", "ent"),
        ("식품 1.zip", "식품_외국인전용유흥음식점업.csv", "ent"),
        ("문화.Zip", "문화_관광극장유흥업.csv", "ent"),
        ("문화.Zip", "문화_노래연습장업.csv", "karaoke"),
        ("문화.Zip", "문화_숙박업.csv", "lodging"),
        ("문화.Zip", "문화_관광숙박업.csv", "lodging"),
    ]
    # lag1 for year Y (2016..2025) = active at end of (Y-1) (2015..2024)
    snap_years = list(range(2015, 2025))
    counts = defaultdict(lambda: defaultdict(int))  # (region_key, snap_year) -> cat -> int

    for zname, fname, cat in targets:
        zp = UPLOADED_DIR / zname
        if not zp.exists():
            continue
        with zipfile.ZipFile(zp) as z:
            matched = []
            for info in z.infolist():
                try:
                    dec = info.filename.encode("cp437").decode("cp949")
                except Exception:
                    dec = info.filename
                if dec.endswith(fname) or info.filename.endswith(fname):
                    matched.append(info)
            if not matched:
                continue
            with z.open(matched[0]) as f:
                text = io.TextIOWrapper(f, encoding="cp949", errors="replace")
                reader = csv.DictReader(text)
                for row in reader:
                    if cat == "conv":
                        bt = (row.get("업태구분명") or "")
                        if "편의점" not in bt:
                            continue
                    rk = extract_address_region_key(row.get("소재지전체주소") or row.get("도로명전체주소") or row.get("지번주소") or row.get("도로명주소") or "")
                    if not rk:
                        continue
                    lic = re.sub(r"[^0-9]", "", str(row.get("인허가일자") or ""))[:8]
                    cls = re.sub(r"[^0-9]", "", str(row.get("폐업일자") or ""))[:8]
                    lic_y = int(lic[:4]) if len(lic) >= 4 else 1900
                    cls_y = int(cls[:4]) if len(cls) >= 4 else 9999
                    # If closed in year cls_y, was active at end of (cls_y - 1)
                    for sy in snap_years:
                        if lic_y <= sy and cls_y > sy:
                            counts[(rk, sy)][cat] += 1
                            # Also add to metro sido aggregate
                            sido_part = rk.split()[0]
                            if sido_part in METRO_SIDOS and sido_part != "세종특별자치시" and rk != sido_part:
                                counts[(sido_part, sy)][cat] += 1

    rows = []
    for (rk, sy), cdict in counts.items():
        ent = cdict["ent"]
        bar = cdict["bar"]
        kar = cdict["karaoke"]
        lod = cdict["lodging"]
        rows.append({
            "region_key": rk,
            "year": sy + 1,  # lag1!
            "convenience_store_count_lag1": cdict["conv"],
            "bar_count_lag1": bar,
            "entertainment_business_count_lag1": ent,
            "karaoke_count_lag1": kar,
            "lodging_business_count_lag1": lod,
            "night_business_count_lag1": ent + bar + kar + lod,
        })
    return pd.DataFrame(rows)


def main():
    print("1. Loading 10-year crime data (2016~2025)...")
    crime_df = load_10y_crime()
    print(f"   crime rows: {len(crime_df)}, years: {sorted(crime_df['year'].unique())}")

    print("2. Loading 10-year population & demographic ratios...")
    demo_df = load_demographics_and_pop()
    print(f"   demo rows: {len(demo_df)}")

    print("3. Computing historical lag1 business counts from LOCALDATA (2015~2024 -> 2016~2025)...")
    biz_df = load_localdata_lag1_history()
    print(f"   biz rows: {len(biz_df)}")

    merged = crime_df.merge(demo_df, on=["region_key", "year"], how="left")
    merged = merged.merge(biz_df, on=["region_key", "year"], how="left")

    # Drop rows without population
    merged = merged[merged["resident_population"].notna() & (merged["resident_population"] > 0)].copy()

    for c, r in [
        ("crime_total_count", "crime_rate_per_100k"),
        ("serious_crime_count", "serious_crime_rate_per_100k"),
        ("violent_crime_count", "violent_crime_rate_per_100k"),
        ("theft_count", "theft_rate_per_100k"),
    ]:
        merged[r] = merged[c] / merged["resident_population"] * 100_000.0

    # Create next_year targets strictly within same region_key
    merged = merged.sort_values(["region_key", "year"]).reset_index(drop=True)
    next_lookup = merged.set_index(["region_key", "year"])["crime_rate_per_100k"].to_dict()
    next_ser_lookup = merged.set_index(["region_key", "year"])["serious_crime_rate_per_100k"].to_dict()
    merged["next_year_crime_rate_per_100k"] = [
        next_lookup.get((rk, yr + 1), np.nan) for rk, yr in zip(merged["region_key"], merged["year"])
    ]
    merged["next_year_serious_crime_rate_per_100k"] = [
        next_ser_lookup.get((rk, yr + 1), np.nan) for rk, yr in zip(merged["region_key"], merged["year"])
    ]

    # Map region_code from existing integrated dataset where available
    integ = pd.read_csv(DATA_DIR / "safety_region_year_integrated.csv")
    code_map = {}
    for _, r in integ.iterrows():
        parts = str(r["region_name_standard"]).split()
        rk = canonical_key(parts[0], " ".join(parts[1:]) if len(parts) > 1 else None)
        code_map[rk] = str(r["region_code"])
    merged["region_code"] = merged["region_key"].map(code_map).fillna("")

    out_path = DATA_DIR / "safety_region_year_10y_model_ready.csv"
    merged.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved {out_path}: {len(merged)} rows, years={sorted(merged['year'].unique())}")
    print("Non-null next_year_crime_rate_per_100k by year:")
    print(merged[merged["next_year_crime_rate_per_100k"].notna()].groupby("year").size().to_dict())
    print("Missing demographic ratios count:")
    print(merged[["single_household_ratio", "elderly_ratio", "youth_ratio", "night_business_count_lag1"]].isna().sum().to_dict())


if __name__ == "__main__":
    main()
