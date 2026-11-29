from __future__ import annotations

import csv
import io
import json
import re
import statistics
import zipfile
from pathlib import Path

DATASET_ZIP = Path('/home/ubuntu/upload/데이터셋.zip')
POP_ZIP = Path('/home/ubuntu/upload/Downloads.Zip')
OUT_DIR = Path('/home/ubuntu/safehome/data')
OUT_CSV = OUT_DIR / 'safety_region_year_integrated.csv'
OUT_SUMMARY = OUT_DIR / 'safety_region_year_integrated.summary.json'

CRIME_PREFIX = '경찰청_범죄 발생 지역별 통계_'
POP_ANNUAL = {
    2021: '202101_202106_연령별인구현황_월간 (1).csv',
    2022: '행정안전부_지역별(행정동) 성별 연령별 주민등록 인구수_20221231.csv',
    2023: '행정안전부_지역별(행정동) 성별 연령별 주민등록 인구수_20231231.csv',
    2024: '행정안전부_지역별(행정동) 성별 연령별 주민등록 인구수_20241231.csv',
    2025: '행정안전부_지역별(행정동) 성별 연령별 주민등록 인구수_20251231.csv',
}

PROVINCE_REPLACEMENTS = {
    '서울특별시': '서울', '부산광역시': '부산', '대구광역시': '대구',
    '인천광역시': '인천', '광주광역시': '광주', '대전광역시': '대전',
    '울산광역시': '울산', '세종특별자치시': '세종시', '경기도': '경기',
    '강원특별자치도': '강원도', '강원도': '강원', '충청북도': '충북',
    '충청남도': '충남', '전라북도': '전북', '전북특별자치도': '전북',
    '전라남도': '전남', '경상북도': '경북', '경상남도': '경남',
    '제주특별자치도': '제주',
}


def decode(raw: bytes) -> str:
    for enc in ('utf-8-sig', 'cp949', 'euc-kr', 'utf-8'):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode('cp949', errors='replace')


def norm_name(value: str) -> str:
    s = str(value).strip()
    for old, new in PROVINCE_REPLACEMENTS.items():
        s = s.replace(old, new)
    s = re.sub(r'\s+', '', s)
    s = re.sub(r'[^가-힣0-9]', '', s)
    return s


def strip_unit_suffix(value: str) -> str:
    return re.sub(r'(특별시|광역시|자치시|도|시|군|구)$', '', value)


def as_number(value: str) -> float:
    s = str(value).strip().replace(',', '').replace(' ', '')
    if not s or s in {'-', 'NA', 'N/A'}:
        return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def read_csv_from_zip(z: zipfile.ZipFile, name: str) -> list[list[str]]:
    return list(csv.reader(io.StringIO(decode(z.read(name)))))


def parse_code_from_admin_name(value: str) -> tuple[str, str]:
    m = re.search(r'^(.*?)\s*\((\d{10})\)\s*$', value.strip())
    if not m:
        return value.strip(), ''
    return m.group(1).strip(), m.group(2)


def population_rows() -> dict[int, list[dict[str, str | float]]]:
    result: dict[int, list[dict[str, str | float]]] = {}
    with zipfile.ZipFile(POP_ZIP) as z:
        for year, filename in POP_ANNUAL.items():
            rows = read_csv_from_zip(z, filename)
            header = rows[0]
            # The supplied annual files are mostly 읍·면·동 rows. Aggregate leaf
            # rows to both 시·군·구 (first 5 digits) and 시·도 (first 2 digits)
            # instead of requiring a pre-aggregated 행정구역 row.
            groups: dict[tuple[str, str], dict[str, str | float]] = {}
            if year == 2021:
                total_cols = [i for i, h in enumerate(header) if re.match(r'2021년0[1-6]월_계_총인구수$', h)]
                for row in rows[1:]:
                    if not row:
                        continue
                    name, code = parse_code_from_admin_name(row[0])
                    if not code:
                        continue
                    # Exclude pre-aggregated province/district rows; use leaf rows.
                    if code[5:] == '00000':
                        continue
                    vals = [as_number(row[i]) for i in total_cols if i < len(row)]
                    if vals:
                        population = statistics.mean(vals)
                        sido_name = name.split()[0]
                        sigungu_name = ' '.join(name.split()[:2])
                        for key, display_name, display_code in (
                            ((code[:2], 'sido'), sido_name, code[:2] + '00000000'),
                            ((code[:5], 'sigungu'), sigungu_name, code[:5] + '00000'),
                        ):
                            group = groups.setdefault(key, {'name': display_name, 'code': display_code, 'population': 0.0})
                            group['population'] = float(group['population']) + population
            else:
                code_i = header.index('행정기관코드')
                name_i = header.index('시도명')
                sigungu_i = header.index('시군구명')
                total_i = header.index('계')
                for row in rows[1:]:
                    if len(row) <= max(code_i, name_i, sigungu_i, total_i):
                        continue
                    code = row[code_i].strip()
                    if len(code) != 10 or code[5:] == '00000':
                        continue
                    sigungu = row[sigungu_i].strip()
                    sido = row[name_i].strip()
                    population = as_number(row[total_i])
                    for key, display_name, display_code in (
                        ((code[:2], 'sido'), sido, code[:2] + '00000000'),
                        ((code[:5], 'sigungu'), f'{sido} {sigungu}', code[:5] + '00000'),
                    ):
                        group = groups.setdefault(key, {'name': display_name, 'code': display_code, 'population': 0.0})
                        group['population'] = float(group['population']) + population
            result[year] = list(groups.values())
    return result


def build_population_lookup(rows_by_year):
    lookup = {}
    for year, rows in rows_by_year.items():
        candidates = []
        for row in rows:
            exact = norm_name(str(row['name']))
            stripped = strip_unit_suffix(exact)
            candidates.append((exact, stripped, row))
        lookup[year] = candidates
    return lookup


def match_population(year: int, crime_name: str, lookup):
    target = norm_name(crime_name)
    target_stripped = strip_unit_suffix(target)
    # Prefer exact normalized names, then exact names after removing final unit suffix.
    exact = [r for ex, st, r in lookup[year] if ex == target]
    if not exact:
        exact = [r for ex, st, r in lookup[year] if st == target_stripped]
    # 2021/2022 source uses shorthand such as 경기 고양 while population uses 경기도 고양시.
    if not exact:
        exact = [r for ex, st, r in lookup[year] if ex.startswith(target) or target.startswith(ex)]
    if not exact:
        return None
    # Longest matching name is safest when a province and city share a prefix.
    return max(exact, key=lambda r: len(norm_name(str(r['name']))))


def parse_crime(year: int, z: zipfile.ZipFile):
    filename = f'{CRIME_PREFIX}{year}1231.csv'
    rows = read_csv_from_zip(z, filename)
    header = rows[0]
    region_headers = header[2:]
    output = {}
    for col_i, region_name in enumerate(region_headers, start=2):
        total = serious = violent = theft = 0.0
        for row in rows[1:]:
            if len(row) <= col_i:
                continue
            major, minor = row[0].strip(), row[1].strip()
            count = as_number(row[col_i])
            total += count
            if major == '강력범죄':
                serious += count
            if major == '폭력범죄':
                violent += count
            if major == '절도범죄':
                theft += count
        output[region_name] = {
            'crime_total_count': int(total),
            'serious_crime_count': int(serious),
            'violent_crime_count': int(violent),
            'theft_count': int(theft),
        }
    return output


def classify_spatial_unit(crime_name: str, population_row: dict | None) -> str:
    if population_row is None:
        return 'unmatched'
    code = str(population_row['code'])
    # 10-digit population codes ending with 00 0000 are either province or city/county/district.
    if code[2:] == '00000000':
        return 'sido'
    return 'sigungu'


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pop = population_rows()
    pop_lookup = build_population_lookup(pop)
    records = []
    summary = {'source_files': [], 'year_summary': {}, 'notes': []}
    with zipfile.ZipFile(DATASET_ZIP) as z:
        for year in range(2021, 2026):
            crime_filename = f'{CRIME_PREFIX}{year}1231.csv'
            crime = parse_crime(year, z)
            summary['source_files'].append(crime_filename)
            year_rows = []
            for region_name, values in crime.items():
                matched = match_population(year, region_name, pop_lookup)
                population = float(matched['population']) if matched else None
                region_code = str(matched['code']) if matched else ''
                spatial_unit = classify_spatial_unit(region_name, matched)
                row = {
                    'region_code': region_code,
                    'region_name_source': region_name,
                    'region_name_standard': str(matched['name']) if matched else '',
                    'year': year,
                    'spatial_unit': spatial_unit,
                    'join_status': 'matched' if matched else 'unmatched',
                    'population_source': POP_ANNUAL[year],
                    'population_reference': '2021-01~06 mean' if year == 2021 else f'{year}-12-31',
                    'resident_population': round(population, 3) if population is not None else '',
                    **values,
                    'crime_rate_per_100k': round(values['crime_total_count'] / population * 100000, 6) if population else '',
                    'serious_crime_rate_per_100k': round(values['serious_crime_count'] / population * 100000, 6) if population else '',
                    'violent_crime_rate_per_100k': round(values['violent_crime_count'] / population * 100000, 6) if population else '',
                    'theft_rate_per_100k': round(values['theft_count'] / population * 100000, 6) if population else '',
                    'cctv_count_lag1': '',
                    'police_facility_count_lag1': '',
                    'convenience_accessibility_lag1': '',
                    'commercial_night_density_lag1': '',
                    'next_year_crime_rate_per_100k': '',
                    'next_year_serious_crime_rate_per_100k': '',
                }
                records.append(row)
                year_rows.append(row)
            summary['year_summary'][str(year)] = {
                'source_region_columns': len(crime),
                'matched_rows': sum(r['join_status'] == 'matched' for r in year_rows),
                'unmatched_rows': sum(r['join_status'] != 'matched' for r in year_rows),
                'spatial_units': sorted(set(r['spatial_unit'] for r in year_rows)),
            }

    # Link next-year outcomes only when the same standard region code and spatial unit exist.
    by_key = {(r['region_code'], r['year'], r['spatial_unit']): r for r in records if r['join_status'] == 'matched'}
    for row in records:
        target = by_key.get((row['region_code'], row['year'] + 1, row['spatial_unit']))
        if target:
            row['next_year_crime_rate_per_100k'] = target['crime_rate_per_100k']
            row['next_year_serious_crime_rate_per_100k'] = target['serious_crime_rate_per_100k']

    fields = list(records[0].keys())
    with OUT_CSV.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    summary['row_count'] = len(records)
    summary['training_ready_rows'] = sum(bool(r['next_year_crime_rate_per_100k']) and r['spatial_unit'] == 'sigungu' for r in records)
    summary['notes'] = [
        '범죄 발생 통계의 지역 컬럼 구조가 연도별로 달라 원본 지역명과 표준 행정코드를 함께 보존했다.',
        '2021년 인구는 1~6월 월간 총인구 평균이며 연말 인구가 아니다.',
        '시설·상권 컬럼은 기준일 정렬 전이므로 빈 칸으로 두고 2차 통합 대상으로 보류했다.',
        'spatial_unit이 sido인 행과 join_status가 unmatched인 행은 시군구 학습에 바로 사용하지 않는다.',
        '다음 연도 정답값은 동일 region_code와 spatial_unit이 존재할 때만 연결했다.',
    ]
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
