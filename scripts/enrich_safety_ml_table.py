from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

DATASET_ZIP = Path('/home/ubuntu/upload/데이터셋.zip')
BASE_CSV = Path('/home/ubuntu/safehome/data/safety_region_year_integrated.csv')
OUT_CSV = Path('/home/ubuntu/safehome/data/safety_region_year_enriched.csv')
OUT_CURRENT = Path('/home/ubuntu/safehome/data/safety_current_facilities_by_region.csv')
OUT_SUMMARY = Path('/home/ubuntu/safehome/data/safety_enrichment.summary.json')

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


def norm(value: str) -> str:
    s = str(value or '').strip()
    for old, new in PROVINCE_REPLACEMENTS.items():
        s = s.replace(old, new)
    return re.sub(r'[^가-힣0-9]', '', s)


def number(value: str) -> float:
    try:
        return float(str(value or '').replace(',', '').strip())
    except ValueError:
        return 0.0


def valid_coord(lat: str, lon: str) -> bool:
    a, o = number(lat), number(lon)
    return -90 <= a <= 90 and -180 <= o <= 180 and a != 0 and o != 0


def load_base():
    with BASE_CSV.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    region_names = {}
    for r in rows:
        if r['join_status'] == 'matched' and r['spatial_unit'] == 'sigungu':
            region_names[r['region_code'][:5]] = r['region_name_standard']
    return rows, region_names


def region_lookup(region_names):
    # Longest-first avoids matching a province prefix before a district.
    return sorted(((norm(name), code) for code, name in region_names.items()), key=lambda x: len(x[0]), reverse=True)


def region_from_text(text: str, lookup):
    target = norm(text)
    if not target:
        return ''
    for name, code in lookup:
        if name and name in target:
            return code
    return ''


def read_outer_csv(z: zipfile.ZipFile, name: str):
    raw = z.read(name)
    text = decode(raw)
    return csv.DictReader(io.StringIO(text))


def add_region_counter(counter, code, key, value=1):
    if code:
        counter[(code, key)] += value


def process_business_years(outer: zipfile.ZipFile, region_names):
    result = {}
    stats = {}
    for year in range(2021, 2026):
        outer_name = next((x.filename for x in outer.infolist() if f'상가(상권)정보_{year}1231.zip' in x.filename), None)
        if not outer_name:
            continue
        counters = Counter()
        valid_rows = 0
        with zipfile.ZipFile(io.BytesIO(outer.read(outer_name))) as inner:
            for info in inner.infolist():
                if not info.filename.endswith('.csv'):
                    continue
                with inner.open(info) as raw_file:
                    text_file = io.TextIOWrapper(raw_file, encoding='utf-8-sig', errors='replace', newline='')
                    reader = csv.DictReader(text_file)
                    for row in reader:
                        code = str(row.get('시군구코드', '')).strip()
                        if not code or len(code) < 5:
                            continue
                        code = code[:5]
                        valid_rows += 1
                        counters[(code, 'business_total_count')] += 1
                        sub = str(row.get('상권업종소분류명', '')).strip()
                        mid = str(row.get('상권업종중분류명', '')).strip()
                        major = str(row.get('상권업종대분류명', '')).strip()
                        if sub == '편의점' or '편의점' in sub:
                            counters[(code, 'convenience_store_count')] += 1
                        if mid == '주점' or '주점' in mid or '주점' in sub:
                            counters[(code, 'bar_count')] += 1
                        if '노래방' in sub or '노래연습장' in sub:
                            counters[(code, 'karaoke_count')] += 1
                        if '유흥' in sub or '유흥' in mid:
                            counters[(code, 'entertainment_business_count')] += 1
                        if major == '숙박' or mid in {'일반 숙박', '기타 숙박'} or '숙박' in sub or '호텔' in sub:
                            counters[(code, 'lodging_business_count')] += 1
        year_rows = {}
        for (code, key), value in counters.items():
            year_rows.setdefault(code, {})[key] = value
        for code, values in year_rows.items():
            values['night_business_count'] = values.get('bar_count', 0) + values.get('entertainment_business_count', 0) + values.get('lodging_business_count', 0)
        result[year] = year_rows
        stats[str(year)] = {'source_zip': outer_name, 'valid_rows': valid_rows, 'regions': len(year_rows)}
    return result, stats


def process_cctv(outer, lookup):
    info = next(x for x in outer.infolist() if x.filename == 'CCTV정보 (1).csv')
    counter = Counter(); total = valid = unmatched = 0
    reader = read_outer_csv(outer, info.filename)
    for row in reader:
        total += 1
        if not valid_coord(row.get('WGS84위도', ''), row.get('WGS84경도', '')):
            continue
        valid += 1
        code = region_from_text(row.get('소재지도로명주소') or row.get('소재지지번주소'), lookup)
        if not code:
            unmatched += 1; continue
        counter[(code, 'cctv_record_count')] += 1
        counter[(code, 'cctv_camera_count')] += int(number(row.get('카메라대수', '')))
        purpose = row.get('설치목적구분', '')
        if '방범' in purpose or '안전' in purpose:
            counter[(code, 'cctv_security_record_count')] += 1
    return counter, {'source': info.filename, 'total_rows': total, 'valid_coordinate_rows': valid, 'unmatched_region_rows': unmatched}


def process_point_file(outer, filename, lookup, key, address_fields):
    counter = Counter(); total = valid = unmatched = 0
    reader = read_outer_csv(outer, filename)
    for row in reader:
        total += 1
        lat = next((row.get(k, '') for k in ('WGS84위도', '위도', '좌표정보(Y)')), '')
        lon = next((row.get(k, '') for k in ('WGS84경도', '경도', '좌표정보(X)')), '')
        if lat or lon:
            if not valid_coord(lat, lon):
                continue
            valid += 1
        address = ' '.join(row.get(k, '') for k in address_fields)
        code = region_from_text(address, lookup)
        if not code:
            unmatched += 1; continue
        counter[(code, key)] += 1
    return counter, {'source': filename, 'total_rows': total, 'valid_coordinate_rows': valid, 'unmatched_region_rows': unmatched}


def process_police(outer, lookup):
    all_c = Counter(); stats = {}
    specs = [
        ('경찰청_전국 경찰서 명칭 및 주소_20230627.csv', 'police_station_count', ['위치', '경찰서주소']),
        ('경찰청_전국 지구대 파출소 주소 현황_20251231.csv', 'precinct_police_box_count', ['주소']),
        ('경찰청_전국 치안센터 주소 현황_20251231.csv', 'security_center_count', ['주소']),
    ]
    for filename, key, fields in specs:
        try:
            c, s = process_point_file(outer, filename, lookup, key, fields)
            all_c.update(c); stats[key] = s
        except Exception as e:
            stats[key] = {'source': filename, 'error': str(e)}
    # The 2025 source combines 지구대 and 파출소; retain one combined count and a
    # separate source field rather than inventing a split when the type is unclear.
    return all_c, stats


def process_licensed_snapshot(outer, lookup):
    counter = Counter(); stats = {}
    specs = [
        ('안전비상벨위치정보.csv', 'emergency_bell_count_snapshot_2026', ['소재지도로명주소', '소재지지번주소']),
        ('문화_노래연습장업.csv', 'karaoke_count_snapshot_2026', ['도로명주소', '지번주소']),
        ('문화_숙박업.csv', 'lodging_count_snapshot_2026', ['도로명주소', '지번주소']),
        ('식품_유흥주점영업.csv', 'entertainment_count_snapshot_2026', ['도로명주소', '지번주소']),
    ]
    for filename, key, fields in specs:
        total = active = unmatched = 0
        reader = read_outer_csv(outer, filename)
        for row in reader:
            total += 1
            status = str(row.get('영업상태명', '') or row.get('상세영업상태명', '')).strip()
            if filename not in {'안전비상벨위치정보.csv'} and status and not any(x in status for x in ('영업', '정상')):
                continue
            active += 1
            code = region_from_text(' '.join(row.get(k, '') for k in fields), lookup)
            if not code:
                unmatched += 1; continue
            counter[(code, key)] += 1
        stats[key] = {'source': filename, 'total_rows': total, 'active_or_installed_rows': active, 'unmatched_region_rows': unmatched}
    return counter, stats


def main():
    base, region_names = load_base()
    lookup = region_lookup(region_names)
    with zipfile.ZipFile(DATASET_ZIP) as outer:
        annual, annual_stats = process_business_years(outer, region_names)
        current = Counter()
        cctv, cctv_stats = process_cctv(outer, lookup)
        current.update(cctv)
        police, police_stats = process_police(outer, lookup)
        current.update(police)
        licensed, licensed_stats = process_licensed_snapshot(outer, lookup)
        current.update(licensed)

    annual_fields = ['business_total_count', 'convenience_store_count', 'bar_count', 'karaoke_count', 'entertainment_business_count', 'lodging_business_count', 'night_business_count']
    current_fields = sorted({key for (_, key) in current})
    enriched = []
    for row in base:
        code = row['region_code'][:5]
        year = int(row['year'])
        values = {key: '' for key in annual_fields}
        if code in annual.get(year, {}):
            values.update({key: annual[year][code].get(key, 0) for key in annual_fields})
        current_values = {key: current.get((code, key), '') for key in current_fields}
        row = dict(row)
        row.update({f'{key}_lag1': value for key, value in values.items()})
        row.update(current_values)
        enriched.append(row)

    fields = list(enriched[0].keys())
    with OUT_CSV.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(enriched)

    current_rows = []
    for code, name in sorted(region_names.items()):
        row = {'region_code': code, 'region_name_standard': name, 'snapshot_reference': '2026 current files'}
        for key in current_fields: row[key] = current.get((code, key), 0)
        current_rows.append(row)
    current_out_fields = list(current_rows[0].keys()) if current_rows else ['region_code']
    with OUT_CURRENT.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=current_out_fields); writer.writeheader(); writer.writerows(current_rows)

    summary = {
        'base_rows': len(base), 'enriched_rows': len(enriched), 'region_count': len(region_names),
        'annual_business': annual_stats, 'cctv': cctv_stats, 'police': police_stats, 'licensed_snapshot': licensed_stats,
        'warnings': [
            '연도별 상권 변수는 해당 연도 말 자료를 기준으로 한 지역별 개수이며, 좌표 반경 밀도가 아니다.',
            'CCTV·비상벨·경찰시설·인허가 업종 자료는 최신 스냅샷으로만 확보되어 current/snapshot 컬럼으로 분리했다.',
            'current/snapshot 컬럼은 2021~2025 역사 학습 입력에 사용하면 미래정보 누수가 되므로 모델 학습에서 제외한다.',
            '주소 기반 시설 지역 매칭 실패는 0이 아니라 별도 통계로 기록했다.',
        ],
    }
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
