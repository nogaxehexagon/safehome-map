"""행정안전부 LOCALDATA 인허가 ZIP에서 치안·상권 관련 업종(유흥·단란·숙박·노래·편의점)만 추출해
EPSG:5174 -> WGS84(위경도) 좌표로 변환하는 스트리밍 스크립트.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

from pyproj import Transformer

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
UP_DIR = Path("/working_dir/c_1769cc149c395b7c/user_uploaded_files/ttl=63d/user_uploaded")

TARGETS = [
    ("식품 2.zip", "식품 2/식품_유흥주점영업.csv", "night", None),
    ("식품 1.zip", "식품 1/식품_단란주점영업.csv", "night", None),
    ("식품 1.zip", "식품 1/식품_관광유흥음식점업.csv", "night", None),
    ("식품 2.zip", "식품 2/식품_외국인전용유흥음식점업.csv", "night", None),
    ("문화.Zip", "문화_관광극장유흥업.csv", "night", None),
    ("문화.Zip", "문화_노래연습장업.csv", "night", None),
    ("문화.Zip", "문화_숙박업.csv", "night", None),
    ("문화.Zip", "문화_관광숙박업.csv", "night", None),
    ("식품 5.zip", "식품 5/식품_휴게음식점.csv", "conv", "편의점"),
]


def main() -> None:
    transformer = Transformer.from_crs("EPSG:5174", "EPSG:4326", always_xy=True)

    night_coords: list[list[float]] = []
    conv_coords: list[list[float]] = []
    stats: dict[str, dict[str, int]] = {}

    for zip_name, inner_name, cat, uptae_filter in TARGETS:
        zpath = UP_DIR / zip_name
        if not zpath.exists():
            print(f"SKIP missing zip: {zip_name}")
            continue
        total_rows = 0
        active_rows = 0
        coord_rows = 0

        with zipfile.ZipFile(zpath, "r") as z:
            with z.open(inner_name) as raw_f:
                text_f = io.TextIOWrapper(raw_f, encoding="cp949", errors="replace", newline="")
                reader = csv.reader(text_f)
                header = next(reader, None)
                if not header:
                    continue
                idx_status = header.index("영업상태명") if "영업상태명" in header else -1
                idx_x = header.index("좌표정보(X)") if "좌표정보(X)" in header else -1
                idx_y = header.index("좌표정보(Y)") if "좌표정보(Y)" in header else -1
                idx_uptae = -1
                for cand in ("업태구분명", "위생업태명"):
                    if cand in header:
                        idx_uptae = header.index(cand)
                        break

                xs, ys = [], []
                for row in reader:
                    total_rows += 1
                    if idx_status >= 0 and idx_status < len(row):
                        if "영업" not in row[idx_status]:
                            continue
                    if uptae_filter is not None:
                        if idx_uptae < 0 or idx_uptae >= len(row) or uptae_filter not in row[idx_uptae]:
                            continue
                    active_rows += 1
                    if idx_x >= 0 and idx_y >= 0 and max(idx_x, idx_y) < len(row):
                        sx, sy = row[idx_x].strip(), row[idx_y].strip()
                        if sx and sy:
                            try:
                                fx, fy = float(sx), float(sy)
                                if 50000 <= fx <= 700000 and 50000 <= fy <= 700000:
                                    xs.append(fx)
                                    ys.append(fy)
                            except ValueError:
                                pass

                if xs:
                    lons, lats = transformer.transform(xs, ys)
                    out_list = night_coords if cat == "night" else conv_coords
                    for lat, lon in zip(lats, lons):
                        if 33.0 <= lat <= 38.7 and 124.5 <= lon <= 132.0:
                            out_list.append([round(float(lat), 5), round(float(lon), 5)])
                            coord_rows += 1

        stats[inner_name] = {
            "total_rows": total_rows,
            "active_rows": active_rows,
            "with_valid_coords": coord_rows,
        }
        print(f"{inner_name:35s} | total={total_rows:7,d} | active={active_rows:6,d} | coords={coord_rows:6,d}")

    (DATA_DIR / "localdata_night_coords.json").write_text(
        json.dumps(night_coords, separators=(",", ":")), encoding="utf-8"
    )
    (DATA_DIR / "localdata_conv_coords.json").write_text(
        json.dumps(conv_coords, separators=(",", ":")), encoding="utf-8"
    )
    summary = {
        "sources_used": stats,
        "total_active_night_business_coords": len(night_coords),
        "total_active_convenience_coords": len(conv_coords),
    }
    (DATA_DIR / "localdata_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nSaved night={len(night_coords):,d} coords, conv={len(conv_coords):,d} coords")


if __name__ == "__main__":
    main()
