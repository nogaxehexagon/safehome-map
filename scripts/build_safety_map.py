"""
전국 치안 점수 지도 만들기 (프로토타입)

점수 = 구 기본치안점수(region_base_score.csv) + 반경 300m 인프라 가산점
  - 편의점, 의원·약국: 소상공인 상가(상권)정보 CSV
  - CCTV(생활방범·어린이보호·다목적·차량방범): CCTV정보.csv
  - 지구대·파출소: police_geocoded.csv (geocode_police.py 로 먼저 생성)

실행 순서
  0) python geocode_police.py         -> police_geocoded.csv 생성 (지구대·파출소 좌표)
  1) python base_safety_score.py      -> region_base_score.csv 생성
  2) python build_safety_map.py       -> safety_map.html, safety_grid.csv 생성
  3) safety_map.html 을 브라우저로 열기 (인터넷 연결 필요: 지도 타일, Leaflet)
     지도를 확대한 뒤 확인할 위치를 누르면 그 자리의 점수·주변 인프라가 표시됨
"""
import base64, glob, json, math, time
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from base_safety_score import GRADE_BINS, GRADE_LABELS

# ── 설정 ─────────────────────────────────────────────────────────────────────
SHOP_GLOB = "소상공인시장진흥공단_상가_상권_정보_*.csv"
CCTV_CSV = "CCTV정보.csv"
BASE_CSV = "region_base_score.csv"
POLICE_CSV = "police_geocoded.csv"   # geocode_police.py 결과
OUT_HTML = "safety_map.html"
OUT_CSV = "safety_grid.csv"

CELL_M = 250          # 격자 한 칸 크기(m)
RADIUS_M = 300        # 인프라를 세는 반경(m)
MIN_SHOPS = 3         # 칸 안에 상가가 이 개수 이상일 때만 표시 (사람이 있는 곳만)
GRID_MIN_ZOOM = 11    # (참고용) 점수 격자를 켰을 때 이 줌 이상에서 표시
CLICK_MIN_ZOOM = 12   # 이 줌 이상에서 지도를 눌러 위치별 점수 확인

# 인프라 가산점: (개당 점수, 점수를 주는 최대 개수)  ※ 임시값. 최대 가산 = 4 + 4 + 6 = 14점 (경찰관서 최대 +5점은 별도)
BONUS = {"편의점": (0.8, 5), "의원약국": (0.4, 10), "CCTV": (0.3, 20)}

CCTV_PURPOSES = {"생활방범", "어린이보호", "다목적", "차량방범"}   # 지자체마다 방범용을 "다목적"으로 올리는 경우가 많아 포함

# 가장 가까운 경찰서·지구대·파출소 가산점: 거리 0m면 최대 5점, 1500m 이상이면 0점 (임시값)
POLICE_BONUS = (5.0, 1500.0)

# 지도 격자 기준점과 크기(위경도). 한국 전체에서 거리 왜곡은 3% 안팎이라 무시
LON0, LAT0, LAT_REF = 124.0, 33.0, 36.0
M_PER_DEG_LAT = 110574.0
M_PER_DEG_LON = 111320.0 * math.cos(math.radians(LAT_REF))
DLON, DLAT = CELL_M / M_PER_DEG_LON, CELL_M / M_PER_DEG_LAT


def to_xy(lon, lat):
    return np.c_[(np.asarray(lon) - 127.5) * M_PER_DEG_LON, (np.asarray(lat) - LAT_REF) * M_PER_DEG_LAT]


# ── 지역 이름 연결: 상가 파일(시도, 시군구) -> 범죄 통계 지역명 ───────────────
SHORT = {
    "서울특별시": "서울", "부산광역시": "부산", "대구광역시": "대구", "인천광역시": "인천",
    "대전광역시": "대전", "울산광역시": "울산", "경기도": "경기도", "강원특별자치도": "강원도",
    "충청북도": "충북", "충청남도": "충남", "전북특별자치도": "전북", "경상북도": "경북",
    "경상남도": "경남", "제주특별자치도": "제주",
}
METRO = {"서울", "부산", "대구", "인천", "광주", "대전", "울산"}
GWANGJU_GU = {"광산구", "남구", "동구", "북구", "서구"}
INCHEON_NEW = {"제물포구", "영종구", "서해구", "검단구"}   # 2026 구 개편, 범죄 통계(2025)는 옛 구 기준이라 보류


def region_key(sido, sg):
    if sido == "세종특별자치시":
        return "세종시"
    if sido == "인천광역시" and sg in INCHEON_NEW:
        return None
    if sido == "전남광주통합특별시":
        pre = "광주" if sg in GWANGJU_GU else "전남"
    else:
        pre = SHORT.get(sido)
        if pre is None:
            return None
    name = sg.replace("부산진구", "진구") if pre in METRO else sg.split()[0]   # 수원시 장안구 -> 수원시
    return f"{pre} {name}"


def main():
    t0 = time.time()
    # 1) 상가 불러오기 ---------------------------------------------------------
    use = ["시도명", "시군구명", "상권업종중분류명", "상권업종소분류명", "경도", "위도"]
    shops = pd.concat([pd.read_csv(f, encoding="utf-8-sig", usecols=use, low_memory=False)
                       for f in sorted(glob.glob(SHOP_GLOB))], ignore_index=True)
    shops["경도"] = pd.to_numeric(shops["경도"], errors="coerce")
    shops["위도"] = pd.to_numeric(shops["위도"], errors="coerce")
    shops = shops[shops["경도"].between(124, 132) & shops["위도"].between(33, 39)].reset_index(drop=True)
    print(f"상가 {len(shops):,}건 ({time.time()-t0:.0f}s)")

    raw = shops["시도명"].astype(str) + "|" + shops["시군구명"].astype(str)
    mapping = {k: region_key(*k.split("|")) for k in raw.unique()}
    shops["rk"] = raw.map(mapping)
    print(f"  구 점수를 연결하지 못한 상가: {shops['rk'].isna().mean()*100:.1f}% (인천 새 구 등)")

    # 2) 칸(격자) 만들기: 상가가 MIN_SHOPS개 이상 있는 칸만 ----------------------
    ci = np.floor((shops["경도"].to_numpy() - LON0) / DLON).astype(np.int64)
    cj = np.floor((shops["위도"].to_numpy() - LAT0) / DLAT).astype(np.int64)
    ck = cj * 10000 + ci
    n_in_cell = pd.Series(ck).value_counts()
    keys = n_in_cell[n_in_cell >= MIN_SHOPS].index.to_numpy()
    cell_i, cell_j = keys % 10000, keys // 10000
    c_lon, c_lat = LON0 + (cell_i + 0.5) * DLON, LAT0 + (cell_j + 0.5) * DLAT
    cxy = to_xy(c_lon, c_lat)
    print(f"격자 {len(keys):,}칸 (칸 크기 {CELL_M}m, 상가 {MIN_SHOPS}개 이상)")

    # 3) 반경 300m 인프라 개수 ---------------------------------------------------
    sxy = to_xy(shops["경도"].to_numpy(), shops["위도"].to_numpy())
    is_cs = (shops["상권업종소분류명"] == "편의점").to_numpy()
    is_med = (shops["상권업종중분류명"] == "의원").to_numpy() | (shops["상권업종소분류명"] == "약국").to_numpy()

    cc = pd.read_csv(CCTV_CSV, encoding="cp949", low_memory=False,
                     usecols=["설치목적구분", "WGS84위도", "WGS84경도"])
    cc = cc[cc["설치목적구분"].isin(CCTV_PURPOSES)].copy()
    cc["WGS84위도"] = pd.to_numeric(cc["WGS84위도"], errors="coerce")
    cc["WGS84경도"] = pd.to_numeric(cc["WGS84경도"], errors="coerce")
    cc = cc[cc["WGS84경도"].between(124, 132) & cc["WGS84위도"].between(33, 39)]
    print(f"CCTV({'·'.join(sorted(CCTV_PURPOSES))}) {len(cc):,}대")

    def count_within(points_xy):
        return cKDTree(points_xy).query_ball_point(cxy, r=RADIUS_M, return_length=True)

    n_cs = count_within(sxy[is_cs])
    n_med = count_within(sxy[is_med])
    n_cctv = count_within(to_xy(cc["WGS84경도"].to_numpy(), cc["WGS84위도"].to_numpy()))
    print(f"인프라 개수 계산 완료 ({time.time()-t0:.0f}s)")

    # 4) 각 칸이 어느 구인지: 가장 가까운 상가의 지역 -------------------------------
    # (구 점수를 못 찾는 상가도 포함해서 찾아야, 인천 새 구 같은 곳이 이웃 구 점수를 가져가지 않음)
    rk_arr = shops["rk"].to_numpy()
    _, nn = cKDTree(sxy).query(cxy)
    region = rk_arr[nn]

    # 4-2) 가장 가까운 지구대·파출소까지 거리 -----------------------------------------
    pol = pd.read_csv(POLICE_CSV, encoding="utf-8-sig").dropna(subset=["lon", "lat"]).reset_index(drop=True)
    d_pol, _ = cKDTree(to_xy(pol["lon"], pol["lat"])).query(cxy)
    police_bonus = POLICE_BONUS[0] * np.clip(1 - d_pol / POLICE_BONUS[1], 0, 1)
    print(f"지구대·파출소 {len(pol):,}곳 사용, 칸 중심에서 가장 가까운 곳까지 중앙값 {np.median(d_pol):.0f}m")

    # 5) 점수 = 구 기본점수 + 인프라 가산점 --------------------------------------
    base = pd.read_csv(BASE_CSV, encoding="utf-8-sig", index_col=0)["기본치안점수"]
    base_score = pd.Series(region).map(base).to_numpy(dtype=float)
    bonus = (np.minimum(n_cs, BONUS["편의점"][1]) * BONUS["편의점"][0]
             + np.minimum(n_med, BONUS["의원약국"][1]) * BONUS["의원약국"][0]
             + np.minimum(n_cctv, BONUS["CCTV"][1]) * BONUS["CCTV"][0]
             + police_bonus)
    score = np.clip(base_score + bonus, 0, 100)

    df = pd.DataFrame({"i": cell_i, "j": cell_j, "lon": c_lon, "lat": c_lat, "구": region,
                       "기본점수": base_score, "가산점": bonus, "점수": score,
                       "편의점": n_cs, "의원약국": n_med, "CCTV": n_cctv, "관서거리m": np.round(d_pol)})
    miss = df["점수"].isna()
    print(f"구 점수가 없어 제외한 칸: {miss.sum():,} ({miss.mean()*100:.1f}%)")
    df = df[~miss].reset_index(drop=True)
    df["점수"] = df["점수"].round(1)
    df["등급"] = pd.cut(df["점수"], bins=GRADE_BINS, labels=GRADE_LABELS, right=True).astype(str)
    df.drop(columns=["i", "j"]).round({"lon": 5, "lat": 5, "기본점수": 1, "가산점": 1}) \
      .to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print("등급별 칸 수:", df["등급"].value_counts().reindex(GRADE_LABELS).fillna(0).astype(int).to_dict())

    # 6) 지도 HTML 만들기 --------------------------------------------------------
    names = sorted(df["구"].unique())
    nid = {n: k for k, n in enumerate(names)}
    cent = df.groupby("구")[["lat", "lon"]].mean()
    regions = [{"n": n, "lat": round(float(cent.loc[n, "lat"]), 4), "lon": round(float(cent.loc[n, "lon"]), 4),
                "s": round(float(base[n]), 1)} for n in names]

    def b64(arr, dtype):
        return base64.b64encode(np.asarray(arr).astype(dtype).tobytes()).decode()

    def pts(ll):   # (경도, 위도) 배열 -> 1e-5도 단위 정수로 바꿔 base64 (경도, 위도 번갈아)
        return base64.b64encode(np.round(np.asarray(ll) * 1e5).astype("<u4").tobytes()).decode()

    cfg = {"LON0": LON0, "LAT0": LAT0, "DLON": DLON, "DLAT": DLAT, "GRID_MIN_ZOOM": GRID_MIN_ZOOM,
           "RADIUS": RADIUS_M, "CELL": CELL_M, "MLON": M_PER_DEG_LON, "MLAT": M_PER_DEG_LAT,
           "BONUS": BONUS, "BINS": GRADE_BINS[1:-1], "LABELS": GRADE_LABELS, "CLICK_MIN_ZOOM": CLICK_MIN_ZOOM}
    cfg["POLICE_BONUS"] = list(POLICE_BONUS)
    police_js = [[round(float(r.lon), 5), round(float(r.lat), 5), (r.관서명 if r.구분 == "경찰서" else f"{r.관서명} {r.구분}"), int(str(r.방식).startswith("4"))]
                 for r in pol.itertuples()]
    html = HTML.replace("__CFG__", json.dumps(cfg, ensure_ascii=False))
    html = html.replace("__POLICE__", json.dumps(police_js, ensure_ascii=False))
    html = (html.replace("__CS__", pts(shops.loc[is_cs, ["경도", "위도"]].to_numpy()))
                .replace("__MED__", pts(shops.loc[is_med, ["경도", "위도"]].to_numpy()))
                .replace("__CCTVP__", pts(cc[["WGS84경도", "WGS84위도"]].to_numpy())))
    html = (html.replace("__REGIONS__", json.dumps(regions, ensure_ascii=False))
                .replace("__I__", b64(df["i"], "<u2")).replace("__J__", b64(df["j"], "<u2"))
                .replace("__S__", b64((df["점수"] * 10).round(), "<u2"))
                .replace("__A__", b64(df["편의점"].clip(0, 255), "u1"))
                .replace("__B__", b64(df["의원약국"].clip(0, 255), "u1"))
                .replace("__C__", b64(df["CCTV"].clip(0, 255), "u1"))
                .replace("__R__", b64(df["구"].map(nid), "u1")))
    open(OUT_HTML, "w", encoding="utf-8").write(html)
    print(f"저장: {OUT_HTML} ({len(html)/1e6:.1f}MB), {OUT_CSV} | 총 {time.time()-t0:.0f}s")


HTML = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>치안 점수 확인 지도 (프로토타입)</title>
<style>
html,body{height:100%;margin:0;font-family:system-ui,"Malgun Gothic",sans-serif;background:#eaeee6}
#map,#fb{position:absolute;top:0;left:0;right:0;bottom:0}
#fb{display:none;cursor:grab;touch-action:none}
.panel{position:absolute;z-index:1000;top:10px;right:10px;width:290px;max-height:calc(100% - 30px);overflow:auto;background:#fff;
  padding:12px 14px;border-radius:8px;box-shadow:0 1px 6px rgba(0,0,0,.35);font-size:13px;line-height:1.5}
.panel select,.panel button{width:100%;margin:4px 0;padding:4px}
.zoomrow{display:none;gap:6px}.zoomrow button{margin:4px 0}
.score{font-size:30px;font-weight:700;line-height:1.1}
.badge{display:inline-block;padding:1px 9px;border-radius:10px;font-size:13px;font-weight:600;vertical-align:middle;margin-left:6px;color:#222}
.sw{display:inline-block;width:11px;height:11px;border-radius:50%;vertical-align:middle;margin-right:5px;border:1px solid #666}
.sq{display:inline-block;width:13px;height:13px;vertical-align:middle;margin-right:5px;border:1px solid #888}
.row{display:flex;justify-content:space-between}
.note{color:#555;font-size:11.5px;margin-top:8px}
#status{color:#444;font-size:11.5px;margin:2px 0 4px}
#warn{color:#c53030;font-size:12px}
hr{border:0;border-top:1px solid #ddd;margin:9px 0}
</style></head>
<body>
<div id="map"></div>
<canvas id="fb"></canvas>
<div class="panel">
  <b>치안 점수 확인</b>
  <div id="status">지도 불러오는 중…</div>
  <select id="sel"><option value="">지역 바로가기…</option></select>
  <select id="basemap" title="배경지도"></select>
  <button id="fbbtn" style="display:none">지도 이미지 없이 보기</button>
  <div class="zoomrow" id="zoomrow"><button id="zin">＋ 확대</button><button id="zout">－ 축소</button></div>
  <div id="warn"></div>
  <div id="result">지도를 확대한 뒤, 확인하고 싶은 위치를 눌러 주세요.</div>
  <hr>
  <label id="gridrow"><input type="checkbox" id="gridchk"> (참고) 점수 격자 전체 보기</label>
  <div id="legend" style="margin-top:6px"></div>
  <div class="note">점수 = 구 기본치안점수(범죄 통계) + 반경 <span id="r"></span>m 안 편의점·의원·약국·CCTV와 가장 가까운 경찰서·파출소·지구대 거리 가산점.
  전국 상대 비교이며 절대적인 안전을 뜻하지 않습니다. 지구대·파출소 좌표 일부는 근사값이고, 경찰서(본서) 목록은 2023년 기준입니다. 가산점 가중치는 임시값입니다.
  건물의 종류나 층, 공동현관 같은 건물 자체의 안전은 반영하지 못합니다.</div>
  <details style="margin-top:8px"><summary style="cursor:pointer;font-size:12px"><b>데이터 출처</b></summary>
  <div class="note" style="margin-top:4px">
  · 범죄: 경찰청 범죄 발생 지역별 통계(2025년), 세대수: 행정안전부 주민등록(2025.12)<br>
  · 편의점·의원·약국: 소상공인시장진흥공단 상가(상권)정보(2026.09)<br>
  · CCTV: 행정안전부 CCTV정보 표준데이터. 전국 자치단체가 관리하는 실외 공공 CCTV를 같은 서식으로 취합한 자료로, 관리기관·설치목적·주소와 위경도·카메라 대수 등이 들어 있습니다. 이 화면에서는 설치목적이 생활방범·어린이보호·다목적·차량방범인 CCTV만 셉니다(교통단속, 쓰레기단속 등은 제외). 지자체가 목적을 다르게 올렸거나 자료가 없으면 실제보다 적게 나올 수 있습니다.<br>
  · 경찰관서: 경찰청 지구대·파출소 주소 현황(2025.12.31), 경찰서 명칭 및 주소(2023.06.27). 주소를 좌표로 바꿔 사용했습니다.<br>
  · 배경 지도: OpenStreetMap, CARTO, Esri (인터넷 연결 시)
  </div></details>
</div>
<script>
const CFG = __CFG__;
const REGIONS = __REGIONS__;
const POLICE = __POLICE__;   // [경도, 위도, 이름, 근사여부]
const $=id=>document.getElementById(id);
function status(m){$('status').textContent=m;}
function warn(m){$('warn').innerHTML=m||'';}
window.addEventListener('error',e=>{status('⚠ 오류: '+e.message);});

function dec(b64,T){const s=atob(b64),u=new Uint8Array(s.length);for(let k=0;k<s.length;k++)u[k]=s.charCodeAt(k);return new T(u.buffer);}
const I=dec("__I__",Uint16Array), J=dec("__J__",Uint16Array), S=dec("__S__",Uint16Array),
      A=dec("__A__",Uint8Array), B=dec("__B__",Uint8Array), C=dec("__C__",Uint8Array), R=dec("__R__",Uint8Array);
const index=new Map();
for(let k=0;k<I.length;k++) index.set(J[k]*10000+I[k],k);

const toX=lon=>(lon-127.5)*CFG.MLON, toY=lat=>(lat-36)*CFG.MLAT;
const BK=300;   // 버킷 크기(m). 반경(300m) 이상이어야 주변 3x3 버킷만 보면 됨
function loadPts(b64){
  const a=dec(b64,Uint32Array), n=a.length/2;
  const P={n,lon:new Float64Array(n),lat:new Float64Array(n),x:new Float64Array(n),y:new Float64Array(n),b:new Map()};
  for(let k=0;k<n;k++){
    P.lon[k]=a[2*k]/1e5; P.lat[k]=a[2*k+1]/1e5; P.x[k]=toX(P.lon[k]); P.y[k]=toY(P.lat[k]);
    const key=(Math.floor(P.x[k]/BK)+2000)*10000+(Math.floor(P.y[k]/BK)+2000);
    let arr=P.b.get(key); if(!arr){arr=[];P.b.set(key,arr);} arr.push(k);
  }
  return P;
}
const PTS={cs:loadPts("__CS__"), med:loadPts("__MED__"), cctv:loadPts("__CCTVP__")};
function near(P,x,y,r){
  const bx=Math.floor(x/BK)+2000, by=Math.floor(y/BK)+2000, out=[];
  for(let dx=-1;dx<=1;dx++)for(let dy=-1;dy<=1;dy++){
    const arr=P.b.get((bx+dx)*10000+by+dy); if(!arr) continue;
    for(const k of arr){const ex=P.x[k]-x, ey=P.y[k]-y; if(ex*ex+ey*ey<=r*r) out.push(k);}
  }
  return out;
}
// 눌린 위치에서 가장 가까운 점수 칸(최대 6칸=1.5km)의 구를 그 위치의 구로 사용
function regionAt(lon,lat){
  const i=Math.floor((lon-CFG.LON0)/CFG.DLON), j=Math.floor((lat-CFG.LAT0)/CFG.DLAT);
  let best=-1,bd=1e18;
  for(let dj=-6;dj<=6;dj++)for(let di=-6;di<=6;di++){
    const k=index.get((j+dj)*10000+(i+di)); if(k===undefined) continue;
    const d=di*di+dj*dj; if(d<bd){bd=d;best=k;}
  }
  return best<0?null:REGIONS[R[best]];
}
function nearestPolice(x,y){
  let bi=-1,bd=1e18;
  for(let k=0;k<POLICE.length;k++){const ex=toX(POLICE[k][0])-x, ey=toY(POLICE[k][1])-y, d=ex*ex+ey*ey; if(d<bd){bd=d;bi=k;}}
  return bi<0?null:{p:POLICE[bi],dist:Math.sqrt(bd)};
}
const fmtDist=d=>d<1000?Math.round(d)+'m':(d/1000).toFixed(1)+'km';
function evaluate(lon,lat){
  const reg=regionAt(lon,lat); if(!reg) return null;
  const x=toX(lon), y=toY(lat), r=CFG.RADIUS;
  const hit={cs:near(PTS.cs,x,y,r), med:near(PTS.med,x,y,r), cctv:near(PTS.cctv,x,y,r)};
  const bn=(n,[w,cap])=>Math.min(n,cap)*w;
  const bonus={cs:bn(hit.cs.length,CFG.BONUS['편의점']), med:bn(hit.med.length,CFG.BONUS['의원약국']), cctv:bn(hit.cctv.length,CFG.BONUS['CCTV'])};
  const pol=nearestPolice(x,y);
  bonus.pol=pol?CFG.POLICE_BONUS[0]*Math.max(0,Math.min(1,1-pol.dist/CFG.POLICE_BONUS[1])):0;
  const total=bonus.cs+bonus.med+bonus.cctv+bonus.pol;
  const score=Math.max(0,Math.min(100,reg.s+total));
  return {reg,hit,bonus,total,pol,score:Math.round(score*10)/10};
}
const COLORS=['#d73027','#fc8d59','#fee08b','#91cf60','#1a9850'];
function gradeIdx(s){for(let k=0;k<CFG.BINS.length;k++) if(s<=CFG.BINS[k]) return k; return CFG.BINS.length;}
const DOTCOL={cs:'#3182ce',med:'#38a169',cctv:'#805ad5',pol:'#dd6b20'};
function resultHTML(out){
  if(!out) return '<br>이 근처는 점수를 계산할 수 있는 데이터가 없습니다.<br><span class="note">(상가가 거의 없는 지역이거나, 구 기준이 아직 정리되지 않은 지역)</span>';
  const g=gradeIdx(out.score), f=v=>(v>0?'+':'')+v.toFixed(1);
  return `<div style="margin-top:6px">${out.reg.n}</div>`+
    `<div><span class="score">${out.score}</span><span class="badge" style="background:${COLORS[g]}">${CFG.LABELS[g]}</span></div><hr>`+
    `<div class="row"><span>구 기본치안점수</span><b>${out.reg.s}</b></div>`+
    `<div class="row"><span><span class="sw" style="background:${DOTCOL.cs}"></span>편의점 ${out.hit.cs.length}곳</span><b>${f(out.bonus.cs)}</b></div>`+
    `<div class="row"><span><span class="sw" style="background:${DOTCOL.med}"></span>의원·약국 ${out.hit.med.length}곳</span><b>${f(out.bonus.med)}</b></div>`+
    `<div class="row"><span><span class="sw" style="background:${DOTCOL.cctv}"></span>CCTV ${out.hit.cctv.length}대</span><b>${f(out.bonus.cctv)}</b></div>`+
    `<div class="row"><span><span class="sw" style="background:${DOTCOL.pol}"></span>가까운 경찰서·파출소·지구대</span><b>${f(out.bonus.pol)}</b></div>`+
    `<div class="note" style="margin:0 0 4px 16px">${out.pol?`${out.pol.p[2]} · ${fmtDist(out.pol.dist)}${out.pol.p[3]?' (위치 근사)':''}`:'정보 없음'}</div>`+
    `<div class="note">인프라는 반경 ${CFG.RADIUS}m 안 기준 · 가산점은 항목별 상한이 있습니다. 경찰관서는 ${CFG.POLICE_BONUS[1]/1000}km 이상 멀면 가산점이 없습니다.</div>`;
}

/* ===== 공통 화면 ===== */
$('r').textContent=CFG.RADIUS;
const rng=[`${CFG.BINS[0]}점 이하`,`${CFG.BINS[0]+1}~${CFG.BINS[1]}점`,`${CFG.BINS[1]+1}~${CFG.BINS[2]}점`,`${CFG.BINS[2]+1}~${CFG.BINS[3]}점`,`${CFG.BINS[3]}점 초과`];
$('legend').innerHTML=CFG.LABELS.map((l,k)=>`<div><span class="sq" style="background:${COLORS[k]}"></span>${l} (${rng[k]})</div>`).join('');
let goTo=()=>{};
REGIONS.forEach((r,k)=>{const o=document.createElement('option');o.value=k;o.textContent=r.n;$('sel').appendChild(o);});
$('sel').onchange=()=>{const v=$('sel').value; if(v==='') return; const r=REGIONS[+v]; goTo(r.lat,r.lon,14);};

let scoresOn=false, gridHook=()=>{}, fbRef=null;
$('gridchk').onchange=ev=>{scoresOn=ev.target.checked; gridHook(scoresOn); if(fbRef&&fbRef.active) fbRef.redraw();};

/* ===== 지도 이미지 없이 보기(간이): 우리 데이터만 캔버스에 그림 ===== */
function makeFallback(){
  const cv=$('fb'), ctx=cv.getContext('2d');
  const view={lon:127.8,lat:36.4,z:7}; let W=0,H=0,sel=null,drag=null,active=false;
  const S0=z=>256*Math.pow(2,z);
  const mx=lon=>(lon+180)/360, my=lat=>{const r=lat*Math.PI/180; return (1-Math.log(Math.tan(r)+1/Math.cos(r))/Math.PI)/2;};
  const inv=(x,y)=>[x*360-180, Math.atan(Math.sinh(Math.PI*(1-2*y)))*180/Math.PI];
  const N=I.length, CX=new Float64Array(N), CY=new Float64Array(N), GI=new Uint8Array(N);
  for(let k=0;k<N;k++){CX[k]=mx(CFG.LON0+(I[k]+0.5)*CFG.DLON); CY[k]=my(CFG.LAT0+(J[k]+0.5)*CFG.DLAT); GI[k]=gradeIdx(S[k]/10);}
  const RX=REGIONS.map(r=>mx(r.lon)), RY=REGIONS.map(r=>my(r.lat));
  const mpp=()=>40075016.686*Math.cos(view.lat*Math.PI/180)/S0(view.z);
  function geo(x,y){const s=S0(view.z); return inv((mx(view.lon)*s-W/2+x)/s,(my(view.lat)*s-H/2+y)/s);}
  function draw(){
    if(!active) return;
    const s=S0(view.z), ox=mx(view.lon)*s-W/2, oy=my(view.lat)*s-H/2, m=mpp(), size=Math.max(1.6,CFG.CELL/m);
    ctx.globalAlpha=1; ctx.fillStyle='#eaeee6'; ctx.fillRect(0,0,W,H);
    ctx.globalAlpha=0.9;
    for(let k=0;k<N;k++){const x=CX[k]*s-ox, y=CY[k]*s-oy; if(x<-size||y<-size||x>W+size||y>H+size) continue; ctx.fillStyle=scoresOn?COLORS[GI[k]]:'#c3c9bd'; ctx.fillRect(x-size/2,y-size/2,size,size);}
    ctx.globalAlpha=1;
    if(view.z>=8){ctx.font='12px sans-serif'; ctx.fillStyle='#333'; ctx.textAlign='center';
      for(let k=0;k<REGIONS.length;k++){const x=RX[k]*s-ox, y=RY[k]*s-oy; if(x<0||y<0||x>W||y>H) continue; ctx.fillText(REGIONS[k].n,x,y);} }
    if(sel&&sel.out){
      const pxy=(lon,lat)=>[mx(lon)*s-ox,my(lat)*s-oy], c=pxy(sel.lon,sel.lat);
      ctx.beginPath(); ctx.arc(c[0],c[1],CFG.RADIUS/m,0,Math.PI*2); ctx.fillStyle='rgba(43,108,176,.07)'; ctx.fill(); ctx.strokeStyle='#2b6cb0'; ctx.lineWidth=1.5; ctx.stroke();
      const dots=(P,ids,col)=>{ctx.fillStyle=col; for(const k of ids){const p=pxy(P.lon[k],P.lat[k]); ctx.beginPath(); ctx.arc(p[0],p[1],4,0,Math.PI*2); ctx.fill(); ctx.strokeStyle='#fff'; ctx.lineWidth=1; ctx.stroke();}};
      dots(PTS.cs,sel.out.hit.cs,DOTCOL.cs); dots(PTS.med,sel.out.hit.med,DOTCOL.med); dots(PTS.cctv,sel.out.hit.cctv,DOTCOL.cctv);
      if(sel.out.pol){const p=pxy(sel.out.pol.p[0],sel.out.pol.p[1]); ctx.setLineDash([4,4]); ctx.strokeStyle=DOTCOL.pol; ctx.beginPath(); ctx.moveTo(c[0],c[1]); ctx.lineTo(p[0],p[1]); ctx.stroke(); ctx.setLineDash([]);
        ctx.fillStyle=DOTCOL.pol; ctx.beginPath(); ctx.arc(p[0],p[1],7,0,Math.PI*2); ctx.fill(); ctx.strokeStyle='#fff'; ctx.lineWidth=2; ctx.stroke();}
      ctx.fillStyle='#e53e3e'; ctx.beginPath(); ctx.arc(c[0],c[1],7,0,Math.PI*2); ctx.fill(); ctx.strokeStyle='#fff'; ctx.lineWidth=2; ctx.stroke();
    }
  }
  function resize(){W=cv.width=window.innerWidth; H=cv.height=window.innerHeight; draw();}
  function zoomAt(x,y,dz){const g=geo(x,y); view.z=Math.max(5,Math.min(18,view.z+dz)); const s=S0(view.z);
    const cx=mx(g[0])*s-(x-W/2), cy=my(g[1])*s-(y-H/2); const c=inv(cx/s,cy/s); view.lon=c[0]; view.lat=c[1]; draw();}
  function clickAt(x,y){
    const g=geo(x,y);
    if(view.z<CFG.CLICK_MIN_ZOOM){ $('result').innerHTML='지도를 조금 더 확대한 뒤 위치를 눌러 주세요.'; return; }
    const out=evaluate(g[0],g[1]); sel={lon:g[0],lat:g[1],out}; $('result').innerHTML=resultHTML(out); draw();
  }
  cv.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY,lon:view.lon,lat:view.lat,moved:false}; cv.setPointerCapture(e.pointerId); cv.style.cursor='grabbing';});
  cv.addEventListener('pointermove',e=>{ if(!drag) return; const dx=e.clientX-drag.x, dy=e.clientY-drag.y; if(Math.abs(dx)+Math.abs(dy)>4) drag.moved=true;
    if(drag.moved){const s=S0(view.z); const c=inv((mx(drag.lon)*s-dx)/s,(my(drag.lat)*s-dy)/s); view.lon=c[0]; view.lat=c[1]; draw();}});
  cv.addEventListener('pointerup',e=>{const d=drag; drag=null; cv.style.cursor='grab'; if(d&&!d.moved) clickAt(e.clientX,e.clientY);});
  cv.addEventListener('wheel',e=>{e.preventDefault(); zoomAt(e.clientX,e.clientY,-e.deltaY*0.0015);},{passive:false});
  window.addEventListener('resize',resize);
  $('zin').onclick=()=>zoomAt(W/2,H/2,1); $('zout').onclick=()=>zoomAt(W/2,H/2,-1);
  return {
    show(){active=true; cv.style.display='block'; $('zoomrow').style.display='flex'; $('basemap').style.display='none'; resize();},
    hide(){active=false; cv.style.display='none'; $('zoomrow').style.display='none'; $('basemap').style.display='';},
    redraw(){draw();},
    goTo(lat,lon,z){view.lat=lat; view.lon=lon; view.z=z; draw();},
    get active(){return active;}
  };
}

/* ===== Leaflet 지도 ===== */
const CDNS=[['unpkg','https://unpkg.com/leaflet@1.9.4/dist/'],['jsDelivr','https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/'],['cdnjs','https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/']];
function loadOne(base){return new Promise((ok,no)=>{
  const css=document.createElement('link'); css.rel='stylesheet'; css.href=base+'leaflet.css';
  const js=document.createElement('script'); js.src=base+'leaflet.js';
  let cssOk=false,jsOk=false; const t=setTimeout(()=>no(new Error('시간 초과')),7000);
  const done=()=>{if(cssOk&&jsOk){clearTimeout(t); typeof L!=='undefined'?ok():no(new Error('L 없음'));}};
  css.onload=()=>{cssOk=true;done();}; css.onerror=()=>{clearTimeout(t);no(new Error('css 실패'));};
  js.onload=()=>{jsOk=true;done();}; js.onerror=()=>{clearTimeout(t);no(new Error('js 실패'));};
  document.head.appendChild(css); document.head.appendChild(js);
});}
async function loadLeaflet(){
  const fails=[];
  for(const [name,base] of CDNS){
    status('지도 라이브러리 불러오는 중… ('+name+')');
    try{await loadOne(base); return name;}catch(e){fails.push(name+': '+e.message);}
  }
  throw new Error(fails.join(' / '));
}

function startLeaflet(src){
  const map=L.map('map',{center:[36.4,127.8],zoom:7,minZoom:6,maxZoom:19});
  const BASEMAPS={
    'CARTO 밝은 지도':['https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png',{subdomains:'abcd',maxZoom:19,attribution:'© OpenStreetMap contributors © CARTO'}],
    'OpenStreetMap':['https://tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'© OpenStreetMap contributors'}],
    'Esri 도로 지도':['https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}',{maxZoom:19,attribution:'Tiles © Esri'}]
  };
  let baseLayer=null, tOk=0, tErr=0, baseName='';
  function upd(){
    status(`지도 엔진: Leaflet(${src}) · ${baseName} 이미지 성공 ${tOk} / 실패 ${tErr}`);
    warn(tErr>=4&&tOk===0?'⚠ 배경 지도 이미지를 불러오지 못했습니다. “배경지도”에서 다른 지도를 고르거나 아래 “지도 이미지 없이 보기”를 눌러 보세요.':'');
  }
  function setBase(name){
    if(baseLayer) map.removeLayer(baseLayer);
    tOk=0; tErr=0; baseName=name; upd();
    const [url,opt]=BASEMAPS[name]; baseLayer=L.tileLayer(url,opt);
    baseLayer.on('tileload',()=>{tOk++;upd();}); baseLayer.on('tileerror',()=>{tErr++;upd();});
    baseLayer.addTo(map); baseLayer.bringToBack();
  }
  Object.keys(BASEMAPS).forEach(n=>{const o=document.createElement('option');o.value=n;o.textContent=n;$('basemap').appendChild(o);});
  $('basemap').onchange=()=>setBase($('basemap').value);
  setBase(Object.keys(BASEMAPS)[0]);

  const selLayer=L.layerGroup().addTo(map);
  function dots(P,ids,color){ids.forEach(k=>L.circleMarker([P.lat[k],P.lon[k]],{radius:4,color:'#fff',weight:1,fillColor:color,fillOpacity:.95}).addTo(selLayer));}
  map.on('click',e=>{
    selLayer.clearLayers();
    if(map.getZoom()<CFG.CLICK_MIN_ZOOM){$('result').innerHTML='지도를 조금 더 확대한 뒤 위치를 눌러 주세요.';return;}
    const out=evaluate(e.latlng.lng,e.latlng.lat);
    L.circle(e.latlng,{radius:CFG.RADIUS,color:'#2b6cb0',weight:1.5,fillOpacity:.06}).addTo(selLayer);
    L.circleMarker(e.latlng,{radius:7,color:'#fff',weight:2,fillColor:'#e53e3e',fillOpacity:1}).addTo(selLayer);
    $('result').innerHTML=resultHTML(out); if(!out) return;
    if(out.pol){
      L.polyline([e.latlng,[out.pol.p[1],out.pol.p[0]]],{color:DOTCOL.pol,weight:2,dashArray:'4 4'}).addTo(selLayer);
      L.circleMarker([out.pol.p[1],out.pol.p[0]],{radius:7,color:'#fff',weight:2,fillColor:DOTCOL.pol,fillOpacity:1}).bindTooltip(out.pol.p[2]).addTo(selLayer);
    }
    dots(PTS.cs,out.hit.cs,DOTCOL.cs); dots(PTS.med,out.hit.med,DOTCOL.med); dots(PTS.cctv,out.hit.cctv,DOTCOL.cctv);
  });

  // (참고) 점수 격자 전체 보기: 기본은 꺼짐
  const GridLayer=L.GridLayer.extend({
    createTile:function(coords){
      const size=this.getTileSize(), tile=L.DomUtil.create('canvas','leaflet-tile');
      tile.width=size.x; tile.height=size.y;
      const ctx=tile.getContext('2d'), ox=coords.x*size.x, oy=coords.y*size.y;
      const nw=map.unproject(L.point(ox,oy),coords.z), se=map.unproject(L.point(ox+size.x,oy+size.y),coords.z);
      const i0=Math.floor((nw.lng-CFG.LON0)/CFG.DLON), i1=Math.floor((se.lng-CFG.LON0)/CFG.DLON);
      const j0=Math.floor((se.lat-CFG.LAT0)/CFG.DLAT), j1=Math.floor((nw.lat-CFG.LAT0)/CFG.DLAT);
      for(let j=j0;j<=j1;j++){for(let i=i0;i<=i1;i++){
        const k=index.get(j*10000+i); if(k===undefined) continue;
        const a=map.project(L.latLng(CFG.LAT0+(j+1)*CFG.DLAT,CFG.LON0+i*CFG.DLON),coords.z);
        const b=map.project(L.latLng(CFG.LAT0+j*CFG.DLAT,CFG.LON0+(i+1)*CFG.DLON),coords.z);
        ctx.fillStyle=COLORS[gradeIdx(S[k]/10)]; ctx.fillRect(a.x-ox,a.y-oy,b.x-a.x+0.6,b.y-a.y+0.6);
      }}
      return tile;
    }
  });
  const grid=new GridLayer({minZoom:CFG.GRID_MIN_ZOOM,maxZoom:19,opacity:0.55,tileSize:256});
  gridHook=on=>{on?grid.addTo(map):map.removeLayer(grid);};

  // 간이 보기 전환 버튼
  const fb=makeFallback(); fbRef=fb; $('fbbtn').style.display='';
  goTo=(lat,lon,z)=>fb.active?fb.goTo(lat,lon,z):map.setView([lat,lon],z);
  $('fbbtn').onclick=()=>{
    if(fb.active){fb.hide(); $('map').style.display=''; map.invalidateSize(); $('fbbtn').textContent='지도 이미지 없이 보기'; upd();}
    else{$('map').style.display='none'; fb.show(); $('fbbtn').textContent='지도 이미지 보기'; status('간이 보기(지도 이미지 없음): 회색 칸은 점수를 계산할 수 있는 생활권입니다.');}
  };
}

function startFallback(why){
  const fb=makeFallback(); fbRef=fb; fb.show();
  goTo=(lat,lon,z)=>fb.goTo(lat,lon,z);
  status('지도 라이브러리를 불러오지 못해 간이 보기(지도 이미지 없음)로 표시 중입니다. 회색 칸은 점수를 계산할 수 있는 생활권입니다.');
  warn('원인: '+why+'<br>인터넷 연결이나 방화벽을 확인하거나, 이 파일이 있는 폴더에서 <code>python -m http.server 8000</code> 실행 후 <code>localhost:8000/safety_map.html</code> 로 열어 보세요.');
}

loadLeaflet().then(startLeaflet).catch(e=>startFallback(e.message));
</script>
</body></html>
"""

if __name__ == "__main__":
    main()
