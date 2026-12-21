"""Modern USGS Water Data API v1 adapter (daily data, metadata, chart-ready station IDs)."""
from __future__ import annotations
import math
import os
from urllib.parse import urljoin, urlsplit, parse_qs
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = "https://api.waterdata.usgs.gov/ogcapi/v1/collections"
SOURCE_URL = "https://api.waterdata.usgs.gov/docs/ogcapi/"
DAILY_FILTER = {"parameter_code": "00060", "statistic_id": "00003"}
CATALOG_FILTER = {**DAILY_FILTER, "computation_period_identifier": "Daily"}


def station_identifier(site):
    site = str(site).strip().removeprefix("USGS-")
    if not site.isdigit() or not 8 <= len(site) <= 15:
        raise ValueError("Enter a valid numeric USGS station ID, preserving leading zeros.")
    return "USGS-"+site


def _session():
    session = requests.Session()
    policy = Retry(total=2, connect=2, read=2, status=2, backoff_factor=1,
                   status_forcelist=(429,500,502,503,504),
                   allowed_methods=frozenset({"GET"}), respect_retry_after_header=False)
    session.mount("https://", HTTPAdapter(max_retries=policy))
    return session


def features(collection, params, api_key=None, page_limit=150):
    """Read all pages; do not silently truncate when a continuation is returned."""
    key = (api_key or os.getenv("USGS_API_KEY", "")).strip()
    url = f"{ROOT}/{collection}/items"
    params = {**params, "f":"json", "limit":1000}
    rows, seen = [], set()
    with _session() as session:
        for _ in range(page_limit):
            query = dict(params)
            if key and "api_key" not in parse_qs(urlsplit(url).query):
                query["api_key"] = key
            try:
                response = session.get(url, params=query, timeout=(12,45),
                                       headers={"Accept":"application/geo+json, application/json",
                                                "User-Agent":"HydroForecast/1.5.0"})
            except requests.RequestException:
                raise ValueError("USGS Water Data service is temporarily unavailable. Retry later.") from None
            if response.status_code == 429:
                raise ValueError("USGS rate limit reached. Configure USGS_API_KEY or retry later.")
            if not response.ok:
                raise ValueError(f"USGS Water Data API returned HTTP {response.status_code}. Check the station or date range.")
            try:
                doc = response.json()
                points = doc["features"]
            except (ValueError, KeyError, TypeError):
                raise ValueError("USGS returned an unexpected response instead of data.") from None
            rows.extend(points)
            nxt = next((l.get("href") for l in doc.get("links",[]) if l.get("rel")=="next"), None)
            if not nxt or not points:
                return rows
            url=urljoin(url,nxt)
            parsed=urlsplit(url)
            if parsed.scheme!="https" or parsed.hostname!="api.waterdata.usgs.gov" or url in seen:
                raise ValueError("Unexpected USGS pagination response.")
            seen.add(url)
            params={}
    raise ValueError("USGS results exceed the safe pagination limit. Use a smaller area or date range.")


def parse_daily(records):
    """Select a single series by valid date count; never mix distinct measurement series."""
    rows=[]
    for f in records:
        p=f.get("properties",{})
        rows.append({"date":p.get("time"), "value":p.get("value"),
                     "series":p.get("time_series_id") or p.get("timeseries_id") or "unspecified",
                     "unit":p.get("unit_of_measure"), "approval":p.get("approval_status",p.get("approvals_status")),
                     "modified":p.get("last_modified") or ""})
    if not rows:
        raise ValueError("No USGS daily mean discharge returned for this station and period.")
    d=pd.DataFrame(rows)
    d["date"]=pd.to_datetime(d.date,errors="coerce",utc=True).dt.tz_convert(None).dt.normalize()
    d["value"]=pd.to_numeric(d.value,errors="coerce").replace([np.inf,-np.inf],np.nan)
    d=d.dropna(subset=["date"])
    if d.empty:
        raise ValueError("No valid USGS observation dates.")
    d["valid"]=d.value.notna() & d.value.ge(0)
    counts=d.loc[d.valid].groupby("series").date.nunique()
    if counts.empty:
        raise ValueError("No usable nonnegative USGS discharge records.")
    selected=counts.sort_values(ascending=False,kind="stable").index[0]
    d=d.loc[d.series==selected].copy()
    unit=d.unit.dropna().astype(str).str.strip()
    # The app's charts use the physical parameter 00060 unit, ft³/s.
    if not unit.empty and not set(unit).issubset({"ft^3/s","ft³/s","ft3/s","cfs"}):
        raise ValueError("The USGS time series does not have the expected discharge unit ft³/s.")
    d["approved"]=d.approval.astype(str).str.contains("Approved",case=False)
    before=len(d)
    d=d.sort_values(["date","valid","approved","modified"]).drop_duplicates("date",keep="last")
    d=d.sort_values("date")
    daily=d.set_index("date").value.rename("observed")
    info={"usgs_api_version":"v1", "usgs_parameter_code":"00060","usgs_statistic_id":"00003",
          "usgs_time_series_id":str(selected),"usgs_returned_series":int(len(counts)),
          "usgs_duplicate_records_removed":int(before-len(d)),
          "usgs_not_marked_approved":int((~d.approved).sum()),"usgs_source_url":SOURCE_URL}
    return daily, info


def usgs_daily(site,start,end,api_key=None):
    return parse_daily(features("daily",{"monitoring_location_id":station_identifier(site),
        **DAILY_FILTER, "time":f"{pd.Timestamp(start).date()}/{pd.Timestamp(end).date()}"},api_key))


def _location(feature):
    p=feature.get("properties",{})
    c=(feature.get("geometry") or {}).get("coordinates")
    ident=p.get("monitoring_location_number") or str(p.get("id",feature.get("id",""))).removeprefix("USGS-")
    if not c or len(c)<2 or not ident.isdigit():
        return None
    return {"id":ident,"name":p.get("monitoring_location_name") or ident,
            "lat":float(c[1]),"lon":float(c[0]),
            "drain_area_va":p.get("drainage_area"),"alt_va":p.get("altitude"),
            "alt_datum_cd":p.get("vertical_datum"),"huc_cd":p.get("hydrologic_unit_code"),
            "site_tp_cd":p.get("site_type_code")}


def station_metadata(site,api_key=None):
    ident=station_identifier(site)
    locations=features("monitoring-locations",{"id":ident},api_key)
    records=[x for f in locations if (x:=_location(f)) is not None and x["id"]==ident.removeprefix("USGS-")]
    if not records:
        raise ValueError("USGS monitoring station not found.")
    result=records[0]
    # The catalog is optional, as in the existing app. Failure does not
    # invalidate the station metadata itself.
    try:
        cat=features("time-series-metadata",{"monitoring_location_id":ident,**CATALOG_FILTER},api_key)
        props=[f.get("properties",{}) for f in cat]
        begins=[str(p.get("begin") or p.get("start"))[:10] for p in props if p.get("begin") or p.get("start")]
        ends=[str(p.get("end"))[:10] for p in props if p.get("end")]
        if begins: result["record_start"]=min(begins)
        if ends: result["record_end"]=max(ends)
        result["daily_discharge_series"]=len(props)
    except ValueError:
        pass
    return result


def _distance(lat,lon,y,x):
    a,b=map(math.radians,(lat,y))
    dlat=b-a; dlon=math.radians(x-lon)
    return 6371.0088*2*math.asin(math.sqrt(min(1,math.sin(dlat/2)**2+
                         math.cos(a)*math.cos(b)*math.sin(dlon/2)**2)))


def nearby_stations(lat,lon,api_key=None):
    """Discover actual daily mean discharge catalog entries in the original ±0.5° box."""
    if not -90<=lat<=90 or not -180<=lon<=180:
        raise ValueError("Invalid search coordinates.")
    lo,hi=max(-90,lat-.5),min(90,lat+.5)
    west,east=lon-.5,lon+.5
    spans=[(west,east)]
    if west<-180: spans=[(west+360,180),(-180,east)]
    elif east>180: spans=[(west,180),(-180,east-360)]
    candidates={}
    for w,e in spans:
        bbox=",".join(f"{n:.5f}" for n in (w,lo,e,hi))
        cat=features("time-series-metadata",{"bbox":bbox,**CATALOG_FILTER},api_key,page_limit=30)
        for f in cat:
            p=f.get("properties",{})
            ident=str(p.get("monitoring_location_id",""))
            c=(f.get("geometry") or {}).get("coordinates")
            if ident.startswith("USGS-") and ident[5:].isdigit() and c and len(c)>=2:
                candidates[ident]=_distance(lat,lon,float(c[1]),float(c[0]))
    # Query official location metadata for the catalog-backed nearest gauges.
    # Batches avoid oversized URLs; exclude non-stream types as the old search did.
    ids=sorted(candidates,key=candidates.get)
    stations=[]
    for offset in range(0,len(ids),25):
        batch=ids[offset:offset+25]
        loc=features("monitoring-locations",{"id":",".join(batch)},api_key,page_limit=5)
        for f in loc:
            item=_location(f)
            if item and item["site_tp_cd"]=="ST" and "USGS-"+item["id"] in candidates:
                stations.append(item)
        if len(stations)>=50:
            break
    return sorted(stations,key=lambda s:_distance(lat,lon,s["lat"],s["lon"]))[:50]
