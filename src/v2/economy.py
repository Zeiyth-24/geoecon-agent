"""Read-only agreement evidence plus optional, dated World Bank snapshots."""
import json
import math
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import httpx

from .corpus import DATA, HOME

NAMES = {
    "IDN": "Indonesia", "JPN": "Japan|Jepang", "USA": "United States|Amerika Serikat|AS|US",
    "CHN": "China|Tiongkok|Cina|RRT", "EUU": "European Union|Uni Eropa|EU|UE",
    "IND": "India", "SGP": "Singapore|Singapura", "MYS": "Malaysia", "KOR": "South Korea|Korea Selatan|Korsel|Rep. of Korea|Republic of Korea",
    "AUS": "Australia", "VNM": "Vietnam|Viet Nam", "THA": "Thailand", "GBR": "United Kingdom|Inggris|UK|Britania Raya",
    "BRA": "Brazil|Brasil", "DEU": "Germany|Jerman", "CAN": "Canada|Kanada", "FRA": "France|Prancis|Perancis",
    "PHL": "Philippines|Filipina", "NZL": "New Zealand|Selandia Baru", "MEX": "Mexico|Meksiko",
}
MACRO = {"NY.GDP.MKTP.CD": "GDP (USD)", "NY.GDP.MKTP.KD.ZG": "GDP growth (%)",
         "NE.EXP.GNFS.ZS": "Exports (% GDP)", "NE.IMP.GNFS.ZS": "Imports (% GDP)",
         "BX.KLT.DINV.WD.GD.ZS": "FDI net inflows (% GDP)"}
SNAPS = HOME / "snapshots"


def name(iso):
    return NAMES[iso].split("|")[0]


def detect(text):
    hits = []
    for iso, aliases in NAMES.items():
        for alias in [iso, *aliases.split("|")]:
            flags = 0 if alias in ("AS", "US", "CAN", "IND") else re.I
            match = re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", text, flags)
            if match:
                hits.append((match.start(), iso))
    return list(dict.fromkeys(iso for _, iso in sorted(hits)))


def countries(query, focus=None, partner=None):
    codes = []
    for value in (focus, partner):
        if value:
            mapped = [iso for iso, aliases in NAMES.items()
                      if value.strip().casefold() in (iso + "|" + aliases).casefold().split("|")]
            if len(mapped) != 1 or mapped[0] in codes:
                raise ValueError(f"Negara tidak dikenal atau berulang: {value}")
            codes.extend(mapped)
    found = detect(query)
    if partner and not focus:
        found = [c for c in found if c != codes[0]]
        if len(found) != 1:
            raise ValueError("Tentukan negara fokus.")
        return found + codes
    if len(codes) < 2:
        codes.extend(c for c in found if c not in codes)
    if not 1 <= len(codes) <= 2:
        raise ValueError("Pilih satu negara fokus dan maksimal satu mitra.")
    return codes


def agreements(isos):
    if len(isos) != 2:
        return []
    a, b = isos
    rows = []
    with duckdb.connect(str(DATA / "geoecon.duckdb"), read_only=True) as db:
        # EU treaty names must match explicitly. A member state alone is not evidence.
        if "EUU" in isos:
            where = "(iso1=? OR iso2=?) AND regexp_matches(rta_name,'^(EU |EC |European Union )')"
            params = [b if a == "EUU" else a] * 2
        else:
            where = "((iso1=? AND iso2=?) OR (iso1=? AND iso2=?))"
            params = [a, b, b, a]
        items = db.execute(f"""
            WITH pairs AS (
              SELECT wbid, min(rta_name) AS treaty, min(year)::int AS first_y, max(year)::int AS last_y
              FROM wb_dta_bilateral WHERE {where} GROUP BY wbid
            )
            SELECT p.wbid, p.treaty, first_y, last_y, a.date_of_entry_into_force_g::date,
                   a.date_of_entry_into_force_s::date, a.status, w.customs,w.gats,w.trips
            FROM pairs p JOIN wb_dta_agreements a ON p.wbid=a.wb_id
            LEFT JOIN wb_dta_wto_plus_ac w ON w.wbid=p.wbid
            ORDER BY last_y DESC, p.wbid LIMIT 8
        """, params).fetchall()
        for wid, treaty, first, last, g, s, status, customs, gats, trips in items:
            facts = [f"Status in dataset: {status}", f"Pair observation years: {first}–{last}"]
            if g:
                facts.append(f"Agreement entry into force (goods): {g}")
            if s:
                facts.append(f"Agreement entry into force (services): {s}")
            facts += [f"DTA {k} flag: {v}" for k, v in zip(("customs", "GATS", "TRIPS"), (customs,gats,trips)) if v is not None]
            rows.append({"id": f"DTA-{wid}", "title": treaty, "body": ". ".join(facts),
                         "source": "World Bank DTA", "section": f"WBID {wid}"})
        depth = db.execute("""
            SELECT DISTINCT d.number,d.name,d.year,i.depth_index FROM desta_dyads d
            JOIN desta_indices i ON d.number::varchar=i.number::varchar
            WHERE ((d.country1=? AND d.country2=?) OR (d.country1=? AND d.country2=?))
            AND i.depth_index IS NOT NULL ORDER BY d.year DESC, d.number LIMIT 5
        """, [name(a),name(b),name(b),name(a)]).fetchall()
        for key, treaty, year, value in depth:
            rows.append({"id": f"DESTA-{key}", "title": treaty, "body": f"Year: {year}. DESTA depth index: {value}.",
                         "source": "DESTA", "section": str(key)})
    return rows


def refresh(iso):
    """Only explicit refresh uses the network. Never send question text."""
    if iso not in NAMES:
        raise ValueError(iso)
    result = {}
    with httpx.Client(timeout=30, trust_env=False, follow_redirects=True) as client:
        for code in MACRO:
            payload = None
            for attempt in range(2):
                try:
                    response = client.get(
                        f"https://api.worldbank.org/v2/country/{iso}/indicator/{code}",
                        params={"format": "json", "mrv": 10},
                    )
                    response.raise_for_status()
                    payload = response.json()
                    break
                except httpx.TimeoutException:
                    if attempt == 1:
                        raise
            if not isinstance(payload, list) or len(payload) != 2 or not isinstance(payload[1], list):
                raise ValueError(f"Respons World Bank tidak valid: {iso}/{code}")
            result[code] = sorted(
                [
                    [int(x["date"]), float(x["value"])]
                    for x in payload[1]
                    if (x.get("countryiso3code") == iso or (iso == "EUU" and x.get("country", {}).get("id") == "EU"))
                    and x["indicator"]["id"] == code
                    and x["value"] is not None
                    and math.isfinite(float(x["value"]))
                ]
            )
    if not any(result.values()):
        raise ValueError(f"Data kosong untuk {iso}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    SNAPS.mkdir(parents=True, exist_ok=True)
    path = SNAPS / f"{iso}-{stamp}.json"
    with tempfile.NamedTemporaryFile(mode="w", dir=SNAPS, delete=False) as out:
        json.dump({"iso": iso, "as_of": stamp, "indicators": result}, out)
    Path(out.name).replace(path)
    return path


def macro_series(iso):
    latest = max(SNAPS.glob(f"{iso}-*.json"), default=None)
    if not latest:
        return {}
    data = json.loads(latest.read_text(encoding="utf-8"))
    if data["iso"] != iso:
        raise ValueError("ISO pada snapshot salah")
    return {
        "iso": iso,
        "country": name(iso),
        "snapshot": latest.name,
        "as_of": data.get("as_of", ""),
        "indicators": data.get("indicators", {}),
    }


def macro(iso, year=None):
    latest = max(SNAPS.glob(f"{iso}-*.json"), default=None)
    if not latest:
        return []
    data = json.loads(latest.read_text(encoding="utf-8"))
    if data["iso"] != iso:
        raise ValueError("ISO pada snapshot salah")
    facts = []
    missing_for_year = []
    full_snapshot = set(MACRO).issubset(data.get("indicators", {}))
    for code, label in MACRO.items():
        series = dict(data["indicators"].get(code, []))
        selected = year or max(series, default=None)
        if selected in series:
            facts.append(f"{label} {selected}: {series[selected]:.4f}")
        elif year is not None and full_snapshot:
            missing_for_year.append(label)
    if not facts:
        return []
    if missing_for_year:
        facts.append(f"Unavailable in WDI {year}: {', '.join(missing_for_year)}")
    return [{"id": f"WB-{iso}", "source": "World Bank WDI", "section": latest.name,
             "title": name(iso), "body": ". ".join(facts)}]
