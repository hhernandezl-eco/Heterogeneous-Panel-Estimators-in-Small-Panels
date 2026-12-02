"""Step 1b - Past vintages of the Internet-use series (WDI Database Archives, World Bank source 57).

Used to anchor the size of the measurement error in the adoption share externally (revision analysis in
12_calibration.py): the same country-year value of 'Individuals using the Internet (% of population)' is compared
across successive releases of the World Development Indicators.  Revisions between releases are a lower bound on the
measurement uncertainty of the series (errors that persist across releases are not revealed by revisions).

Output: data/raw/wdi_vintages_inet.csv  (iso3, year, version, value), appended to download_metadata.json
"""
import json, time, datetime as dt
import requests, pandas as pd
from config import *

API = "https://api.worldbank.org/v2/sources/57/country/{c}/series/IT.NET.USER.ZS/version/{v}/time/all"
VERSIONS = ["201807", "202007", "202212", "202412"]     # one release every ~2 years, 2018-2024


def fetch(version, countries):
    out, page, pages = [], 1, 1
    while page <= pages:
        for attempt in range(5):
            try:
                r = requests.get(API.format(c=";".join(countries), v=version),
                                 params={"format": "json", "per_page": 1000, "page": page}, timeout=120)
                r.raise_for_status()
                js = r.json()
                break
            except Exception as e:
                print("  retry", version, e)
                time.sleep(3)
        else:
            raise RuntimeError(f"could not download version {version}")
        pages = int(js.get("pages", 1))
        for x in js["source"]["data"]:
            var = {v_["concept"]: v_["id"] for v_ in x["variable"]}
            yr = int(var["Time"].replace("YR", ""))
            if x["value"] is not None and 1995 <= yr <= 2024:
                out.append({"iso3": var["Country"], "year": yr, "version": version, "value": float(x["value"])})
        page += 1
    return out


def main():
    countries = [c for c in LATAM if c not in ("CUB", "VEN")]
    rows = []
    for v in VERSIONS:
        print("WDI archive version", v)
        rows += fetch(v, countries)
    df = pd.DataFrame(rows)
    df.to_csv(RAW / "wdi_vintages_inet.csv", index=False)
    meta_f = RAW / "download_metadata.json"
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else {}
    meta["_wdi_archive_inet"] = {"source": "World Bank API, source 57 (WDI Database Archives)", "series": "IT.NET.USER.ZS",
                                 "versions": VERSIONS, "retrieved_utc": dt.datetime.utcnow().isoformat(timespec="seconds"),
                                 "rows": len(df)}
    meta_f.write_text(json.dumps(meta, indent=2))
    print("done:", len(df), "rows")


if __name__ == "__main__":
    main()
