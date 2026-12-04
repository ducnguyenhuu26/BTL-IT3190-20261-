"""Collect and clean September 2026 Green Taxi in an isolated snapshot."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

import pandas as pd
import pyarrow.parquet as pq

from scripts.collect_tlc_green import (
    MONTHLY_FILE, ROOT, TLCLinkParser, USER_AGENT, sha256, validate_parquet,
)

SOURCE_PAGE = "https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page"
FROZEN_QUALITY = ROOT / "data/processed/tlc_green/2026-10-16/quality_audit.json"
PRIOR_DIR = ROOT / "data/processed/tlc_green_2026/2026-10-16"


def run(month: str) -> None:
    period = pd.Period(month, freq="M")
    if str(period) != month or month != "2026-09":
        raise ValueError("This snapshot accepts only 2026-09")
    raw_dir = ROOT / "data/raw/tlc_green_incremental" / month
    processed_dir = ROOT / "data/processed/tlc_green_incremental" / month
    provenance_path = ROOT / "provenance" / f"tlc_green_incremental_{month}.json"
    raw_path = raw_dir / f"green_tripdata_{month}.parquet"
    panel_path = processed_dir / "daily_top_zones.csv.gz"
    audit_path = processed_dir / "quality_audit.json"

    with urlopen(Request(SOURCE_PAGE, headers={"User-Agent": USER_AGENT}), timeout=45) as response:
        html = response.read()
        final_url = response.geturl()
    parser = TLCLinkParser()
    parser.feed(html.decode("utf-8", errors="replace"))
    links = {}
    for href in parser.hrefs:
        url = urljoin(final_url, href)
        match = MONTHLY_FILE.search(url)
        if match and urlparse(url).hostname == "d37ci6vzurychx.cloudfront.net":
            links[match.group(1)] = url
    if month not in links:
        raise ValueError(f"{month} has no Green Taxi link on the official catalog")
    url = links[month]

    raw_dir.mkdir(parents=True, exist_ok=True)
    if not raw_path.exists():
        temp = raw_path.with_suffix(".download")
        try:
            with urlopen(Request(url, headers={"User-Agent": USER_AGENT}), timeout=90) as response, temp.open("wb") as target:
                expected = response.headers.get("Content-Length")
                received = 0
                while block := response.read(1 << 20):
                    target.write(block)
                    received += len(block)
            if expected is not None and received != int(expected):
                raise ValueError("Downloaded byte count differs from Content-Length")
            validate_parquet(temp)
            temp.replace(raw_path)
        finally:
            temp.unlink(missing_ok=True)
    validate_parquet(raw_path)
    digest = sha256(raw_path)
    if provenance_path.exists():
        old = json.loads(provenance_path.read_text(encoding="utf-8"))
        if old["raw_sha256"] != digest or old["source_url"] != url:
            raise ValueError("Existing snapshot provenance differs from raw file or catalog URL")
        provenance = old
    else:
        provenance = {
            "month": month, "source_page": SOURCE_PAGE, "source_url": url,
            "link_origin": "catalog_html", "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "catalog_html_sha256": hashlib.sha256(html).hexdigest(),
            "raw_bytes": raw_path.stat().st_size, "raw_sha256": digest,
        }
        provenance_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    data = pq.read_table(raw_path, columns=["lpep_pickup_datetime", "PULocationID"]).to_pandas()
    dates = pd.to_datetime(data["lpep_pickup_datetime"], errors="coerce")
    zones = pd.to_numeric(data["PULocationID"], errors="coerce")
    in_month = (dates >= period.start_time) & (dates < (period + 1).start_time)
    valid_zone = zones.between(1, 263) & (zones % 1 == 0)
    keep = in_month & valid_zone
    quality = json.loads(FROZEN_QUALITY.read_text(encoding="utf-8"))
    frozen_zones = quality["top_zones_selected_from_2023"]
    if len(frozen_zones) != 12 or len(set(frozen_zones)) != 12:
        raise ValueError("Invalid 2023-selected model zones")
    counted = pd.DataFrame({"date": dates[keep].dt.floor("D"), "zone": zones[keep].astype(int)})
    counts = counted.groupby(["date", "zone"]).size().rename("pickups")
    days = pd.date_range(period.start_time, (period + 1).start_time - pd.Timedelta(days=1))
    grid = pd.MultiIndex.from_product([days, frozen_zones], names=["date", "zone"])
    panel = counts.reindex(grid, fill_value=0).reset_index()
    panel["pickups"] = panel["pickups"].astype(int)
    audit = {
        "month": month, "raw_rows": len(data), "missing_timestamp": int(dates.isna().sum()),
        "outside_month": int((~in_month & dates.notna()).sum()),
        "invalid_zone": int((~valid_zone).sum()), "kept_rows": int(keep.sum()),
        "rejected_rows": int((~keep).sum()), "model_zones": frozen_zones,
        "panel_rows": len(panel), "zero_zone_days": int((panel.pickups == 0).sum()),
        "raw_sha256": digest,
    }
    prior_audit = json.loads((PRIOR_DIR / "quality_audit.json").read_text(encoding="utf-8"))
    prior_path = PRIOR_DIR / "daily_top_zones.csv.gz"
    if sha256(prior_path) != prior_audit["panel_sha256"] or prior_audit["zones"] != frozen_zones:
        raise ValueError("Earlier 2026 panel hash or model zones changed")
    prior = pd.read_csv(prior_path, parse_dates=["date"])
    if prior.date.min() != pd.Timestamp("2026-01-01") or prior.date.max() != pd.Timestamp("2026-08-31"):
        raise ValueError("Expected the frozen January-August 2026 panel")
    combined = pd.concat([prior, panel], ignore_index=True)
    if (combined.duplicated(["date", "zone"]).any() or len(combined) != 273 * 12 or
            combined.groupby("date").size().ne(12).any()):
        raise ValueError("Combined 2026 panel has duplicate or missing zone-days")
    processed_dir.mkdir(parents=True, exist_ok=True)
    panel.to_csv(panel_path, index=False, compression={"method": "gzip", "mtime": 0})
    combined_path = processed_dir / "daily_2026_through_september.csv.gz"
    combined.to_csv(combined_path, index=False, compression={"method": "gzip", "mtime": 0})
    audit["panel_sha256"] = sha256(panel_path)
    audit["combined_panel_rows"] = len(combined)
    audit["combined_panel_sha256"] = sha256(combined_path)
    audit["prior_panel_sha256"] = prior_audit["panel_sha256"]
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"provenance": str(provenance_path), "panel": str(panel_path), **audit}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("month", help="Published month in YYYY-MM format")
    run(parser.parse_args().month)


if __name__ == "__main__":
    main()
