"""STEP 1 - Ingest raw agricultural data into a partitioned data lake.

Big-data ideas shown here
  * Volume   : 2.4 lakh district-level records are streamed in chunks, never
               loaded all at once (the same code works on a 10 GB file).
  * Variety  : structured CSV (production statistics), lab soil tests,
               IoT sensor streams (written later by the live server).
  * Veracity : cleaning rules + a data-quality report for every run.
  * Storage  : columnar Parquet, partitioned by State (like HDFS/Hive tables),
               so a query on Karnataka only reads Karnataka's files.

Run:  python pipeline/01_ingest_to_lake.py
"""
import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agrisense import ANALYTICS, DATA_RAW, LAKE  # noqa: E402

# Production of these crops is reported in nuts or bales, not tonnes,
# so a tonnes-per-hectare yield would be meaningless.
NON_TONNE_CROPS = {"Coconut", "Coconut ", "Cotton(lint)", "Jute", "Mesta", "Kapas", "Jute & mesta"}
CHUNK = 40_000


def ingest_production():
    src = DATA_RAW / "crop_production_india.csv"
    out = LAKE / "crop_production"
    if out.exists():
        shutil.rmtree(out)
    q = dict(rows_read=0, missing_production=0, zero_area=0, non_tonne_units=0,
             duplicates=0, outliers_removed=0, rows_written=0, chunks=0)
    seen = set()
    parts = []
    t0 = time.time()
    for chunk in pd.read_csv(src, chunksize=CHUNK):
        q["chunks"] += 1
        q["rows_read"] += len(chunk)
        chunk["State_Name"] = chunk["State_Name"].str.strip()
        chunk["Season"] = chunk["Season"].str.strip()
        chunk["Crop"] = chunk["Crop"].str.strip()
        chunk["District_Name"] = chunk["District_Name"].str.strip().str.title()
        miss = chunk["Production"].isna()
        q["missing_production"] += int(miss.sum())
        chunk = chunk[~miss]
        zero = chunk["Area"] <= 0
        q["zero_area"] += int(zero.sum())
        chunk = chunk[~zero]
        nt = chunk["Crop"].isin(NON_TONNE_CROPS)
        q["non_tonne_units"] += int(nt.sum())
        chunk = chunk[~nt]
        key = chunk[["State_Name", "District_Name", "Crop_Year", "Season", "Crop"]].astype(str).agg("|".join, axis=1)
        dup = key.isin(seen) | key.duplicated()
        q["duplicates"] += int(dup.sum())
        seen.update(key[~dup])
        chunk = chunk[~dup].copy()
        chunk["Yield_t_ha"] = chunk["Production"] / chunk["Area"]
        parts.append(chunk)
        print(f"  chunk {q['chunks']:>2}: {q['rows_read']:>7,} rows read")

    df = pd.concat(parts, ignore_index=True)
    # crop-wise outlier removal (data-entry errors such as 1000 t/ha)
    def clip(g):
        lo, hi = g["Yield_t_ha"].quantile([0.005, 0.995])
        return g[(g["Yield_t_ha"] >= lo) & (g["Yield_t_ha"] <= hi) & (g["Yield_t_ha"] > 0)]
    before = len(df)
    df = df.groupby("Crop", group_keys=False)[df.columns].apply(clip)
    q["outliers_removed"] = before - len(df)
    q["rows_written"] = len(df)

    table = pa.Table.from_pandas(df, preserve_index=False)
    # one file with one row group per state; many tiny row groups make every read slow ("small files problem")
    pq.write_to_dataset(table, root_path=str(out), partition_cols=["State_Name"],
                        min_rows_per_group=1_000_000, max_rows_per_group=1_000_000)
    q["partitions"] = len(list(out.iterdir()))
    q["seconds"] = round(time.time() - t0, 2)
    q["raw_mb"] = round(src.stat().st_size / 1e6, 2)
    q["lake_mb"] = round(sum(f.stat().st_size for f in out.rglob("*.parquet")) / 1e6, 2)
    return q, df


def ingest_soil_climate():
    df = pd.read_csv(DATA_RAW / "crop_recommendation.csv")
    out = LAKE / "soil_climate"
    out.mkdir(exist_ok=True)
    df.to_parquet(out / "crop_recommendation.parquet", index=False)
    return dict(rows=len(df), crops=int(df["label"].nunique()), nulls=int(df.isna().sum().sum()))


def lake_inventory():
    inv = []
    for d in sorted(LAKE.iterdir()):
        if d.is_dir():
            files = [f for f in d.rglob("*") if f.is_file()]
            inv.append(dict(dataset=d.name, files=len(files),
                            mb=round(sum(f.stat().st_size for f in files) / 1e6, 2)))
    return inv


if __name__ == "__main__":
    print("Ingesting district crop production (data.gov.in) ...")
    q, df = ingest_production()
    print(json.dumps(q, indent=2))
    print("Ingesting soil & climate lab records ...")
    s = ingest_soil_climate()
    print(json.dumps(s, indent=2))
    report = dict(production=q, soil_climate=s, lake=lake_inventory(),
                  generated=time.strftime("%Y-%m-%d %H:%M:%S"))
    (ANALYTICS / "quality_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nData lake ready at {LAKE}")
