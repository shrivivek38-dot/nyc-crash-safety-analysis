# these codes are related to my projects

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter

# ============================================================
# PROJECT SETTINGS
# ============================================================

BASE = Path(__file__).resolve().parents[1]

# CHANGE ONLY THIS FILENAME
DATA_FILE = BASE / "data" / "raw" / "D:/NYC_Crash_Safety_Analysis/data/raw/Motor_Vehicle_Collisions_-_Crashes_20260825.csv"


RESULTS = BASE / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"

TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 100_000


# ============================================================
# COLUMNS
# ============================================================

USECOLS = [
    "CRASH DATE",
    "CRASH TIME",
    "BOROUGH",
    "ZIP CODE",
    "LATITUDE",
    "LONGITUDE",
    "LOCATION",

    "NUMBER OF PERSONS INJURED",
    "NUMBER OF PERSONS KILLED",

    "NUMBER OF PEDESTRIANS INJURED",
    "NUMBER OF PEDESTRIANS KILLED",

    "NUMBER OF CYCLIST INJURED",
    "NUMBER OF CYCLIST KILLED",

    "NUMBER OF MOTORIST INJURED",
    "NUMBER OF MOTORIST KILLED",

    "CONTRIBUTING FACTOR VEHICLE 1",
    "CONTRIBUTING FACTOR VEHICLE 2",
    "CONTRIBUTING FACTOR VEHICLE 3",
    "CONTRIBUTING FACTOR VEHICLE 4",
    "CONTRIBUTING FACTOR VEHICLE 5",

    "COLLISION_ID",

    "VEHICLE TYPE CODE 1",
    "VEHICLE TYPE CODE 2",
    "VEHICLE TYPE CODE 3",
    "VEHICLE TYPE CODE 4",
    "VEHICLE TYPE CODE 5"
]


# ============================================================
# STORAGE FOR AGGREGATES
# ============================================================

hour_counts = Counter()
day_counts = Counter()
month_counts = Counter()
year_counts = Counter()

borough_counts = Counter()
borough_injuries = Counter()
borough_fatalities = Counter()

severity_counts = Counter()

factor_counts = Counter()
factor_fatalities = Counter()
factor_injuries = Counter()

road_user_injuries = Counter()
road_user_fatalities = Counter()

vehicle_counts = Counter()

spatial_counts = Counter()

total_rows = 0
duplicate_ids = 0

min_date = None
max_date = None


# ============================================================
# CHUNK PROCESSING
# ============================================================

print("\nStarting full-dataset analysis...")
print("Dataset:", DATA_FILE)
print("Chunk size:", CHUNK_SIZE)

reader = pd.read_csv(
    DATA_FILE,
    usecols=USECOLS,
    chunksize=CHUNK_SIZE,
    low_memory=False
)

for chunk_number, df in enumerate(reader, start=1):

    print(f"Processing chunk {chunk_number}...")

    total_rows += len(df)

    # --------------------------------------------------------
    # DATE / TIME
    # --------------------------------------------------------

    df["CRASH DATE"] = pd.to_datetime(
        df["CRASH DATE"],
        errors="coerce"
    )

    df["CRASH TIME"] = pd.to_datetime(
        df["CRASH TIME"],
        format="%H:%M",
        errors="coerce"
    )

    df["HOUR"] = df["CRASH TIME"].dt.hour
    df["DAY_OF_WEEK"] = df["CRASH DATE"].dt.day_name()
    df["MONTH"] = df["CRASH DATE"].dt.month
    df["YEAR"] = df["CRASH DATE"].dt.year

    # --------------------------------------------------------
    # NUMERIC VARIABLES
    # --------------------------------------------------------

    numeric_cols = [
        "NUMBER OF PERSONS INJURED",
        "NUMBER OF PERSONS KILLED",
        "NUMBER OF PEDESTRIANS INJURED",
        "NUMBER OF PEDESTRIANS KILLED",
        "NUMBER OF CYCLIST INJURED",
        "NUMBER OF CYCLIST KILLED",
        "NUMBER OF MOTORIST INJURED",
        "NUMBER OF MOTORIST KILLED",
        "LATITUDE",
        "LONGITUDE"
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # Missing injury/fatality values are treated as zero
    injury_cols = [
        "NUMBER OF PERSONS INJURED",
        "NUMBER OF PERSONS KILLED",
        "NUMBER OF PEDESTRIANS INJURED",
        "NUMBER OF PEDESTRIANS KILLED",
        "NUMBER OF CYCLIST INJURED",
        "NUMBER OF CYCLIST KILLED",
        "NUMBER OF MOTORIST INJURED",
        "NUMBER OF MOTORIST KILLED"
    ]

    for col in injury_cols:
        df[col] = df[col].fillna(0)

    # --------------------------------------------------------
    # DATE RANGE
    # --------------------------------------------------------

    valid_dates = df["CRASH DATE"].dropna()

    if len(valid_dates) > 0:

        local_min = valid_dates.min()
        local_max = valid_dates.max()

        if min_date is None or local_min < min_date:
            min_date = local_min

        if max_date is None or local_max > max_date:
            max_date = local_max

    # --------------------------------------------------------
    # DUPLICATE COLLISION IDS
    # --------------------------------------------------------

    duplicate_ids += df["COLLISION_ID"].duplicated().sum()

    # --------------------------------------------------------
    # SEVERITY
    # --------------------------------------------------------

    df["SEVERITY"] = np.select(
        [
            df["NUMBER OF PERSONS KILLED"] > 0,
            df["NUMBER OF PERSONS INJURED"] > 0
        ],
        [
            "Fatal",
            "Injury"
        ],
        default="No Injury"
    )

    severity_counts.update(
        df["SEVERITY"].value_counts().to_dict()
    )

    # --------------------------------------------------------
    # TIME ANALYSIS
    # --------------------------------------------------------

    hour_counts.update(
        df["HOUR"].dropna().astype(int).tolist()
    )

    day_counts.update(
        df["DAY_OF_WEEK"].dropna().tolist()
    )

    month_counts.update(
        df["MONTH"].dropna().astype(int).tolist()
    )

    year_counts.update(
        df["YEAR"].dropna().astype(int).tolist()
    )

    # --------------------------------------------------------
    # BOROUGH
    # --------------------------------------------------------

    borough_df = df.dropna(subset=["BOROUGH"])

    borough_counts.update(
        borough_df["BOROUGH"].value_counts().to_dict()
    )

    for borough, group in borough_df.groupby("BOROUGH"):

        borough_injuries[borough] += (
            group["NUMBER OF PERSONS INJURED"].sum()
        )

        borough_fatalities[borough] += (
            group["NUMBER OF PERSONS KILLED"].sum()
        )

    # --------------------------------------------------------
    # CONTRIBUTING FACTORS
    # --------------------------------------------------------

    factor_cols = [
        "CONTRIBUTING FACTOR VEHICLE 1",
        "CONTRIBUTING FACTOR VEHICLE 2",
        "CONTRIBUTING FACTOR VEHICLE 3",
        "CONTRIBUTING FACTOR VEHICLE 4",
        "CONTRIBUTING FACTOR VEHICLE 5"
    ]

    for col in factor_cols:

        factors = df[col].dropna()

        factors = factors[
            factors.str.strip().str.lower() != "unspecified"
        ]

        factor_counts.update(factors.tolist())

        # Fatality/injury association
        for factor in factors.unique():

            mask = df[col] == factor

            factor_fatalities[factor] += (
                df.loc[
                    mask,
                    "NUMBER OF PERSONS KILLED"
                ].sum()
            )

            factor_injuries[factor] += (
                df.loc[
                    mask,
                    "NUMBER OF PERSONS INJURED"
                ].sum()
            )

    # --------------------------------------------------------
    # ROAD USER ANALYSIS
    # --------------------------------------------------------

    road_user_injuries["Pedestrian"] += (
        df["NUMBER OF PEDESTRIANS INJURED"].sum()
    )

    road_user_fatalities["Pedestrian"] += (
        df["NUMBER OF PEDESTRIANS KILLED"].sum()
    )

    road_user_injuries["Cyclist"] += (
        df["NUMBER OF CYCLIST INJURED"].sum()
    )

    road_user_fatalities["Cyclist"] += (
        df["NUMBER OF CYCLIST KILLED"].sum()
    )

    road_user_injuries["Motorist"] += (
        df["NUMBER OF MOTORIST INJURED"].sum()
    )

    road_user_fatalities["Motorist"] += (
        df["NUMBER OF MOTORIST KILLED"].sum()
    )

    # --------------------------------------------------------
    # VEHICLE TYPE
    # --------------------------------------------------------

    vehicle_cols = [
        "VEHICLE TYPE CODE 1",
        "VEHICLE TYPE CODE 2",
        "VEHICLE TYPE CODE 3",
        "VEHICLE TYPE CODE 4",
        "VEHICLE TYPE CODE 5"
    ]

    for col in vehicle_cols:

        vehicles = df[col].dropna()

        vehicle_counts.update(
            vehicles.tolist()
        )

    # --------------------------------------------------------
    # SPATIAL GRID
    # --------------------------------------------------------

    spatial = df.dropna(
        subset=["LATITUDE", "LONGITUDE"]
    ).copy()

    # Remove obviously invalid coordinates
    spatial = spatial[
        (spatial["LATITUDE"] > 40) &
        (spatial["LATITUDE"] < 41.2) &
        (spatial["LONGITUDE"] < -73.5) &
        (spatial["LONGITUDE"] > -74.3)
    ]

    # Approximately 0.001-degree grid
    spatial["LAT_GRID"] = (
        spatial["LATITUDE"] * 1000
    ).round() / 1000

    spatial["LON_GRID"] = (
        spatial["LONGITUDE"] * 1000
    ).round() / 1000

    grid_counts = (
        spatial
        .groupby(["LAT_GRID", "LON_GRID"])
        .size()
    )

    for key, value in grid_counts.items():
        spatial_counts[key] += int(value)


# ============================================================
# BASIC SUMMARY
# ============================================================

print("\n========================================")
print("FULL DATASET PROCESSING COMPLETE")
print("========================================")

print("Total rows processed:", f"{total_rows:,}")
print("Duplicate IDs within chunks:", duplicate_ids)
print("Minimum date:", min_date)
print("Maximum date:", max_date)

print("\nSeverity:")
print(dict(severity_counts))

print("\nBoroughs:")
print(dict(borough_counts))


# ============================================================
# SEVERITY TABLE
# ============================================================

severity_table = pd.DataFrame(
    list(severity_counts.items()),
    columns=["Severity", "Crash_Count"]
)

severity_table["Percentage"] = (
    severity_table["Crash_Count"] /
    severity_table["Crash_Count"].sum()
    * 100
)

severity_table = severity_table.sort_values(
    "Crash_Count",
    ascending=False
)

severity_table.to_csv(
    TABLES / "severity_summary.csv",
    index=False
)


# ============================================================
# HOURLY TABLE
# ============================================================

hourly_table = pd.DataFrame({
    "Hour": list(hour_counts.keys()),
    "Crash_Count": list(hour_counts.values())
})

hourly_table = hourly_table.sort_values("Hour")

hourly_table.to_csv(
    TABLES / "hourly_crashes.csv",
    index=False
)


# ============================================================
# DAY OF WEEK
# ============================================================

day_order = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]

day_table = pd.DataFrame({
    "Day": list(day_counts.keys()),
    "Crash_Count": list(day_counts.values())
})

day_table["Day"] = pd.Categorical(
    day_table["Day"],
    categories=day_order,
    ordered=True
)

day_table = day_table.sort_values("Day")

day_table.to_csv(
    TABLES / "day_of_week_crashes.csv",
    index=False
)


# ============================================================
# MONTH
# ============================================================

month_table = pd.DataFrame({
    "Month": list(month_counts.keys()),
    "Crash_Count": list(month_counts.values())
})

month_table = month_table.sort_values("Month")

month_table.to_csv(
    TABLES / "monthly_crashes.csv",
    index=False
)


# ============================================================
# YEAR
# ============================================================

year_table = pd.DataFrame({
    "Year": list(year_counts.keys()),
    "Crash_Count": list(year_counts.values())
})

year_table = year_table.sort_values("Year")

year_table.to_csv(
    TABLES / "yearly_crashes.csv",
    index=False
)


# ============================================================
# BOROUGH TABLE
# ============================================================

borough_table = pd.DataFrame({
    "Borough": list(borough_counts.keys()),
    "Crash_Count": list(borough_counts.values())
})

borough_table["Injuries"] = (
    borough_table["Borough"]
    .map(borough_injuries)
)

borough_table["Fatalities"] = (
    borough_table["Borough"]
    .map(borough_fatalities)
)

borough_table["Fatality_per_1000_crashes"] = (
    borough_table["Fatalities"] /
    borough_table["Crash_Count"] *
    1000
)

borough_table = borough_table.sort_values(
    "Crash_Count",
    ascending=False
)

borough_table.to_csv(
    TABLES / "borough_safety_summary.csv",
    index=False
)


# ============================================================
# CONTRIBUTING FACTOR TABLE
# ============================================================

factor_table = pd.DataFrame({
    "Contributing_Factor":
        list(factor_counts.keys()),
    "Crash_Count":
        list(factor_counts.values())
})

factor_table["Injuries"] = (
    factor_table["Contributing_Factor"]
    .map(factor_injuries)
    .fillna(0)
)

factor_table["Fatalities"] = (
    factor_table["Contributing_Factor"]
    .map(factor_fatalities)
    .fillna(0)
)

factor_table["Fatality_per_1000_crashes"] = (
    factor_table["Fatalities"] /
    factor_table["Crash_Count"] *
    1000
)

factor_table = factor_table.sort_values(
    "Crash_Count",
    ascending=False
)

factor_table.to_csv(
    TABLES / "contributing_factors.csv",
    index=False
)


# ============================================================
# ROAD USER TABLE
# ============================================================

road_user_table = pd.DataFrame({
    "Road_User": list(road_user_injuries.keys()),
    "Injuries": list(road_user_injuries.values()),
    "Fatalities": list(road_user_fatalities.values())
})

road_user_table.to_csv(
    TABLES / "road_user_safety.csv",
    index=False
)


# ============================================================
# VEHICLE TYPE
# ============================================================

vehicle_table = pd.DataFrame({
    "Vehicle_Type":
        list(vehicle_counts.keys()),
    "Occurrences":
        list(vehicle_counts.values())
})

vehicle_table = vehicle_table.sort_values(
    "Occurrences",
    ascending=False
)

vehicle_table.head(30).to_csv(
    TABLES / "top_vehicle_types.csv",
    index=False
)


# ============================================================
# SPATIAL HOTSPOT TABLE
# ============================================================

spatial_table = pd.DataFrame(
    [
        {
            "Latitude": key[0],
            "Longitude": key[1],
            "Crash_Count": value
        }
        for key, value in spatial_counts.items()
    ]
)

spatial_table = spatial_table.sort_values(
    "Crash_Count",
    ascending=False
)

spatial_table.to_csv(
    TABLES / "spatial_hotspots.csv",
    index=False
)


# ============================================================
# OVERALL SUMMARY
# ============================================================

total_crashes = sum(severity_counts.values())

fatal_crashes = severity_counts.get(
    "Fatal",
    0
)

injury_crashes = severity_counts.get(
    "Injury",
    0
)

no_injury_crashes = severity_counts.get(
    "No Injury",
    0
)

summary = pd.DataFrame({
    "Metric": [
        "Total crash records",
        "No-injury crashes",
        "Injury crashes",
        "Fatal crashes",
        "Injury crash percentage",
        "Fatal crash percentage",
        "Dataset start date",
        "Dataset end date",
        "Unique boroughs"
    ],

    "Value": [
        total_crashes,
        no_injury_crashes,
        injury_crashes,
        fatal_crashes,

        injury_crashes /
        total_crashes * 100,

        fatal_crashes /
        total_crashes * 100,

        min_date,
        max_date,

        len(borough_counts)
    ]
})

summary.to_csv(
    TABLES / "project_summary.csv",
    index=False
)


# ============================================================
# FIGURE 1 — CRASHES BY HOUR
# ============================================================

plt.figure(figsize=(11, 6))

plt.bar(
    hourly_table["Hour"],
    hourly_table["Crash_Count"]
)

plt.xlabel("Hour of Day")
plt.ylabel("Number of Crashes")
plt.title("NYC Motor Vehicle Crashes by Hour")

plt.xticks(range(24))
plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    FIGURES / "01_crashes_by_hour.png",
    dpi=250
)

plt.close()


# ============================================================
# FIGURE 2 — DAY OF WEEK
# ============================================================

plt.figure(figsize=(10, 6))

plt.bar(
    day_table["Day"],
    day_table["Crash_Count"]
)

plt.xlabel("Day")
plt.ylabel("Number of Crashes")
plt.title("NYC Motor Vehicle Crashes by Day of Week")

plt.xticks(rotation=30)
plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    FIGURES / "02_crashes_by_day.png",
    dpi=250
)

plt.close()


# ============================================================
# FIGURE 3 — BOROUGH
# ============================================================

plt.figure(figsize=(10, 6))

plt.bar(
    borough_table["Borough"],
    borough_table["Crash_Count"]
)

plt.xlabel("Borough")
plt.ylabel("Number of Crashes")
plt.title("NYC Motor Vehicle Crashes by Borough")

plt.xticks(rotation=30)
plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    FIGURES / "03_crashes_by_borough.png",
    dpi=250
)

plt.close()


# ============================================================
# FIGURE 4 — SEVERITY
# ============================================================

plt.figure(figsize=(8, 6))

plt.bar(
    severity_table["Severity"],
    severity_table["Crash_Count"]
)

plt.xlabel("Crash Severity")
plt.ylabel("Number of Crashes")
plt.title("NYC Crash Severity Distribution")

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    FIGURES / "04_crash_severity.png",
    dpi=250
)

plt.close()


# ============================================================
# FIGURE 5 — TOP CONTRIBUTING FACTORS
# ============================================================

top_factors = factor_table.head(15)

plt.figure(figsize=(11, 7))

plt.barh(
    top_factors["Contributing_Factor"][::-1],
    top_factors["Crash_Count"][::-1]
)

plt.xlabel("Number of Crashes")
plt.ylabel("Contributing Factor")
plt.title(
    "Top Contributing Factors in NYC Motor Vehicle Crashes"
)

plt.tight_layout()

plt.savefig(
    FIGURES / "05_top_contributing_factors.png",
    dpi=250
)

plt.close()


# ============================================================
# FIGURE 6 — ROAD USER SAFETY
# ============================================================

x = np.arange(
    len(road_user_table)
)

width = 0.35

plt.figure(figsize=(9, 6))

plt.bar(
    x - width / 2,
    road_user_table["Injuries"],
    width,
    label="Injuries"
)

plt.bar(
    x + width / 2,
    road_user_table["Fatalities"],
    width,
    label="Fatalities"
)

plt.xticks(
    x,
    road_user_table["Road_User"]
)

plt.ylabel("Number of Persons")
plt.title(
    "Injuries and Fatalities by Road User"
)

plt.legend()
plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    FIGURES / "06_road_user_safety.png",
    dpi=250
)

plt.close()


# ============================================================
# FIGURE 7 — SPATIAL HOTSPOTS
# ============================================================

top_spatial = spatial_table.head(3000)

plt.figure(figsize=(10, 8))

plt.scatter(
    top_spatial["Longitude"],
    top_spatial["Latitude"],
    s=4,
    alpha=0.4
)

plt.xlabel("Longitude")
plt.ylabel("Latitude")

plt.title(
    "NYC Crash Spatial Distribution"
)

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    FIGURES / "07_crash_spatial_distribution.png",
    dpi=250
)

plt.close()


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n============================================")
print("PROJECT 3 ANALYSIS FINISHED SUCCESSFULLY")
print("============================================")

print(
    f"\nTotal records analyzed: {total_crashes:,}"
)

print(
    f"Date range: {min_date} → {max_date}"
)

print(
    f"Fatal crashes: {fatal_crashes:,}"
)

print(
    f"Injury crashes: {injury_crashes:,}"
)

print(
    f"No-injury crashes: {no_injury_crashes:,}"
)

print("\nResults saved to:")

print(TABLES)
print(FIGURES)