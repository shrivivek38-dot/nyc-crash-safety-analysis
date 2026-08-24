import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.stats import chi2_contingency
import statsmodels.api as sm
import statsmodels.formula.api as smf


# ============================================================
# PROJECT PATHS
# ============================================================

BASE = Path(__file__).resolve().parents[1]

DATA_FILE = (
    BASE
    / "data"
    / "raw"
    / "D:/NYC_Crash_Safety_Analysis/data/raw/Motor_Vehicle_Collisions_-_Crashes_20260825.csv"
)

RESULTS = BASE / "results"

TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"

TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 100_000


# ============================================================
# COLUMNS REQUIRED FOR STAGE 2
# ============================================================

USECOLS = [
    "CRASH DATE",
    "CRASH TIME",
    "BOROUGH",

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
    "CONTRIBUTING FACTOR VEHICLE 5"
]


# ============================================================
# STORAGE
# ============================================================

time_rows = []
borough_rows = []
day_rows = []

factor_records = []

road_user_rows = []

total_records = 0


# ============================================================
# HELPER FUNCTION
# ============================================================

def classify_time_period(hour):

    if pd.isna(hour):
        return "Unknown"

    hour = int(hour)

    if 0 <= hour < 6:
        return "Night"

    elif 6 <= hour < 10:
        return "Morning Peak"

    elif 10 <= hour < 16:
        return "Midday"

    elif 16 <= hour < 20:
        return "Evening Peak"

    else:
        return "Night"


# ============================================================
# READ FULL DATASET IN CHUNKS
# ============================================================

print("\n============================================")
print("STAGE 2 — SAFETY & STATISTICAL ANALYSIS")
print("============================================")

print("\nDataset:")
print(DATA_FILE)

print("\nStarting chunk processing...")

reader = pd.read_csv(
    DATA_FILE,
    usecols=USECOLS,
    chunksize=CHUNK_SIZE,
    low_memory=False
)


# ============================================================
# PROCESS CHUNKS
# ============================================================

for chunk_number, df in enumerate(reader, start=1):

    print(f"Processing chunk {chunk_number}...")

    total_records += len(df)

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

    df["DAY_OF_WEEK"] = (
        df["CRASH DATE"]
        .dt.day_name()
    )

    # --------------------------------------------------------
    # NUMERIC CLEANING
    # --------------------------------------------------------

    numeric_cols = [
        "NUMBER OF PERSONS INJURED",
        "NUMBER OF PERSONS KILLED",
        "NUMBER OF PEDESTRIANS INJURED",
        "NUMBER OF PEDESTRIANS KILLED",
        "NUMBER OF CYCLIST INJURED",
        "NUMBER OF CYCLIST KILLED",
        "NUMBER OF MOTORIST INJURED",
        "NUMBER OF MOTORIST KILLED"
    ]

    for col in numeric_cols:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        ).fillna(0)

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

    # --------------------------------------------------------
    # TIME PERIOD
    # --------------------------------------------------------

    df["TIME_PERIOD"] = (
        df["HOUR"]
        .apply(classify_time_period)
    )

    # --------------------------------------------------------
    # TIME-PERIOD AGGREGATION
    # --------------------------------------------------------

    temp = (
        df
        .groupby(
            ["TIME_PERIOD", "SEVERITY"],
            dropna=False
        )
        .size()
        .reset_index(name="Crash_Count")
    )

    time_rows.append(temp)

    # --------------------------------------------------------
    # BOROUGH AGGREGATION
    # --------------------------------------------------------

    borough_df = df.dropna(
        subset=["BOROUGH"]
    )

    borough = (
        borough_df
        .groupby(
            ["BOROUGH", "SEVERITY"]
        )
        .size()
        .reset_index(name="Crash_Count")
    )

    borough_rows.append(borough)

    # --------------------------------------------------------
    # DAY-OF-WEEK AGGREGATION
    # --------------------------------------------------------

    day = (
        df
        .groupby(
            ["DAY_OF_WEEK", "SEVERITY"],
            dropna=False
        )
        .size()
        .reset_index(name="Crash_Count")
    )

    day_rows.append(day)

    # --------------------------------------------------------
    # ROAD USER SEVERITY
    # --------------------------------------------------------

    road_user_rows.append(
        pd.DataFrame({
            "Pedestrian_Injuries": [
                df[
                    "NUMBER OF PEDESTRIANS INJURED"
                ].sum()
            ],

            "Pedestrian_Fatalities": [
                df[
                    "NUMBER OF PEDESTRIANS KILLED"
                ].sum()
            ],

            "Cyclist_Injuries": [
                df[
                    "NUMBER OF CYCLIST INJURED"
                ].sum()
            ],

            "Cyclist_Fatalities": [
                df[
                    "NUMBER OF CYCLIST KILLED"
                ].sum()
            ],

            "Motorist_Injuries": [
                df[
                    "NUMBER OF MOTORIST INJURED"
                ].sum()
            ],

            "Motorist_Fatalities": [
                df[
                    "NUMBER OF MOTORIST KILLED"
                ].sum()
            ]
        })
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

        factor_df = df[
            [
                col,
                "NUMBER OF PERSONS INJURED",
                "NUMBER OF PERSONS KILLED"
            ]
        ].copy()

        factor_df = factor_df.rename(
            columns={col: "FACTOR"}
        )

        factor_df = factor_df.dropna(
            subset=["FACTOR"]
        )

        factor_df["FACTOR"] = (
            factor_df["FACTOR"]
            .astype(str)
            .str.strip()
        )

        # Remove unspecified
        factor_df = factor_df[
            factor_df["FACTOR"].str.lower()
            != "unspecified"
        ]

        if len(factor_df) > 0:

            grouped = (
                factor_df
                .groupby("FACTOR")
                .agg(
                    Factor_Records=("FACTOR", "size"),
                    Injuries=(
                        "NUMBER OF PERSONS INJURED",
                        "sum"
                    ),
                    Fatalities=(
                        "NUMBER OF PERSONS KILLED",
                        "sum"
                    )
                )
                .reset_index()
            )

            factor_records.append(grouped)


# ============================================================
# COMBINE CHUNK RESULTS
# ============================================================

print("\nCombining chunk results...")


# ============================================================
# TIME PERIOD TABLE
# ============================================================

time_df = pd.concat(
    time_rows,
    ignore_index=True
)

time_df = (
    time_df
    .groupby(
        ["TIME_PERIOD", "SEVERITY"]
    )["Crash_Count"]
    .sum()
    .reset_index()
)

time_pivot = (
    time_df
    .pivot(
        index="TIME_PERIOD",
        columns="SEVERITY",
        values="Crash_Count"
    )
    .fillna(0)
)

for col in [
    "No Injury",
    "Injury",
    "Fatal"
]:

    if col not in time_pivot.columns:
        time_pivot[col] = 0

time_pivot["Total_Crashes"] = (
    time_pivot["No Injury"]
    + time_pivot["Injury"]
    + time_pivot["Fatal"]
)

time_pivot["Injury_Percent"] = (
    time_pivot["Injury"]
    / time_pivot["Total_Crashes"]
    * 100
)

time_pivot["Fatal_Per_1000"] = (
    time_pivot["Fatal"]
    / time_pivot["Total_Crashes"]
    * 1000
)

time_order = [
    "Morning Peak",
    "Midday",
    "Evening Peak",
    "Night",
    "Unknown"
]

time_pivot = (
    time_pivot
    .reindex(
        [
            x
            for x in time_order
            if x in time_pivot.index
        ]
    )
)

time_pivot.to_csv(
    TABLES / "severity_by_time_period.csv"
)


# ============================================================
# BOROUGH TABLE
# ============================================================

borough_df = pd.concat(
    borough_rows,
    ignore_index=True
)

borough_df = (
    borough_df
    .groupby(
        ["BOROUGH", "SEVERITY"]
    )["Crash_Count"]
    .sum()
    .reset_index()
)

borough_pivot = (
    borough_df
    .pivot(
        index="BOROUGH",
        columns="SEVERITY",
        values="Crash_Count"
    )
    .fillna(0)
)

for col in [
    "No Injury",
    "Injury",
    "Fatal"
]:

    if col not in borough_pivot.columns:
        borough_pivot[col] = 0

borough_pivot["Total_Crashes"] = (
    borough_pivot["No Injury"]
    + borough_pivot["Injury"]
    + borough_pivot["Fatal"]
)

borough_pivot["Injury_Percent"] = (
    borough_pivot["Injury"]
    / borough_pivot["Total_Crashes"]
    * 100
)

borough_pivot["Fatal_Per_1000"] = (
    borough_pivot["Fatal"]
    / borough_pivot["Total_Crashes"]
    * 1000
)

borough_pivot = borough_pivot.sort_values(
    "Total_Crashes",
    ascending=False
)

borough_pivot.to_csv(
    TABLES / "severity_by_borough.csv"
)


# ============================================================
# DAY-OF-WEEK TABLE
# ============================================================

day_df = pd.concat(
    day_rows,
    ignore_index=True
)

day_df = (
    day_df
    .groupby(
        ["DAY_OF_WEEK", "SEVERITY"]
    )["Crash_Count"]
    .sum()
    .reset_index()
)

day_pivot = (
    day_df
    .pivot(
        index="DAY_OF_WEEK",
        columns="SEVERITY",
        values="Crash_Count"
    )
    .fillna(0)
)

for col in [
    "No Injury",
    "Injury",
    "Fatal"
]:

    if col not in day_pivot.columns:
        day_pivot[col] = 0

day_pivot["Total_Crashes"] = (
    day_pivot["No Injury"]
    + day_pivot["Injury"]
    + day_pivot["Fatal"]
)

day_pivot["Injury_Percent"] = (
    day_pivot["Injury"]
    / day_pivot["Total_Crashes"]
    * 100
)

day_pivot["Fatal_Per_1000"] = (
    day_pivot["Fatal"]
    / day_pivot["Total_Crashes"]
    * 1000
)

day_order = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]

day_pivot = day_pivot.reindex(
    [
        x
        for x in day_order
        if x in day_pivot.index
    ]
)

day_pivot.to_csv(
    TABLES / "severity_by_day.csv"
)


# ============================================================
# CONTRIBUTING FACTOR TABLE
# ============================================================

factor_df = pd.concat(
    factor_records,
    ignore_index=True
)

factor_df = (
    factor_df
    .groupby("FACTOR")
    .agg(
        Factor_Records=("Factor_Records", "sum"),
        Injuries=("Injuries", "sum"),
        Fatalities=("Fatalities", "sum")
    )
    .reset_index()
)

factor_df["Fatal_Per_1000_Factor_Records"] = (
    factor_df["Fatalities"]
    / factor_df["Factor_Records"]
    * 1000
)

factor_df["Injury_Per_1000_Factor_Records"] = (
    factor_df["Injuries"]
    / factor_df["Factor_Records"]
    * 1000
)

factor_df = factor_df.sort_values(
    "Factor_Records",
    ascending=False
)

factor_df.to_csv(
    TABLES / "factor_severity_analysis.csv",
    index=False
)


# ============================================================
# ROAD USER TABLE
# ============================================================

road_user_combined = pd.concat(
    road_user_rows,
    ignore_index=True
)

road_user_summary = pd.DataFrame({

    "Road_User": [
        "Pedestrian",
        "Cyclist",
        "Motorist"
    ],

    "Injuries": [
        road_user_combined[
            "Pedestrian_Injuries"
        ].sum(),

        road_user_combined[
            "Cyclist_Injuries"
        ].sum(),

        road_user_combined[
            "Motorist_Injuries"
        ].sum()
    ],

    "Fatalities": [
        road_user_combined[
            "Pedestrian_Fatalities"
        ].sum(),

        road_user_combined[
            "Cyclist_Fatalities"
        ].sum(),

        road_user_combined[
            "Motorist_Fatalities"
        ].sum()
    ]
})

road_user_summary.to_csv(
    TABLES / "road_user_severity_summary.csv",
    index=False
)


# ============================================================
# CHI-SQUARE TEST — TIME PERIOD vs SEVERITY
# ============================================================

time_contingency = (
    time_pivot[
        [
            "No Injury",
            "Injury",
            "Fatal"
        ]
    ]
)

chi2_time, p_time, dof_time, expected_time = (
    chi2_contingency(time_contingency)
)

n_time = time_contingency.values.sum()

cramers_v_time = np.sqrt(
    chi2_time
    /
    (
        n_time
        * min(
            time_contingency.shape[0] - 1,
            time_contingency.shape[1] - 1
        )
    )
)


# ============================================================
# CHI-SQUARE — BOROUGH vs SEVERITY
# ============================================================

borough_contingency = (
    borough_pivot[
        [
            "No Injury",
            "Injury",
            "Fatal"
        ]
    ]
)

chi2_borough, p_borough, dof_borough, expected_borough = (
    chi2_contingency(borough_contingency)
)

n_borough = borough_contingency.values.sum()

cramers_v_borough = np.sqrt(
    chi2_borough
    /
    (
        n_borough
        * min(
            borough_contingency.shape[0] - 1,
            borough_contingency.shape[1] - 1
        )
    )
)


# ============================================================
# STATISTICAL TEST RESULTS
# ============================================================

statistical_tests = pd.DataFrame({

    "Test": [
        "Time Period vs Crash Severity",
        "Borough vs Crash Severity"
    ],

    "Chi_Square": [
        chi2_time,
        chi2_borough
    ],

    "Degrees_of_Freedom": [
        dof_time,
        dof_borough
    ],

    "P_Value": [
        p_time,
        p_borough
    ],

    "Cramers_V": [
        cramers_v_time,
        cramers_v_borough
    ]
})

statistical_tests.to_csv(
    TABLES / "chi_square_tests.csv",
    index=False
)


# ============================================================
# LOGISTIC REGRESSION DATASET
# ============================================================

print("\nPreparing logistic regression dataset...")

model_chunks = []

reader_model = pd.read_csv(
    DATA_FILE,
    usecols=[
        "CRASH DATE",
        "CRASH TIME",
        "BOROUGH",
        "NUMBER OF PERSONS INJURED",
        "NUMBER OF PERSONS KILLED"
    ],
    chunksize=CHUNK_SIZE,
    low_memory=False
)

for df in reader_model:

    df["CRASH TIME"] = pd.to_datetime(
        df["CRASH TIME"],
        format="%H:%M",
        errors="coerce"
    )

    df["HOUR"] = df["CRASH TIME"].dt.hour

    df["CRASH DATE"] = pd.to_datetime(
        df["CRASH DATE"],
        errors="coerce"
    )

    df["DAY_OF_WEEK"] = (
        df["CRASH DATE"]
        .dt.day_name()
    )

    df["INJURED"] = pd.to_numeric(
        df["NUMBER OF PERSONS INJURED"],
        errors="coerce"
    ).fillna(0)

    df["KILLED"] = pd.to_numeric(
        df["NUMBER OF PERSONS KILLED"],
        errors="coerce"
    ).fillna(0)

    # Severe = injury OR fatal crash
    df["SEVERE"] = (
        (df["INJURED"] > 0)
        |
        (df["KILLED"] > 0)
    ).astype(int)

    df = df[
        [
            "SEVERE",
            "HOUR",
            "BOROUGH"
        ]
    ].dropna()

    model_chunks.append(df)


model_df = pd.concat(
    model_chunks,
    ignore_index=True
)


# ============================================================
# LOGISTIC REGRESSION
# ============================================================

print("\nRunning logistic regression...")

# To keep the model manageable while preserving
# the full descriptive analysis, use a reproducible
# random sample for inference.
#
# The full 2.27M records were already used for
# descriptive statistics above.

MODEL_SAMPLE_SIZE = min(
    300_000,
    len(model_df)
)

model_sample = (
    model_df
    .sample(
        n=MODEL_SAMPLE_SIZE,
        random_state=42
    )
)

# Create time-period categories
model_sample["TIME_PERIOD"] = (
    model_sample["HOUR"]
    .apply(classify_time_period)
)

# Remove Unknown
model_sample = model_sample[
    model_sample["TIME_PERIOD"] != "Unknown"
]

# Logistic regression
#
# Severe crash probability as a function of:
# time period + borough

formula = (
    "SEVERE ~ C(TIME_PERIOD) + C(BOROUGH)"
)

model = smf.logit(
    formula=formula,
    data=model_sample
).fit(
    disp=False
)

# Odds ratios
params = model.params
conf = model.conf_int()

odds_ratio = np.exp(params)
conf_lower = np.exp(conf[0])
conf_upper = np.exp(conf[1])

logistic_results = pd.DataFrame({

    "Variable": params.index,

    "Odds_Ratio": odds_ratio.values,

    "CI_Lower_95": conf_lower.values,

    "CI_Upper_95": conf_upper.values,

    "P_Value": model.pvalues.values
})

logistic_results.to_csv(
    TABLES / "logistic_regression_odds_ratios.csv",
    index=False
)

# Full text summary
with open(
    TABLES / "logistic_regression_summary.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write(
        model.summary().as_text()
    )


# ============================================================
# FIGURE 1 — SEVERITY BY TIME PERIOD
# ============================================================

plot_data = time_pivot[
    [
        "No Injury",
        "Injury",
        "Fatal"
    ]
]

plot_data.plot(
    kind="bar",
    stacked=True,
    figsize=(11, 6)
)

plt.xlabel("Time Period")
plt.ylabel("Number of Crashes")

plt.title(
    "Crash Severity Distribution by Time Period"
)

plt.xticks(rotation=20)

plt.legend(
    title="Severity"
)

plt.tight_layout()

plt.savefig(
    FIGURES / "08_severity_by_time_period.png",
    dpi=250
)

plt.close()


# ============================================================
# FIGURE 2 — FATALITY RATE BY TIME
# ============================================================

plt.figure(figsize=(10, 6))

plt.bar(
    time_pivot.index,
    time_pivot["Fatal_Per_1000"]
)

plt.xlabel("Time Period")

plt.ylabel(
    "Fatal crashes per 1,000 crashes"
)

plt.title(
    "Fatal Crash Rate by Time Period"
)

plt.xticks(rotation=20)

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    FIGURES / "09_fatality_rate_by_time.png",
    dpi=250
)

plt.close()


# ============================================================
# FIGURE 3 — BOROUGH FATALITY RATE
# ============================================================

plt.figure(figsize=(10, 6))

plt.bar(
    borough_pivot.index,
    borough_pivot["Fatal_Per_1000"]
)

plt.xlabel("Borough")

plt.ylabel(
    "Fatal crashes per 1,000 crashes"
)

plt.title(
    "Fatal Crash Rate by NYC Borough"
)

plt.xticks(rotation=30)

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    FIGURES / "10_fatality_rate_by_borough.png",
    dpi=250
)

plt.close()


# ============================================================
# FIGURE 4 — TOP FACTORS BY FATALITY RATE
# ============================================================

factor_plot = (
    factor_df[
        factor_df["Factor_Records"] >= 1000
    ]
    .sort_values(
        "Fatal_Per_1000_Factor_Records",
        ascending=False
    )
    .head(15)
)

plt.figure(figsize=(11, 7))

plt.barh(
    factor_plot["FACTOR"][::-1],
    factor_plot[
        "Fatal_Per_1000_Factor_Records"
    ][::-1]
)

plt.xlabel(
    "Fatalities per 1,000 factor records"
)

plt.ylabel(
    "Contributing Factor"
)

plt.title(
    "Contributing Factors with Highest Fatality Rate"
)

plt.tight_layout()

plt.savefig(
    FIGURES / "11_factor_fatality_rate.png",
    dpi=250
)

plt.close()


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n============================================")
print("STAGE 2 COMPLETE")
print("============================================")

print(
    f"\nTotal records processed: {total_records:,}"
)

print(
    "\nChi-square — Time vs Severity:"
)

print(
    f"Chi² = {chi2_time:.3f}"
)

print(
    f"p-value = {p_time:.6e}"
)

print(
    f"Cramer's V = {cramers_v_time:.4f}"
)

print(
    "\nChi-square — Borough vs Severity:"
)

print(
    f"Chi² = {chi2_borough:.3f}"
)

print(
    f"p-value = {p_borough:.6e}"
)

print(
    f"Cramer's V = {cramers_v_borough:.4f}"
)

print(
    "\nLogistic regression sample:"
)

print(
    f"{len(model_sample):,} observations"
)

print(
    "\nResults saved to:"
)

print(TABLES)

print(FIGURES)