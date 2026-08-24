# NYC Motor Vehicle Crash Severity & Safety Analysis

## Project Overview

This project analyzes the NYC Motor Vehicle Collisions – Crashes dataset to identify temporal, spatial, road-user, and contributing-factor patterns associated with crash severity.

The analysis uses the complete available crash dataset containing 2,269,187 crash records covering the period from July 2012 to June 2026.

The project combines transportation engineering concepts with Python-based data analysis and statistical modelling.

---

## Objectives

The main objectives of this project are:

- Analyze temporal patterns in motor vehicle crashes.
- Compare crash frequency and severity across NYC boroughs.
- Examine crash severity during different periods of the day.
- Identify frequently recorded contributing factors.
- Compare contributing factors based on their association with fatalities.
- Analyze injuries and fatalities among pedestrians, cyclists, and motorists.
- Test whether crash severity is statistically associated with time period and borough.
- Develop a logistic regression model for injury/fatal crash severity.

---

## Dataset

### Source

NYC Open Data — Motor Vehicle Collisions – Crashes

The dataset contains information about reported motor vehicle crashes in New York City.

### Dataset characteristics

- Records analyzed: **2,269,187**
- Number of original variables: **29**
- Data period: **July 1, 2012 – June 11, 2026**
- Processing method: **Chunk-based processing using Pandas**

The complete raw dataset is not included in this repository because of its large file size.

The dataset can be obtained from the official NYC Open Data portal.

---

## Variables Used

The analysis uses variables related to:

### Crash timing

- CRASH DATE
- CRASH TIME

### Location

- BOROUGH
- ZIP CODE
- LATITUDE
- LONGITUDE
- LOCATION
- ON STREET NAME
- CROSS STREET NAME
- OFF STREET NAME

### Crash severity

- NUMBER OF PERSONS INJURED
- NUMBER OF PERSONS KILLED

### Road-user safety

- NUMBER OF PEDESTRIANS INJURED
- NUMBER OF PEDESTRIANS KILLED
- NUMBER OF CYCLIST INJURED
- NUMBER OF CYCLIST KILLED
- NUMBER OF MOTORIST INJURED
- NUMBER OF MOTORIST KILLED

### Contributing factors

- CONTRIBUTING FACTOR VEHICLE 1
- CONTRIBUTING FACTOR VEHICLE 2
- CONTRIBUTING FACTOR VEHICLE 3
- CONTRIBUTING FACTOR VEHICLE 4
- CONTRIBUTING FACTOR VEHICLE 5

### Vehicle information

- VEHICLE TYPE CODE 1
- VEHICLE TYPE CODE 2
- VEHICLE TYPE CODE 3
- VEHICLE TYPE CODE 4
- VEHICLE TYPE CODE 5

---

## Methodology

The analysis was performed in multiple stages.

### 1. Data Processing

The original dataset is approximately 500 MB.

Instead of loading the entire dataset into memory, the data were processed in chunks of 100,000 records.

This allowed the complete dataset to be analyzed without requiring the entire file to remain in memory.

---

### 2. Crash Severity Classification

Each crash was classified into three categories:

- **No Injury** — no reported injury or fatality
- **Injury** — at least one reported injury but no fatality
- **Fatal** — at least one reported fatality

---

### 3. Temporal Analysis

Crash patterns were analyzed according to:

- Hour of day
- Time period
- Day of week
- Month
- Year

Time periods were classified as:

- Night
- Morning Peak
- Midday
- Evening Peak

---

### 4. Spatial Analysis

Crash frequency and severity were compared across NYC boroughs.

Latitude and longitude information was also used to examine the spatial distribution of crash locations.

---

### 5. Contributing-Factor Analysis

Contributing factors reported for vehicles involved in crashes were aggregated and compared.

Two different aspects were examined:

1. Frequency of recorded contributing factors.
2. Fatalities associated with each factor record.

This distinction is important because the most frequently recorded factor is not necessarily the factor with the highest fatality association.

---

### 6. Road-User Analysis

The project compares:

- Pedestrians
- Cyclists
- Motorists

using reported injury and fatality counts.

---

## Statistical Analysis

### Chi-Square Tests

Chi-square tests were used to examine whether crash severity was associated with:

- Time period
- Borough

### Results

#### Time Period vs Crash Severity

- Chi-square = **8372.956**
- p-value < **0.001**
- Cramer's V = **0.043**

The relationship is statistically significant, but the effect size is small.

#### Borough vs Crash Severity

- Chi-square = **6441.634**
- p-value < **0.001**
- Cramer's V = **0.045**

The relationship is statistically significant, but again the effect size is small.

---

## Logistic Regression

A logistic regression model was developed to estimate the association between crash severity and:

- Time period
- Borough

The dependent variable was:

**SEVERE = 1** for an injury or fatal crash and **SEVERE = 0** otherwise.

A reproducible sample of 300,000 observations was used for the logistic regression model.

The model converged successfully.

The model should be interpreted as an association model rather than a causal model.

---

## Key Findings

### Temporal Patterns

Crash frequency is concentrated during the afternoon and evening periods.

The highest hourly crash volumes occur around the afternoon/evening peak.

However, night-time crashes show a substantially higher severity profile than daytime periods.

---

### Borough Patterns

Brooklyn has the highest number of recorded crashes among the boroughs analyzed.

However, raw crash frequency should not be interpreted directly as crash risk because traffic exposure data were not incorporated.

Staten Island has the highest fatal-crash rate per 1,000 recorded crashes among the analyzed boroughs.

---

### Contributing Factors

Driver Inattention/Distraction is the most frequently recorded contributing factor.

However, factors such as Unsafe Speed and Traffic Control Disregarded show substantially higher fatality rates per factor record.

Therefore:

> The most common contributing factor is not necessarily the factor with the highest fatality association.

---

### Road-User Safety

Pedestrians account for a particularly high number of fatalities in the aggregated road-user analysis.

This highlights the importance of examining vulnerable road-user safety separately from overall motor-vehicle crash frequency.

---

## Visualizations

The project produces visualizations covering:

1. Crashes by hour
2. Crashes by day of week
3. Crashes by borough
4. Crash severity distribution
5. Top contributing factors
6. Road-user injuries and fatalities
7. Spatial crash distribution
8. Severity by time period
9. Fatality rate by time period
10. Fatality rate by borough
11. Fatality rate by contributing factor

---

## Repository Structure

```text
NYC_Crash_Safety_Analysis/
│
├── README.md
├── requirements.txt
│
├── data/
│   └── raw/
│       └── README.md
│
├── results/
│   ├── figures/
│   └── tables/
│
└── src/
    ├── crash_analysis.py
    └── statistical_analysis.py
## Author

**Vivek Shrivas**

M.Tech — Transportation Engineering
## License

This project is intended for educational, analytical, and portfolio purposes.