# Helsinki Winter Cycling Demand

This project investigates how winter weather and surrounding socioeconomic characteristics relate to daily cycling demand at 21 cycling counters in Helsinki. It also examines which locations may be particularly sensitive to adverse winter conditions and could warrant further investigation for winter maintenance.

The analysis identifies associations and predictive patterns; it does not establish the causal effect of winter maintenance.

## Project structure

```text
SUTDurbantransport/
├── README.md
├── resources/data/
│   ├── raw/          # Original source files
│   ├── interim/      # Cleaned and intermediate datasets
│   └── processed/    # Integrated data, audit and model outputs
└── src/python/
    ├── train_test_machine_learning.py
    └── data/preprocessing/
        └── *.py
```

Keep raw source files unchanged. Processing scripts are in `src/python/data/preprocessing/`; the machine-learning script is in `src/python/`.

## Data

- **Cycling:** Hourly counts from 21 Helsinki counters are aggregated to daily totals. Winter is defined as December–March. The daily dataset covers 1 January 2014–31 March 2026.
- **Weather:** Daily FMI observations from Helsinki Kaisaniemi, joined by calendar date. Weather coverage begins 1 December 2014.
- **Income and population:** Statistics Finland postal-code data for 2014–2024. Local context is defined as each counter's postal-code area plus adjacent areas. Population includes all ages. Local income summaries are averages/medians of area-level median incomes, not pooled neighbourhood medians.
- **Car ownership:** Helsinki household data observed in 2015, 2017, 2020 and 2022. Counter neighbourhoods use 2024 statistical-area boundaries.

### Estimated car-ownership years

| Years | Treatment |
|---|---|
| 2015, 2017, 2020, 2022 | Observed |
| 2016, 2018, 2019, 2021 | Linear interpolation |
| 2014 | Backcast using area-specific average annual growth |
| 2023–2024 | Extrapolation using area-specific average annual growth |
| 2025–2026 | Unavailable; left missing |

The 2013 observations in the overwritten source workbook relate to Espoo and Kauniainen, not Helsinki, so they are not used as Helsinki interpolation endpoints. Retain the car-ownership source flags (`observed`, `interpolated`, `backcast`, `extrapolated`, `unavailable`) in analyses.

### Weather assumptions

Estimated snowfall is measured precipitation on days when mean temperature is at or below 0°C; estimated rainfall is precipitation when mean temperature is above 0°C. These are proxies, not measured precipitation phases. The FMI daily accumulation period may not align exactly with the cycling calendar day.

## Processing and analysis

Run the scripts in this general order:

1. Standardise hourly cycling counts into daily winter totals and identify complete days.
2. Standardise FMI daily weather data.
3. Prepare income, population and car-ownership data and counter neighbourhood mappings.
4. Merge cycling, socioeconomic and weather variables.
5. Run `interpolate_extrapolate_car_ownership.py` to create the final car-ownership estimates.
6. Run `audit_final_dataset.py` to create quality reports in `resources/data/processed/quality_audit/`.
7. Run `src/python/train_test_machine_learning.py` to train and evaluate machine-learning models. Outputs are saved in `resources/data/processed/machine_learning/`.

The current final analysis dataset is:

```text
resources/data/processed/winter_cycling_complete_dataset_interpolated_car_ownership.csv
```

## Data-quality and modelling rules

The final audit reports 32,445 rows, 21 counters and no duplicate date-counter records. It identified 6,305 incomplete/missing cycling counts and 577 zero counts classified as counting-system malfunctions.

For modelling:

- Exclude rows where `is_complete` is false or `cyclist_count` is missing.
- Exclude zero cyclist counts, which are treated as faulty observations in this project.
- Do not replace missing or incomplete counts with zero.
- Exclude rows missing predictors required by a particular model.
- Limit the current machine-learning analysis to 2014–2024; the socioeconomic analysis is limited by variable availability.

The machine-learning workflow compares Poisson regression, Random Forest, Extra Trees, Histogram Gradient Boosting and a dummy baseline. It uses a chronological 70/30 split by unique dates, keeping all counters from a date in the same partition. Model scores should be evaluated on the held-out test period.

## Important limitations

- Interpolated, backcast and extrapolated car-ownership values are estimates, not observed annual statistics.
- The snowfall/rainfall classification is a simplifying temperature-based assumption.
- Postal-code and statistical-area neighbourhoods approximate counter surroundings; they do not represent individual cyclists' residences or actual route connectivity.
- Neighbourhoods for different counters can overlap.
- The data do not contain maintenance schedules or measured path conditions. The project can identify weather-sensitive locations for further investigation, but cannot prove the effect of maintenance.
- Machine-learning feature importance measures predictive usefulness, not causal influence or the direction of an effect.

## Environment

Run scripts using the project's PyCharm virtual environment. Typical dependencies include `pandas`, `numpy`, `geopandas`, `shapely`, `scikit-learn`, `matplotlib` and `openpyxl`. Record the final environment with:

```bash
pip freeze > requirements.txt
```
