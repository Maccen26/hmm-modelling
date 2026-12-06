# Data drivers

`uv run python -m drivers.data.main [--room 15]` runs the three commands below in order.

```bash
uv run python -m drivers.data.clean_room_data_anchor "Room 015" ["Room 009" ...]   # raw CO2 -> {DATA_PATH}/room_015/calibrated_anchor/
uv run python -m drivers.data.create_data_plots --room 15                           # Data-chapter figures -> plots/room_015/summary/
uv run python -m drivers.data.create_summary_tables --gap-room 15                   # Data-chapter tables  -> Thesis/Tables/data/
```

## What each file does

| File | Job | Used in the thesis? |
|---|---|---|
| `clean_room_data_anchor.py` | **Cleaning (CLI).** Subtracts a causal fresh-air baseline from the raw CO2 readings (see its docstring for the two update rules), bins to 30 min, splits train → val → test, de-duplicates the thermal feedback and writes `y_*.csv`, `floor_*.csv`, `anchors.csv`, `feedback.csv` and `metadata.csv` | Yes. Every figure and table is built on its output |
| `create_data_plots.py` | **Plotting (CLI).** The Data-chapter figures, written to `plots/room_015/summary/` | Yes, 7 of its 14 figures (see below) |
| `create_summary_tables.py` | **Tables (CLI).** The Data-chapter tables, written to `Thesis/Tables/data/` | Yes, 2 of its 7 tables (see below) |
| `clean_room_data.py` | **Library, no CLI.** Shared helpers to load the raw CO2 and temperature, de-duplicate, split, save and build metadata, plus `add_feedback` (bins the *raw* feedback onto a time index) | Yes, through the scripts above and `simulation/feedback_states` |

### Thesis outputs

| Thesis file | Chapter | Made by |
|---|---|---|
| `Plots/data/room_015_anchor_floor.tex` → `room_015_anchor_floor.png` | Data | `create_data_plots` (`anchor_floor`) |
| `Plots/data/room_015_feedback_temperature.tex` | Data | `create_data_plots` (`feedback_temperature`) |
| `Plots/data/room_015_calibrated_acf_pacf.tex` | Data | `create_data_plots` (`calibrated_acf_pacf`) |
| `Plots/data/room_015_off_days.tex` | Data | `create_data_plots` (`off_days`) |
| `Plots/data/room_015_diurnal_off_days.tex` | Data | `create_data_plots` (`diurnal_off_days`) |
| `Plots/data/room_015_weekly_working_hours.tex` | Data | `create_data_plots` (`weekly_working_hours`) |
| `Plots/data/room_015_split.tex` | Implementation | `create_data_plots` (`split`) |
| `Tables/data/room_015_gaps.tex` | Data | `create_summary_tables` |
| `Tables/data/room_015_feedback_counts.tex` | Data | `create_summary_tables` |

## Not used in the thesis

No whole file is unused. These outputs are made but no chapter includes them:

- **`create_data_plots`**: `raw_gaps`, `raw_interpolation`, `anchor_baseline`, `raw_floor` (its `\input` in `02_Data.tex` is commented out), `calibrated_log`, `diurnal`, `weekly`.
- **`create_summary_tables`**: `raw_removed_readings`, `feedback_counts`, `valid_feedback_counts`, `longest_complete_run`, `raw_co2_quantiles` and `raw_waiting_times` (the last two have commented-out `\input`s in `02_Data.tex`).

## Concerns that are mixed today

The merge plan is in `../README.md`. These are the problems in this folder:

- `create_data_plots` imports its raw loaders (`load_raw`, `raw_dir`, `gap_table`, `option_label`) from the **table** script, and `analysis/comfort_curve` imports `load_feedback` / `filter_repeat_complaints` / `load_raw` from it as well. The raw-file readers are spread over `clean_room_data`, `clean_room_data_anchor`, `create_summary_tables` and `create_data_plots`.
- `create_summary_tables` reruns the cleaning algorithm (`causal_baseline`) for the gap table instead of reading the cleaned output.
- The working hours 08–17 are hard-coded in three places (`create_data_plots`, `models/utils.working_hours`, `simulation/state_analysis`).

**Off days.** Off days are weekends and Danish public holidays from the `holidays` package (`drivers/utils.off_day_mask`). This is the same `off_day` covariate the models are fitted with, so the Data-chapter plots show the data as the models see it. The days between Christmas and New Year (27–29 Dec 2023) are working days, and the DTU holiday sheets in `{DATA_PATH}/raw/dtu/` are not used.
