A prototype framework that allows informed neuronal and neural mass model selection via quantified failure tolerance.

The current implementation is proof-of-concept and includes simulation and export for the heterogeneity axis only.

main_demo.py: a visual demonstration that will produce graphics illustrating the effect of heterogeneity on model output.

hetero_analysis.py: official analysis, saves CSV output into src/data/original/ or src/data/matched/.

sweeper.py: used to conduct homogeneous parameter sweeps that informed operational parameter interval selection.

sensitivity/heterogeneity.py: recalculates scores under the robustness conditions and exports the results.

Set `use_matched_intervals` in `hetero_analysis.py` to `False` for original intervals or `True` to load `src/data/matched_intervals.csv`. Analysis CSVs go to a `seed_N/` folder under `src/data/original/` or `src/data/matched/`. Set seeds in `config.py`; completed seeds are skipped. After changing settings, set `rerun_completed_seeds = True` to replace saved results, then restore `False`. Generated PDF figures are written to `src/data/visuals`.

Data is ignored by Git. On a fresh checkout, run `sweeper.py` to generate matched intervals before running matched analysis.

Commands should be run from repository root. To see what happens when parameter values or simulation durations are manually changed, alter values in config.py.

## Setup:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```
To see the visual demo:

```bash
python3 -m src.demonstrations.main_demo
```

To execute an analysis run or export data:

```bash
python3 -m src.axes.heterogeneity.hetero_analysis
```

To conduct homogeneous parameter sweeps:

```bash
python3 -m src.axes.heterogeneity.sweeper
```

To summarize saved raw scores with 95% confidence intervals (no simulations):

```bash
python3 -m src.axes.heterogeneity.summarize
```

Uses `heterogeneity_seeds` and `use_matched_intervals` from `config.py`. All selected seeds must have score files. Prints a table and saves `score_summary.csv` in the selected condition folder. Intervals describe uncertainty in the mean across sampled populations, not protocol uncertainty; three-seed results are preliminary.

To execute the robustness analysis:

```bash
python3 -m src.sensitivity.heterogeneity
```

## Project structure

```text
./
├── README.md
├── requirements.txt
└── src/
    ├── analysis/
    │   ├── math.py             
    │   ├── sweeps.py           
    │   └── visualization.py    
    ├── axes/
    │   ├── heterogeneity/
    │   │   ├── experiments.py
    │   │   ├── hetero_analysis.py
    │   │   ├── hetero_generation.py
    │   │   ├── scoring.py
    │   │   └── sweeper.py
    │   ├── process_noise/
    │   └── synchronization/
    ├── models/
    │   ├── fhn.py              
    │   └── jansenrit.py        
    ├── sensitivity/
    │   ├── __init__.py
    │   ├── heterogeneity.py
    │   ├── process_noise.py
    │   └── synchronization.py
    ├── demonstrations/
    │   └── main_demo.py
    ├── util/
    │   └── config.py           
    └── data/
        ├── *_features.csv      # Extracted feature values
        ├── *_traces.csv        # Homogeneous and heterogeneous traces
        ├── fragility_scores.csv
        ├── model_fragility_scores.csv
        ├── robustness_scores.csv
        ├── model_robustness_scores.csv
        └── visuals/
```
