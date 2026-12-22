# Predicting coffee strength and roast color from cyclic voltammetry

**The first cathodic sweep reduced mean absolute error by 54% for coffee strength and 61% for roast color** relative to linear regression on integrated charge. I evaluated both approaches on six roast levels of one Colombian coffee, holding out one roast at a time.

![Charge at different strengths for six roasts, followed by measured versus predicted strength and roast color](results/comparison.png)

Each line on the left shows the calibration for one roast. A strong dark roast and a weaker light roast can produce the same charge. The dashed lines in the prediction plots indicate perfect agreement with measured values.

## Original study and calibration

[Bumbaugh et al.](https://doi.org/10.1038/s41467-026-71526-5) used cyclic voltammetry to characterize brewed coffee at a platinum electrode. They integrated the background-corrected cathodic current over the hydrogen underpotential deposition region of the first cycle.

Charge increased linearly with total dissolved solids (TDS) at each roast level. Roast color affected the calibration slope. The authors also attributed the decline in current over successive cycles to adsorption of coffee compounds on the electrode.

I [refit the six calibration curves](results/calibration.csv) using the published charge and TDS measurements. Within-roast R² ranged from **0.976 to 0.997**. The slope was 31.1 µC per percentage point of TDS for the lightest roast and 20.4 for the darkest.

## Predicting an unseen roast

The study characterized the relationship between charge, TDS and roast color. I tested whether a voltammogram could predict both TDS and roast color for an unseen roast. The paper reports no prediction errors for this task. I fitted the charge baseline and all comparison models.

I used **nested leave-one-roast-out cross-validation**. In each outer fold, I held out all five concentrations of one roast and trained on the remaining 25 samples. Within each training set, I held out one roast at a time to select the regression method and tune its parameters separately for each target. The candidates were ridge regression and partial least squares (PLS). Neither target served as an input.

The tables report mean absolute error (MAE) across 30 held-out predictions per target. Coffee strength is measured as TDS by mass. Higher whole-bean Agtron values indicate lighter roasts.

| Input | TDS MAE (percentage points) | Roast MAE (Agtron units) |
|---|---:|---:|
| Training-set mean | 0.3279 | 7.55 |
| Integrated charge, linear regression | 0.1065 | 7.47 |
| Integrated charge, polynomial regression | 0.0991 | 6.63 |
| First cathodic sweep | 0.0488 | **2.88** |
| First complete cycle | 0.0469 | 5.04 |
| First two cycles | 0.0415 | 4.29 |
| First three cycles | **0.0383** | 5.19 |
| First four cycles | 0.0396 | 5.29 |
| All five cycles | 0.0414 | 5.32 |
| Cross-validated choice of 1–5 cycles | 0.0392 | 4.91 |
| Cross-validated choice of cathodic sweep or 1–5 cycles | 0.0464 | 3.08 |

The first cathodic sweep reduced TDS error on four of six roasts and color error on five of six relative to the linear charge baseline. Three complete cycles gave the lowest TDS error among the fixed windows. The first cathodic sweep alone gave the lowest color error.

In a separate regression, adding **measured TDS** to integrated charge reduced roast color MAE from 7.47 to 4.71 Agtron units. This model requires an independent TDS measurement.

[Individual predictions](results/cycles_predictions.csv) · [All cycle comparisons](results/cycles_scores.csv) · [Settings chosen in each fold](results/cycles_choices.csv) · [Charge predictions](results/baseline_predictions.csv)

## Feature selection and neural models

**TDS prediction benefited from the first derivative of the current trace. Roast color prediction worked best with the cathodic current itself.** I fitted separate PLS models using five components for TDS and three for color.

| Model | TDS MAE (percentage points) | Roast MAE (Agtron units) |
|---|---:|---:|
| Full-resolution PLS | 0.0247 | 2.88 |
| Compact PLS | 0.0199 | 2.88 |
| PLS with cross-validated sample spacing | 0.0223 | 3.08 |
| Convolutional neural network (CNN) | 0.0401 | 4.74 |
| Gated recurrent unit (GRU) | 0.0681 | 3.47 |
| Transformer | 0.0486 | 3.39 |

I estimated the first derivative with a Savitzky–Golay filter on each sweep. The full-resolution model used all 2,201 first-cycle readings. The compact model used 22 evenly spaced readings per sweep. For color, the full model used 1,101 cathodic current readings and the compact model averaged them into 55 voltage bins.

I selected both configurations after reviewing results across all six roasts. **The compact model’s 0.0199 TDS MAE is exploratory.** When I selected sample spacing within each training fold, TDS MAE rose to 0.0223. That comparison used individual cathodic readings for color. All subsampling took place after acquisition, so acquisition time was unchanged.

For the CNN and GRU, I tuned training duration under cosine learning-rate decay. I also tuned the GRU warmup fraction and the transformer learning rate. I selected these settings on the training roasts and averaged predictions across three random seeds. Input representations and tuning budgets varied across architectures.

[PLS results](results/attention_pls.csv) · [Sample spacing](results/resolution_sparse.csv) · [CNN and GRU results](results/patience_selected.csv) · [Transformer results](results/attention_nested.csv)

## Additional experiments

### CNN depth and voltage resolution

Selecting among the deeper CNNs gave a TDS MAE of 0.0443 and a color MAE of 4.34. I then tested the effect of voltage resolution across all eight CNN architectures. In each fold, I selected the architecture and learning rate using binned inputs and held both fixed for the full-resolution comparison.

Replacing 55 voltage bins per sweep with the original samples increased TDS MAE from 0.0396 to 0.0509 and reduced color MAE from 4.65 to 4.38. [Depth results](results/depth_nested.csv) · [Matched resolution comparison](results/full_locked.csv)

### Learning-rate schedules

I compared constant, linear and cosine schedules with a warmup–stable–decay schedule that triggered decay when validation error plateaued. For the CNN, the plateau trigger increased TDS MAE from 0.0401 with cosine decay to 0.0533. The experiments also covered a GRU and a hybrid CNN–GRU. [Schedule sweep](results/schedules_summary.csv) · [Validation results](results/patience_selected.csv)

### Electrode fouling

I tracked mean cathodic current magnitude between approximately −0.55 and −0.75 V as a proxy for fouling. This metric differs from the study’s background-corrected charge integral. Current magnitude declined on every cycle in all 30 conditions. The median decline from cycle one to cycle five was 67%.

I fitted an exponential decay curve to the first four cycles and predicted the fifth. Mean absolute error was 3.38% of the first-cycle signal. Using the fourth cycle as the prediction gave 4.02%. Relative signal loss alone predicted TDS and roast color poorly, with MAEs of 0.1960 percentage points and 6.64 Agtron units. [Signal loss](results/fouling.csv) · [Prediction errors](results/founder.csv)

### Validation checks

- **Unseen dilution levels.** I held out one dilution level across all six roasts at a time. Compact PLS achieved a TDS MAE of 0.0296 and a color MAE of 2.45. This split tests new concentrations of familiar roasts.
- **Label permutations.** I shuffled TDS within each roast and permuted color labels across roasts. For the first cathodic sweep, median MAE rose to 0.3513 for TDS and 9.17 for color. [Permutation results](results/features_permutation.csv)

## Data and limitations

The [Figshare dataset](https://doi.org/10.6084/m9.figshare.30811541.v2) includes current traces in S11–S16 and charge, TDS and roast color in the “Python Data” sheet of Figure3d. The figure caption refers to ground coffee. I used the workbook’s “Agtron Whole” column and report whole-bean color.

For roast 1b at dilution 2, I retained the replicate that matched Figure3b. For roast 1e, I averaged three replicates per concentration. Each roast–concentration pair contributed one observation.

All 30 observations came from one coffee. Batch and session effects may be confounded with roast level. Repeated model comparisons on the same six roasts also introduce selection bias. Independent batches and other coffees are needed to assess generalization. The analysis covers TDS and roast color. It does not assess sensory quality or individual compound concentrations.

## Run the analysis

Use Python 3.12, Git and curl. Clone the repository with an account that has access, or choose **Code → Download ZIP**, unzip it and open a terminal in that directory.

```bash
git clone https://github.com/Matthew-agi/coffee-voltammetry-ml.git
cd coffee-voltammetry-ml
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py basic
```

On Windows, use `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1` in PowerShell.

The script downloads eight Excel workbooks and checks each file against Figshare’s checksum. If the download fails, put Figure3b.xlsx, Figure3d.xlsx and S11.xlsx through S16.xlsx in `work/data/` and rerun. The basic run fits the charge, ridge and PLS models, models electrode fouling, varies voltage resolution and checks the cycle errors against the saved results.

The [results folder](results/) holds the reference tables. New files go in `work/`. Start with `work/cycles/scores.csv`, `work/cycles/predictions.csv` and `work/resolution/sparse.csv`. Each script also writes a log. Run `python check_results.py` to repeat the checks.

### Run the extensions

Install the extra packages once. The full run trains thousands of networks and can take hours. For a smaller run, choose individual commands below.

```bash
python -m pip install -r neural.txt
python plot.py
python run.py all --workers 2
```

| Command | What it runs |
|---|---|
| `python run.py core` | Charge calibration, cycle count, replicates and electrode fouling |
| `python run.py features resolution` | Smoothing, derivatives, voltage spacing and both PLS models |
| `python run.py shuffle` | Shuffled-label checks |
| `python run.py networks` | CNN and GRU on the cathodic sweep, one cycle and five cycles |
| `python run.py attention` | Transformer, CNN and linear comparisons, including a CNN with the same inputs as PLS |
| `python run.py grid` | Network size, input scaling, resolution and training duration |
| `python run.py curves schedules` | Learning rates, training curves, warmup and decay |
| `python run.py patience` | Validation-triggered learning-rate decay and duration-matched controls |
| `python run.py depth` | CNN depth and residual connections |
| `python run.py full` | Full-resolution CNNs, filter spacing, width, regularization and training length |

The runner includes prerequisites. Open `work/schedules/explorer.html`, `work/patience/viewer.html` or `work/full/explorer.html` after the corresponding run to inspect training curves. The chart above is generated at `work/comparison.png` by `python plot.py` after the basic run.

Some experiments reuse saved predictions. For a clean rerun, rename the `work` folder first. The full-resolution search can use Apple’s GPU. Set `COFFEE_DEVICE=cpu` to force CPU training. Hardware and library versions can change neural results and which settings advance.

To run inference with compact PLS after the basic run, use `python work/resolution/compact.py trace.csv`. Supply one row per cycle, with 2,201 comma-separated current readings in µA and no header. Use the same voltage sequence as the paper, from about 0 to −1.1 V and back. The output columns are TDS percent and whole-bean Agtron. This model uses all 30 conditions for fitting.
