# What can an electrical measurement tell us about coffee?

**The shape of the current trace helped predict both coffee strength and roast color.** On six roasts of one Colombian coffee, using the first outward voltage sweep cut the average error by **54% for strength** and **61% for roast color** compared with using total charge alone.

![Charge at different strengths for six roasts, followed by measured versus predicted strength and roast color](results/comparison.png)

Each line on the left represents a different roast. The same amount of charge can come from a stronger dark roast or a weaker light roast. In the two prediction plots, points closer to the dashed line are more accurate. Each point represents a coffee the model did not see during training.

## What the paper showed

[Bumbaugh and colleagues](https://doi.org/10.1038/s41467-026-71526-5) used cyclic voltammetry to characterize brewed coffee with a platinum electrode. They integrated the background-corrected cathodic current over the hydrogen underpotential deposition region of the first cycle.

The researchers attributed the progressive reduction in current across successive cycles to electrode fouling.

For each roast, integrated charge increased linearly with total dissolved solids (TDS). The slope depended on roast color. I [refit the six calibration curves](results/calibration.csv) using the published measurements. TDS explained 97.6% to 99.7% of the variation in integrated charge within each roast (R² = 0.976–0.997). The slope fell from 31.1 microcoulombs per percentage point of dissolved solids for the lightest roast to 20.4 for the darkest.

## What I tested

Could we predict both coffee strength and roast color directly from a voltammogram, including roast levels excluded from training? The paper describes how charge, strength and color relate. It does not report errors for this prediction task. The charge comparison below is my own linear model fitted to the authors’ measurements.

I used leave-one-roast-out cross-validation, training on five roast levels and evaluating on all five concentrations of the sixth. This produced 30 out-of-fold predictions per target. I used nested cross-validation to select between ridge regression and partial least squares (PLS) and optimize their hyperparameters independently for each target. Neither measured strength nor measured color went into these models.

I evaluated predictions using mean absolute error (MAE), measured in percentage points of total dissolved solids (TDS) for beverage strength and Agtron units for roast color. An error of 0.05 percentage points is the difference between 1.30% and 1.35% TDS. Higher whole-bean Agtron readings mean lighter beans.

| Input | Strength error (percentage points) | Color error (Agtron units) |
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
| Cross-validated cycle selection (1–5) | 0.0392 | 4.91 |
| Cross-validated cycle selection (including first cathodic sweep) | 0.0464 | 3.08 |

The outward sweep beat charge alone on four of six roasts for strength and five of six for color. Later cycles helped more with strength than color. Adding measured TDS as a second independent variable reduced roast color MAE from 7.47 to 4.71 Agtron units.

[Individual predictions](results/cycles_predictions.csv) · [All cycle comparisons](results/cycles_scores.csv) · [Settings chosen in each fold](results/cycles_choices.csv) · [Charge predictions](results/baseline_predictions.csv)

## What the extensions showed

The optimal signal representation differed between targets. Beverage strength was best predicted using the first derivative of the current trace, while roast color was best predicted using the raw cathodic current. I trained separate PLS models for each target.

| Approach | Strength error | Color error |
|---|---:|---:|
| Full-resolution PLS | 0.0247 | 2.88 |
| Compact PLS | 0.0199 | 2.88 |
| PLS with nested voltage resolution selection | 0.0223 | 3.08 |
| Convolutional neural network (CNN) | 0.0401 | 4.74 |
| Gated recurrent unit (GRU) | 0.0681 | 3.47 |
| Transformer encoder | 0.0486 | 3.39 |

I used a Savitzky–Golay filter to estimate the first derivative of the current trace for strength prediction. For roast color, I used the cathodic current directly. The compact model reduced its inputs to 22 samples per sweep for strength and 55 voltage bins for color. I selected these configurations retrospectively across the six roast levels. The compact model achieved a TDS MAE of 0.0199, compared with 0.0223 when voltage resolution was selected through nested cross-validation. In the third row I chose the spacing separately for each target using only training roasts. That test used individual outward readings for color. All three used five PLS components for strength and three for color. Reducing the number of readings after recording a full cycle does not establish that a shorter measurement would work.

I optimized training duration for the CNN and GRU using cosine learning-rate decay and evaluated multiple warmup durations for the GRU. I selected the transformer's learning rate through nested cross-validation. For each neural architecture, I ensembled predictions across three independent training seeds. These experiments used different inputs and tuning budgets. With only six roasts, they give limited evidence about how the model families would compare on another coffee.

- I evaluated eight CNN architectures, varying network depth, width and residual connections. The deeper architectures achieved a cross-validated MAE of 0.0443 percentage points for TDS and 4.34 Agtron units for roast color. The CNNs predicted roast color more accurately at full resolution and strength more accurately with binned inputs. At fixed architecture and learning rate, increasing resolution from 55 bins to 1,101 readings per sweep reduced color MAE from 4.65 to 4.38 and increased TDS MAE from 0.0396 to 0.0509. [Depth](results/depth_nested.csv) · [Resolution](results/full_locked.csv)
- I compared constant, linear, cosine and warmup–stable–decay schedules. The CNN achieved a TDS MAE of 0.0401 with cosine decay and 0.0533 when a plateau in validation performance triggered decay. I also evaluated a hybrid CNN–GRU architecture that extracted features from individual voltammetric cycles and modeled their evolution across successive cycles. [Training schedules](results/schedules_summary.csv) · [Validation results](results/patience_selected.csv)
- Across all 30 conditions, the cathodic signal weakened with each cycle. By the fifth cycle, the median loss was 67% of the initial signal, measured as the mean current magnitude between −0.55 and −0.75 V. I fitted an exponential decay model to the first four cycles and forecast the fifth-cycle response. Normalized MAE was 3.38%, compared with 4.02% for a persistence baseline. Using only the relative losses to predict strength and color gave errors of 0.1960 and 6.64. This window measures signal loss and uses a different calculation from the paper’s charge measurement. [Signal loss](results/fouling.csv) · [Prediction errors](results/founder.csv)
- I evaluated the compact PLS model using leave-one-dilution-out cross-validation across all six roast levels. The smaller PLS recipe gave errors of 0.0296 and 2.45. This answers a different question from predicting a new roast.
- I estimated the expected prediction error under random label assignment using 999 within-roast permutations of TDS and all 720 permutations of roast color. For the outward sweep, the typical shuffled errors were 0.3513 and 9.17. This checks whether the real labels carry a useful signal. [Shuffle results](results/features_permutation.csv) · [Transformer results](results/attention_nested.csv) · [PLS results](results/attention_pls.csv)

## What these data can establish

The [Figshare data, version 2](https://doi.org/10.6084/m9.figshare.30811541.v2) cover one coffee in this comparison. Measurements from the same batch or session may share patterns that the models can learn. I explored multiple approaches on the same six roasts. Testing fresh batches and other coffees would show whether the gains hold up. These tests predict strength and roast color. They do not measure flavor, preference, caffeine or individual acids.

I used the “Python Data” sheet of Figure3d for the labels and charge. The paper’s Figure 3d caption refers to ground coffee. The workbook calls the column “Agtron Whole,” so I report whole-bean color. S11 through S16 contain the traces.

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

The script downloads eight Excel workbooks and checks each file against Figshare’s checksum. If the download fails, put Figure3b.xlsx, Figure3d.xlsx and S11.xlsx through S16.xlsx in `work/data/` and rerun. The basic run fits the charge, ridge and PLS models, tests electrode buildup, varies the number of readings and checks the cycle errors against the saved results.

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
| `python run.py core` | Charge, cycle counts, repeat measurements and electrode buildup |
| `python run.py features resolution` | Smoothing, slopes, voltage spacing and the two PLS recipes |
| `python run.py shuffle` | Shuffled-label checks |
| `python run.py networks` | CNN and GRU on one direction, one cycle and five cycles |
| `python run.py attention` | Transformer, CNN and linear comparisons, including a CNN with the same inputs as PLS |
| `python run.py grid` | Network size, input scaling, resolution and training duration |
| `python run.py curves schedules` | Learning rates, training curves, warmup and decay |
| `python run.py patience` | Slow training when validation stops improving and compare runs of equal length |
| `python run.py depth` | Deeper CNNs with and without connections that skip layers |
| `python run.py full` | Full-resolution CNNs, filter spacing, width, regularization and training length |

The runner includes prerequisites. Open `work/schedules/explorer.html`, `work/patience/viewer.html` or `work/full/explorer.html` after the corresponding run to inspect training curves. The chart above is generated at `work/comparison.png` by `python plot.py` after the basic run.

Some experiments reuse saved predictions. For a clean rerun, rename the `work` folder first. The full-resolution search can use Apple’s GPU. Set `COFFEE_DEVICE=cpu` to force CPU training. Hardware and library versions can change neural results and which settings advance.

To try the smaller PLS model after the basic run, use `python work/resolution/compact.py trace.csv`. Supply one row per cycle, with 2,201 comma-separated current readings in microamps and no header. Use the same voltage sequence as the paper, from about 0 to −1.1 V and back. The output columns are TDS percent and whole-bean Agtron. This model uses all 30 conditions for fitting.
