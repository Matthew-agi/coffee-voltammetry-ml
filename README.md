# What can an electrical measurement tell us about coffee?

**The shape of the current trace helped predict both coffee strength and roast color.** On six roasts of one Colombian coffee, using the first outward voltage sweep cut the average error by **54% for strength** and **61% for roast color** compared with using total charge alone.

![Charge at different strengths for six roasts, followed by measured versus predicted strength and roast color](results/comparison.png)

Each line on the left represents a different roast. The same amount of charge can come from a stronger dark roast or a weaker light roast. In the two prediction plots, points closer to the dashed line are more accurate. Each point represents a coffee the model did not see during training.

## What the paper showed

[Bumbaugh and colleagues](https://doi.org/10.1038/s41467-026-71526-5) varied the voltage on a platinum electrode immersed in brewed coffee and recorded the current as the voltage went down and back up. They measured the charge passed over part of the first sweep by adding up the current over time after subtracting the background signal.

For each roast, charge rose nearly in a straight line as the coffee got stronger. The slope depended on how dark the beans were. The researchers also showed that material accumulating on the electrode reduced the current on later sweeps.

I [refit the six lines](results/calibration.csv) using the authors’ published charge measurements. The lines explained **97.6% to 99.7%** of the variation in charge within each roast. The slope fell from 31.1 microcoulombs per percentage point of dissolved solids for the lightest roast to 20.4 for the darkest.

## What I tested

Could a model estimate both properties from a current trace when it had never seen that roast? The paper describes how charge, strength and color relate. It does not report errors for this prediction task. The charge comparison below is my own linear model fitted to the authors’ measurements.

I held out all five strengths of one roast, trained on the other five roasts and repeated this for all six. That gave **30 predictions per target**. To choose between ridge regression and partial least squares (PLS), I took turns setting aside one of the five training roasts. I used the same procedure to choose how complex each model should be. Neither measured strength nor measured color went into these models.

Each number below is the average absolute difference between the prediction and the measurement. Lower is better. Strength is the percentage of the drink’s mass that comes from dissolved solids (TDS). An error of 0.05 percentage points is the difference between 1.30% and 1.35% TDS. Higher whole-bean Agtron readings mean lighter beans.

| Input | Strength error (percentage points) | Color error (Agtron units) |
|---|---:|---:|
| Training average alone | 0.3279 | 7.55 |
| First-cycle charge, straight line | 0.1065 | 7.47 |
| Charge, allowing a curved relationship | 0.0991 | 6.63 |
| First outward sweep | 0.0488 | **2.88** |
| First complete cycle | 0.0469 | 5.04 |
| First two cycles | 0.0415 | 4.29 |
| First three cycles | **0.0383** | 5.19 |
| First four cycles | 0.0396 | 5.29 |
| All five cycles | 0.0414 | 5.32 |
| Choose one to five cycles using the training roasts | 0.0392 | 4.91 |
| Also let the model choose the first outward sweep | 0.0464 | 3.08 |

The outward sweep beat charge alone on four of six roasts for strength and five of six for color. Later cycles helped more with strength than color. When I gave a separate model the **measured strength** as well as charge, its color error fell from 7.47 to 4.71. That requires an extra measurement.

[Individual predictions](results/cycles_predictions.csv) · [All cycle comparisons](results/cycles_scores.csv) · [Settings chosen in each fold](results/cycles_choices.csv) · [Charge predictions](results/baseline_predictions.csv)

## What the extensions showed

**Different parts of the signal worked best for different questions.** I used PLS to combine correlated current readings into a few predictors. Changes in current between nearby voltages helped estimate strength. The current level on the outward sweep worked well for color.

| Approach | Strength error | Color error |
|---|---:|---:|
| PLS using all 2,201 readings from the first cycle for strength and the outward leg for color | 0.0247 | 2.88 |
| PLS using 22 readings per direction for strength and 55 outward averages for color | 0.0199 | 2.88 |
| PLS choosing the sample spacing on the training roasts | 0.0223 | 3.08 |
| Convolutional network (CNN) | 0.0401 | 4.74 |
| Recurrent network (GRU) | 0.0681 | 3.47 |
| Transformer | 0.0486 | 3.39 |

The first two PLS recipes use the slope of the current trace for strength and the raw current for color. I picked those recipes after comparing many results on these same roasts. **The 0.0199 result is exploratory.** In the third row I chose the spacing separately for each target using only training roasts. That test used individual outward readings for color. All three used five PLS components for strength and three for color. Reducing the number of readings after recording a full cycle does not establish that a shorter measurement would work.

For the CNN and GRU I used the training roasts to choose the duration of training as the learning rate followed a cosine curve. The GRU also varied how gradually training started. For the transformer I used the training roasts to choose the learning rate. Each network result averages predictions from three random starts. These experiments used different inputs and tuning budgets. With only six roasts, they give limited evidence about how the model families would compare on another coffee.

- **More layers and more readings.** Choosing among deeper CNNs gave errors of 0.0443 and 4.34. Keeping the same architecture and learning rate chosen from all eight CNNs, replacing 55 averages per direction with every reading changed the errors from 0.0396 and 4.65 to 0.0509 and 4.38. The extra detail helped color and hurt strength. [Depth](results/depth_nested.csv) · [Resolution](results/full_locked.csv)
- **When to slow training.** Waiting for validation progress to stall before reducing the learning rate raised the CNN’s strength error from 0.0401 to 0.0533. I also tested constant, linear and cosine schedules, gradual starts and a CNN followed by a GRU. [Training schedules](results/schedules_summary.csv) · [Validation results](results/patience_selected.csv)
- **Electrode buildup.** In all 30 conditions the average current magnitude between roughly −0.55 and −0.75 V fell on every cycle. The median drop by cycle five was 67%. Fitting an exponential curve to cycles one through four predicted the fifth within 3.38% of the first signal, compared with 4.02% for repeating the fourth reading. Using only the relative losses to predict strength and color gave errors of 0.1960 and 6.64. This window measures signal loss and uses a different calculation from the paper’s charge measurement. [Signal loss](results/fouling.csv) · [Prediction errors](results/founder.csv)
- **Unseen strengths.** I also held out one dilution level across all six familiar roasts. The smaller PLS recipe gave errors of 0.0296 and 2.45. This answers a different question from predicting a new roast.
- **Shuffled labels.** I shuffled strength within each roast and reassigned color across roasts. For the outward sweep, the typical shuffled errors were 0.3513 and 9.17. This checks whether the real labels carry a useful signal. [Shuffle results](results/features_permutation.csv) · [Transformer results](results/attention_nested.csv) · [PLS results](results/attention_pls.csv)

## What these data can establish

The [Figshare data, version 2](https://doi.org/10.6084/m9.figshare.30811541.v2) cover one coffee in this comparison. Measurements from the same batch or session may share patterns that the models can learn. I explored multiple approaches on the same six roasts. Testing fresh batches and other coffees would show whether the gains hold up. These tests predict strength and roast color. They do not measure flavor, preference, caffeine or individual acids.

I used the “Python Data” sheet of Figure3d for the labels and charge. The paper’s Figure 3d caption refers to ground coffee. The workbook calls the column “Agtron Whole,” so I report whole-bean color. S11 through S16 contain the traces. For roast 1b, dilution 2, I used the repeat that matches Figure3b. For roast 1e, I averaged three runs per strength. Repeats never count as additional coffees.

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
