# 🏎️ F1 Race Strategy Predictor

A Python tool that uses real Formula 1 race data to work out the **fastest tyre strategy** for a chosen driver. It models how each tyre compound loses pace as it wears, then simulates and ranks different pit-stop strategies over the full race distance.

Built with [FastF1](https://docs.fastf1.dev/), NumPy and Matplotlib.

---

## What it does

1. Loads lap data for any race from the FastF1 API
2. Cleans the chosen driver's laps (removes in/out laps and outliers)
3. Plots tyre age against lap time, by compound
4. Fits a **tyre degradation model** for each compound (lap time vs tyre age)
5. Simulates every stint and adds the time lost in the pits
6. Optimises stint lengths for one-stop and two-stop strategies
7. Prints a **strategy leaderboard** and a recommended strategy

---

## How it works

**Tyre degradation model.** For each compound, a straight line is fitted to the driver's clean laps using linear regression:

```
lap time = intercept + slope × tyre age
```

The slope is the degradation rate, in seconds lost per lap as the tyre ages.

**Strategy simulation.** A strategy is a list of stints, each with a compound, a starting tyre age and a number of laps. The total race time is:

```
total time = sum of all predicted lap times + (number of pit stops × pit-stop time loss)
```

**Optimisation.** The program tries every valid split of the race distance (each stint must be at least 5 laps) for every compound order, and keeps the fastest. It tests:

- Two-stint strategies (one pit stop), for every order of the available compounds
- Three-stint strategies (two pit stops), when soft, medium and hard all have usable models

---

## Getting started

### Requirements

- Python 3.9 or newer
- An internet connection (FastF1 downloads the race data the first time)

### Installation

```bash
git clone https://github.com/AryanaMoti/F1-Race-Strategy.git
cd F1-Race-Strategy

python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

pip install fastf1 matplotlib numpy
```

### Run it

```bash
python main.py
```

You'll be asked for:

| Prompt | Example |
|---|---|
| Race year | `2024` |
| Race name | `British Grand Prix` |
| Driver abbreviation | `NOR` |
| Pit-stop time loss (seconds) | press Enter for the default of `22` |

The first run for a race can take a minute while the data downloads.

---

## Output

The program shows three graphs:

1. Tyre age vs lap time
2. Tyre age vs lap time, split by compound
3. The fitted tyre degradation model for each compound

Close each graph window to continue. It then prints, in the terminal:

- Average lap time per compound
- Degradation rate per compound (seconds lost per lap)
- Predicted lap times at different tyre ages
- A ranked **strategy leaderboard**
- The **recommended strategy**, with stint lengths, number of pit stops and predicted race time

---

## Limitations

- The model only uses the selected driver's own laps, so the results are only as good as that data. A driver with few laps on a compound may not get a usable model.
- Degradation is assumed to be **linear**. Real tyres often wear in a more curved way (the "cliff").
- It does not account for traffic, safety cars, fuel load getting lighter, weather changes or track evolution.
- Pit-stop time loss is a single fixed estimate.
- Wet-weather compounds are modelled but flagged, because their lap times can't be compared fairly with dry tyres.

---

## Ideas for future work

- Fuel-load correction (cars get faster as they burn fuel)
- Non-linear tyre degradation models
- Safety car and traffic scenarios
- Compare strategies against what the driver actually did
- Compare multiple drivers on the same race

---

## Built with

- [FastF1](https://docs.fastf1.dev/): F1 timing and telemetry data
- [NumPy](https://numpy.org/): regression and maths
- [Matplotlib](https://matplotlib.org/): graphs

---

## Author

**Aryana Moti**, BSc Computer Science student at the University of Surrey

GitHub: [@AryanaMoti](https://github.com/AryanaMoti)
