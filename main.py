import fastf1
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# F1 RACE STRATEGY PREDICTOR
# ============================================================

DEFAULT_PIT_STOP_TIME = 22
MIN_STINT_LAPS = 5


# ============================================================
# ENTER RACE SETTINGS
# ============================================================

print("=" * 50)
print("       F1 RACE STRATEGY PREDICTOR")
print("=" * 50)

RACE_YEAR = int(input("Enter race year (e.g. 2025): "))
RACE_NAME = input("Enter race name (e.g. Spanish Grand Prix): ")
DRIVER = input("Enter driver abbreviation (e.g. VER): ").strip().upper()

pit_input = input(
    f"Estimated pit-stop time loss in seconds "
    f"[{DEFAULT_PIT_STOP_TIME}]: "
).strip()

PIT_STOP_TIME = (
    float(pit_input) if pit_input else DEFAULT_PIT_STOP_TIME
)


# ============================================================
# LOAD RACE DATA
# ============================================================

print("\nLoading race data from FastF1...")

session = fastf1.get_session(
    RACE_YEAR,
    RACE_NAME,
    "R"
)

session.load()

print("\nRace loaded successfully!")
print(f"Race: {session.event.EventName}")
print(f"Year: {RACE_YEAR}")
print(f"Driver selected: {DRIVER}")


# ============================================================
# SELECT THE DRIVER'S VALID LAPS
# ============================================================

driver_laps = session.laps[
    (session.laps["Driver"] == DRIVER)
    & (session.laps["LapTime"].notna())
].copy()

if driver_laps.empty:
    available_drivers = sorted(
        session.laps["Driver"].dropna().unique()
    )

    raise ValueError(
        f"No timed laps found for {DRIVER}.\n"
        f"Available driver abbreviations: {available_drivers}"
    )


# ============================================================
# DETERMINE RACE DISTANCE
# ============================================================

RACE_LAPS = int(session.laps["LapNumber"].max())

if RACE_LAPS <= 0:
    raise ValueError("Could not determine the race distance.")

print(f"Race distance detected: {RACE_LAPS} laps")


# ============================================================
# CLEAN THE DATA
# ============================================================

driver_laps["LapTimeSeconds"] = (
    driver_laps["LapTime"].dt.total_seconds()
)

clean_laps = driver_laps[
    (driver_laps["LapTimeSeconds"] < 120)
    & (driver_laps["LapTimeSeconds"] > 70)
    & (driver_laps["PitOutTime"].isna())
    & (driver_laps["PitInTime"].isna())
    & (driver_laps["TyreLife"].notna())
    & (driver_laps["Compound"].notna())
].copy()

if clean_laps.empty:
    raise ValueError(
        "No valid laps remained after cleaning the driver's data."
    )

print(f"Clean laps: {len(clean_laps)}")


# ============================================================
# GRAPH 1: TYRE AGE VS LAP TIME
# ============================================================

plt.figure()

plt.scatter(
    clean_laps["TyreLife"],
    clean_laps["LapTimeSeconds"]
)

plt.xlabel("Tyre Age (laps)")
plt.ylabel("Lap Time (seconds)")
plt.title(
    f"Tyre Age vs Lap Time - "
    f"{RACE_YEAR} {RACE_NAME} ({DRIVER})"
)

plt.tight_layout()
plt.show()


# ============================================================
# GRAPH 2: TYRE AGE VS LAP TIME BY COMPOUND
# ============================================================

plt.figure()

for compound in clean_laps["Compound"].unique():

    compound_laps = clean_laps[
        clean_laps["Compound"] == compound
    ]

    plt.scatter(
        compound_laps["TyreLife"],
        compound_laps["LapTimeSeconds"],
        label=compound
    )

plt.xlabel("Tyre Age (laps)")
plt.ylabel("Lap Time (seconds)")
plt.title(f"Tyre Age vs Lap Time by Compound - {DRIVER}")
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================
# AVERAGE LAP TIME BY COMPOUND
# ============================================================

average_lap_times = (
    clean_laps
    .groupby("Compound")["LapTimeSeconds"]
    .mean()
)

print("\n--- Average Lap Time by Compound ---")
print(average_lap_times.round(3))


# ============================================================
# TYRE DEGRADATION MODELS
# ============================================================

# The model is:
# Lap time = intercept + slope * tyre age
#
# The slope estimates how lap time changes as the tyre ages.

tyre_models = {}
degradation = {}

for compound in clean_laps["Compound"].unique():

    compound_laps = clean_laps[
        clean_laps["Compound"] == compound
    ]

    if (
        len(compound_laps) >= 3
        and compound_laps["TyreLife"].nunique() >= 2
    ):

        slope, intercept = np.polyfit(
            compound_laps["TyreLife"],
            compound_laps["LapTimeSeconds"],
            1
        )

        tyre_models[compound] = (slope, intercept)
        degradation[compound] = slope


print("\n--- Tyre Degradation Rates ---")

for compound, rate in degradation.items():

    print(
        f"{compound}: {rate:.3f} seconds per lap"
    )

if len(tyre_models) < 2:
    raise ValueError(
        "Not enough usable tyre compounds to compare strategies. "
        "Try a different race or driver."
    )


# ============================================================
# GRAPH 3: TYRE DEGRADATION MODEL
# ============================================================

plt.figure()

for compound, (slope, intercept) in tyre_models.items():

    compound_laps = clean_laps[
        clean_laps["Compound"] == compound
    ]

    x = np.linspace(
        compound_laps["TyreLife"].min(),
        compound_laps["TyreLife"].max(),
        100
    )

    y = intercept + slope * x

    plt.plot(
        x,
        y,
        label=f"{compound} regression"
    )

    plt.scatter(
        compound_laps["TyreLife"],
        compound_laps["LapTimeSeconds"],
        alpha=0.3
    )

plt.xlabel("Tyre Age (laps)")
plt.ylabel("Lap Time (seconds)")
plt.title(f"Tyre Degradation Model - {RACE_YEAR} {RACE_NAME}")
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================
# LAP-TIME PREDICTION
# ============================================================

def predict_lap_time(compound, tyre_age):
    """
    Predict lap time in seconds using the tyre degradation model.
    """

    if compound not in tyre_models:
        raise ValueError(
            f"No tyre model available for {compound}."
        )

    slope, intercept = tyre_models[compound]

    predicted_time = intercept + slope * tyre_age

    return predicted_time


# ============================================================
# TEST LAP-TIME PREDICTIONS
# ============================================================

print("\n--- Lap Time Predictions at 10 Laps of Tyre Age ---")

for compound in tyre_models:

    predicted = predict_lap_time(
        compound,
        10
    )

    print(
        f"{compound}: {predicted:.2f} seconds"
    )


# ============================================================
# TEST DIFFERENT TYRE AGES
# ============================================================

print("\n--- Tyre Age Test ---")

for age in [1, 5, 10, 15, 20]:

    print(f"\nTyre age: {age} laps")

    for compound in tyre_models:

        predicted = predict_lap_time(
            compound,
            age
        )

        print(
            f"{compound}: {predicted:.2f} seconds"
        )


# ============================================================
# RACE SIMULATOR
# ============================================================

def calculate_stint_time(
    compound,
    starting_age,
    number_of_laps
):
    """
    Calculate the predicted time for a single stint.
    """

    total_time = 0

    for lap in range(number_of_laps):

        tyre_age = starting_age + lap

        lap_time = predict_lap_time(
            compound,
            tyre_age
        )

        total_time += lap_time

    return total_time


# ============================================================
# TEST A 20-LAP STINT
# ============================================================

print("\n--- 20-Lap Stint Test ---")

for compound in tyre_models:

    stint_time = calculate_stint_time(
        compound,
        1,
        20
    )

    print(
        f"{compound}: {stint_time:.2f} seconds"
    )


# ============================================================
# STRATEGY TIME CALCULATION
# ============================================================

def calculate_strategy_time(stints):
    """
    Calculate total predicted race time, including pit-stop losses.

    Each stint contains:
    (compound, starting tyre age, number of laps)
    """

    total_time = 0

    for compound, starting_age, laps in stints:

        total_time += calculate_stint_time(
            compound,
            starting_age,
            laps
        )

    number_of_pit_stops = len(stints) - 1

    total_time += number_of_pit_stops * PIT_STOP_TIME

    return total_time


# ============================================================
# CREATE A CUSTOM STRATEGY
# ============================================================

def create_custom_strategy(compounds, stint_lengths):
    """
    Create a strategy from tyre compounds and stint lengths.
    """

    if len(compounds) != len(stint_lengths):
        raise ValueError(
            "The number of compounds must match the number of stints."
        )

    strategy = []

    for compound, laps in zip(compounds, stint_lengths):

        if compound not in tyre_models:
            raise ValueError(
                f"No model available for {compound} tyres."
            )

        strategy.append(
            (compound, 1, laps)
        )

    return strategy


# ============================================================
# CREATE AN EQUAL-LENGTH STRATEGY
# ============================================================

def create_strategy(compounds, race_laps):
    """
    Divide the race distance as evenly as possible between stints.
    """

    number_of_stints = len(compounds)

    base_laps = race_laps // number_of_stints
    extra_laps = race_laps % number_of_stints

    stint_lengths = []

    for i in range(number_of_stints):

        laps = base_laps

        if i < extra_laps:
            laps += 1

        stint_lengths.append(laps)

    return create_custom_strategy(
        compounds,
        stint_lengths
    )


# ============================================================
# OPTIMISE A TWO-COMPOUND STRATEGY
# ============================================================

def optimise_two_compound_strategy(
    first_compound,
    second_compound
):
    """
    Test different stint lengths and return the fastest split.
    """

    best_strategy = None
    best_time = float("inf")

    for first_laps in range(
        MIN_STINT_LAPS,
        RACE_LAPS - MIN_STINT_LAPS + 1
    ):

        second_laps = RACE_LAPS - first_laps

        strategy = create_custom_strategy(
            [first_compound, second_compound],
            [first_laps, second_laps]
        )

        total_time = calculate_strategy_time(strategy)

        if total_time < best_time:

            best_time = total_time
            best_strategy = strategy

    return best_strategy, best_time


# ============================================================
# OPTIMISE A THREE-COMPOUND STRATEGY
# ============================================================

def optimise_three_compound_strategy(
    first_compound,
    second_compound,
    third_compound
):
    """
    Test different three-stint combinations.
    """

    best_strategy = None
    best_time = float("inf")

    for first_laps in range(
        MIN_STINT_LAPS,
        RACE_LAPS - 2 * MIN_STINT_LAPS + 1
    ):

        for second_laps in range(
            MIN_STINT_LAPS,
            RACE_LAPS - first_laps - MIN_STINT_LAPS + 1
        ):

            third_laps = (
                RACE_LAPS - first_laps - second_laps
            )

            if third_laps < MIN_STINT_LAPS:
                continue

            strategy = create_custom_strategy(
                [
                    first_compound,
                    second_compound,
                    third_compound
                ],
                [
                    first_laps,
                    second_laps,
                    third_laps
                ]
            )

            total_time = calculate_strategy_time(strategy)

            if total_time < best_time:

                best_time = total_time
                best_strategy = strategy

    return best_strategy, best_time


# ============================================================
# FIND AVAILABLE TYRE COMPOUNDS
# ============================================================
# Identify which tyre compounds have usable models.
available_compounds = list(tyre_models.keys())

dry_compounds = [
    compound
    for compound in ["SOFT", "MEDIUM", "HARD"]
    if compound in available_compounds
]

wet_compounds = [
    compound
    for compound in ["INTERMEDIATE", "WET"]
    if compound in available_compounds
]

print("\n--- Available Tyre Compounds ---")
print("All compounds:", ", ".join(available_compounds))
print("Dry compounds:", ", ".join(dry_compounds) or "None")
print("Wet compounds:", ", ".join(wet_compounds) or "None")

if len(dry_compounds) < 2:
    print(
        "\nWarning: Fewer than two dry compounds have usable models. "
        "A dry-tyre strategy comparison is not possible for this driver "
        "using the current data."
    )

if wet_compounds:
    print(
        "Wet-weather tyres were detected. Their lap times should not "
        "be compared directly with dry tyres without accounting for "
        "changing track conditions."
    )
# ============================================================
# OPTIMISE AND COMPARE STRATEGIES
# ============================================================

candidate_results = []

two_compound_orders = [
    ("MEDIUM", "HARD"),
    ("SOFT", "HARD"),
    ("MEDIUM", "SOFT"),
    ("HARD", "MEDIUM"),
    ("HARD", "SOFT"),
    ("SOFT", "MEDIUM")
]

for first_compound, second_compound in two_compound_orders:

    if (
        first_compound in available_compounds
        and second_compound in available_compounds
    ):

        strategy, total_time = optimise_two_compound_strategy(
            first_compound,
            second_compound
        )

        candidate_results.append({
            "name": f"{first_compound} -> {second_compound}",
            "strategy": strategy,
            "time": total_time
        })


# Try three-stint strategies if all three compounds have models.

if all(
    compound in available_compounds
    for compound in ["SOFT", "MEDIUM", "HARD"]
):

    three_compound_orders = [
        ("SOFT", "MEDIUM", "HARD"),
        ("SOFT", "HARD", "MEDIUM"),
        ("MEDIUM", "SOFT", "HARD"),
        ("MEDIUM", "HARD", "SOFT"),
        ("HARD", "SOFT", "MEDIUM"),
        ("HARD", "MEDIUM", "SOFT")
    ]

    for compounds in three_compound_orders:

        strategy, total_time = optimise_three_compound_strategy(
            *compounds
        )

        candidate_results.append({
            "name": " -> ".join(compounds),
            "strategy": strategy,
            "time": total_time
        })


# ============================================================
# RANK STRATEGIES
# ============================================================

candidate_results.sort(
    key=lambda result: result["time"]
)


# ============================================================
# DISPLAY THE STRATEGY LEADERBOARD
# ============================================================

print("\n" + "=" * 50)
print("             STRATEGY LEADERBOARD")
print("=" * 50)

print(f"Race: {RACE_YEAR} {RACE_NAME}")
print(f"Driver: {DRIVER}")
print(f"Race distance used: {RACE_LAPS} laps")
print(f"Pit-stop time loss assumed: {PIT_STOP_TIME:.1f} seconds")

for rank, result in enumerate(candidate_results, start=1):

    stint_summary = " + ".join(
        f"{compound}: {laps} laps"
        for compound, starting_age, laps in result["strategy"]
    )

    print(
        f"{rank}. {result['name']} | "
        f"{stint_summary} | "
        f"{result['time']:.2f} seconds"
    )


# ============================================================
# DISPLAY THE RECOMMENDED STRATEGY
# ============================================================

if candidate_results:

    best = candidate_results[0]

    print("\n" + "=" * 50)
    print("            RECOMMENDED STRATEGY")
    print("=" * 50)

    print(f"Driver: {DRIVER}")
    print(f"Race: {RACE_YEAR} {RACE_NAME}")
    print(f"Strategy: {best['name']}")

    for number, (compound, starting_age, laps) in enumerate(
        best["strategy"],
        start=1
    ):

        print(
            f"Stint {number}: {compound} tyres for {laps} laps"
        )

    print(f"Pit stops: {len(best['strategy']) - 1}")

    print(
        f"Predicted time: {best['time']:.2f} seconds"
    )

else:

    print(
        "No strategies could be calculated. "
        "Check the available tyre compounds and race data."
    )

