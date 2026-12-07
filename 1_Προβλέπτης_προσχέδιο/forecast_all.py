"""
ΟΛΑ ΜΑΖΙ: ό,τι κάνουν τα βήματα 1, 2, 3 και 4 σε ένα αρχείο.

    Βήμα 1: make_forecast       φτιάχνει την πρόβλεψη από την αληθινή τιμή:  πρόβλεψη = αληθινή * (1 + σ * z)
    Βήμα 2: load_today          πραγματικά δεδομένα (PV) αντί για εφευρεμένα
    Βήμα 3: το ίδιο για ΖΗΤΗΣΗ, μαζί με το PV
    Βήμα 4: make_log_rows, save_log   το log σε αρχείο CSV: αληθινό, πρόβλεψη, λάθος

σ  (error_level) = πόσο λάθος είναι η πρόβλεψη. 0 = τέλεια, 0.3 = λάθος της τάξης του 30 %.
z  = αριθμός από κανονική κατανομή (μέσος 0, τυπική απόκλιση 1), νέος για κάθε ώρα.

Προβλέπουμε ΜΟΝΟ PV και ζήτηση. Η θερμοκρασία δεν προβλέπεται (είναι δεδομένο του περιβάλλοντος).
Γράφει το forecast_log_all.csv (ίδιο περιεχόμενο με το forecast_log.csv του βήματος 4).

Τρέξιμο:  python forecast_all.py
"""
import csv
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).resolve().parent
LOG_FILE = FOLDER / "forecast_log_all.csv"
COLUMNS = ["hour", "quantity", "true_value", "forecast", "error", "error_pct"]
HOURS_PER_DAY = 24


# ---------------------------------------------------------------- βήμα 1: ο παραγωγός πρόβλεψης
def make_forecast(true_values, error_level, seed=0):
    """Επιστρέφει μία πρόβλεψη για κάθε αληθινή τιμή της λίστας."""
    rng = np.random.default_rng(seed)                      # ίδιο seed = ίδια πρόβλεψη
    forecast = []
    for true_value in true_values:
        random_number = rng.standard_normal()              # τυχαίο λάθος αυτής της ώρας, ο αριθμός z
        value = true_value * (1.0 + error_level * random_number)
        forecast.append(max(0.0, value))                   # αρνητική παραγωγή ή κατανάλωση δεν έχει νόημα, κόβουμε στο 0
    return forecast


# ---------------------------------------------------------------- βήματα 2-3: πραγματικά δεδομένα
def load_today(file_name):
    """Οι 24 ώρες της σημερινής ημέρας από ένα αρχείο με 48 τιμές (σήμερα + αύριο)."""
    two_days = np.load(FOLDER / file_name)
    assert len(two_days) == 2 * HOURS_PER_DAY, "περίμενα 48 τιμές (δύο ημέρες)"
    return list(two_days[:HOURS_PER_DAY])


# ---------------------------------------------------------------- βήμα 4: το log
def make_log_rows(true_values_by_quantity, error_level, seed_by_quantity):
    """Μία γραμμή του log για κάθε ώρα και κάθε μέγεθος."""
    rows = []
    for quantity, true_values in true_values_by_quantity.items():
        forecast = make_forecast(true_values, error_level, seed=seed_by_quantity[quantity])
        for hour in range(len(true_values)):
            error = forecast[hour] - true_values[hour]
            error_pct = error / true_values[hour] * 100 if true_values[hour] > 0 else ""
            rows.append([hour, quantity, round(true_values[hour], 4), round(forecast[hour], 4),
                         round(error, 4), round(error_pct, 1) if error_pct != "" else ""])
    return rows


def save_log(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        writer.writerows(rows)


if __name__ == "__main__":
    true_pv = load_today("pv_home0_48h.npy")
    true_demand = load_today("loads_home0_48h.npy")

    # Διαφορετικό seed για κάθε μέγεθος, ώστε τα λάθη τους να μην είναι ίδια
    forecast_pv = make_forecast(true_pv, error_level=0.3, seed=1)
    forecast_demand = make_forecast(true_demand, error_level=0.3, seed=2)

    print("       |        PV (kWh)         |      ΖΗΤΗΣΗ (kWh)")
    print("ώρα    | αληθινό  πρόβλ.  λάθος  | αληθινό  πρόβλ.  λάθος")
    for hour in range(HOURS_PER_DAY):
        e_pv = forecast_pv[hour] - true_pv[hour]
        e_dem = forecast_demand[hour] - true_demand[hour]
        print(f"{hour:3d}    | {true_pv[hour]:7.2f} {forecast_pv[hour]:7.2f} {e_pv:+7.2f}  | "
              f"{true_demand[hour]:7.2f} {forecast_demand[hour]:7.2f} {e_dem:+7.2f}")

    rows = make_log_rows({"pv": true_pv, "demand": true_demand}, error_level=0.3,
                         seed_by_quantity={"pv": 1, "demand": 2})
    save_log(rows, LOG_FILE)
    print("\nΑποθηκεύτηκε:", LOG_FILE)

    # Έλεγχοι:
    assert min(true_pv) >= 0 and min(true_demand) >= 0, "PV και ζήτηση δεν μπορεί να είναι αρνητικά"
    assert make_forecast(true_pv, 0.0) == true_pv, "με σ=0 η πρόβλεψη πρέπει να είναι η αλήθεια"
    assert make_forecast(true_demand, 0.0) == true_demand, "με σ=0 η πρόβλεψη πρέπει να είναι η αλήθεια"
    assert min(make_forecast(true_pv, 2.0, seed=5)) >= 0, "δεν επιτρέπεται αρνητική τιμή"
    assert make_forecast(true_pv, 0.3, seed=7) == make_forecast(true_pv, 0.3, seed=7), "ίδιο seed, ίδια πρόβλεψη"
    assert len(rows) == 2 * HOURS_PER_DAY, "περίμενα 24 ώρες x 2 μεγέθη = 48 γραμμές"
    print("Οι έλεγχοι πέρασαν.")
