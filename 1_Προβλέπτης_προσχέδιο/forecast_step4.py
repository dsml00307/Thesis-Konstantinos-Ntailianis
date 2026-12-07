"""
ΒΗΜΑ 4: 

Το αρχείο forecast_log.csv ανοίγει σε Excel. Στήλες:
    hour         η ώρα της ημέρας (0 έως 23)
    quantity     "pv" ή "demand"
    true_value   τι συνέβη πραγματικά (kWh)
    forecast     τι περιμέναμε (kWh)
    error        forecast - true_value (kWh)
    error_pct    error / true_value * 100 (κενό όταν η αληθινή τιμή είναι 0)
Αργότερα, μέσα στον κώδικα της Φλώρας, θα προστεθούν εδώ και το state, η ενέργεια και η ανταμοιβή του agent.
"""
import csv
from pathlib import Path

from forecast_step1 import make_forecast
from forecast_step3 import load_today

FOLDER = Path(__file__).resolve().parent
LOG_FILE = FOLDER / "forecast_log.csv" #αρχείο εξόδου στον ίδιο φάκελο
COLUMNS = ["hour", "quantity", "true_value", "forecast", "error", "error_pct"]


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
    true_values = {"pv": load_today("pv_home0_48h.npy"), "demand": load_today("loads_home0_48h.npy")}
    rows = make_log_rows(true_values, error_level=0.3, seed_by_quantity={"pv": 1, "demand": 2})
    save_log(rows, LOG_FILE)

    print("Αποθηκεύτηκε:", LOG_FILE)
    print("Πρώτες γραμμές του log:")
    print(",".join(COLUMNS))
    for row in rows[8:12]:                       #ώρες 8 έως 11 του PV ( γτ εκεί έχει παραγωγή)
        print(",".join(str(value) for value in row))

    # Έλεγχοι:
    assert len(rows) == 2 * 24, "περίμενα 24 ώρες x 2 μεγέθη = 48 γραμμές"
    with open(LOG_FILE, encoding="utf-8") as file:
        assert len(list(csv.reader(file))) == 1 + len(rows), "το αρχείο πρέπει να έχει επικεφαλίδα + 48 γραμμές"
    print("\nΟι έλεγχοι πέρασαν.")
