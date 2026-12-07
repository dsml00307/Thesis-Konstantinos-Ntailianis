"""
ΒΗΜΑ 3: το ίδιο και για τη ΖΗΤΗΣΗ (κατανάλωση ρεύματος) και για PV

Χρησιμοποιεί τη make_forecast του βήματος 1

loads_home0_48h.npy = ζήτηση ηλεκτρισμού ενός σπιτιού από το περιβάλλον της Φλώρας (batch['loads'])
pv_home0_48h.npy = το PV (βήμα 2)
Χρησιμοποιούμε μόνο τις πρώτες 24 τιμές.
"""
from pathlib import Path

import numpy as np

from forecast_step1 import make_forecast

FOLDER = Path(__file__).resolve().parent
HOURS_PER_DAY = 24


def load_today(file_name):
    """Οι 24 ώρες της σημερινής ημέρας από ένα αρχείο με 48 τιμές."""
    two_days = np.load(FOLDER / file_name)
    assert len(two_days) == 2 * HOURS_PER_DAY, "περίμενα 48 τιμές δύο ημέρες)"
    return list(two_days[:HOURS_PER_DAY])


if __name__ == "__main__":
    true_pv = load_today("pv_home0_48h.npy")
    true_demand = load_today("loads_home0_48h.npy")

    #Διαφορετικό seed ώστε τα λάθη τους να μην είναι ίδια
    forecast_pv = make_forecast(true_pv, error_level=0.3, seed=1)
    forecast_demand = make_forecast(true_demand, error_level=0.3, seed=2)

    print("       |        PV (kWh)         |      ΖΗΤΗΣΗ (kWh)")
    print("ώρα    | αληθινό  πρόβλ.  λάθος  | αληθινό  πρόβλ.  λάθος")
    for hour in range(HOURS_PER_DAY):
        e_pv = forecast_pv[hour] - true_pv[hour]
        e_dem = forecast_demand[hour] - true_demand[hour]
        print(f"{hour:3d}    | {true_pv[hour]:7.2f} {forecast_pv[hour]:7.2f} {e_pv:+7.2f}  | "
              f"{true_demand[hour]:7.2f} {forecast_demand[hour]:7.2f} {e_dem:+7.2f}")

    # Έλεγχοι:
    assert min(true_demand) >= 0, "η ζήτηση δεν μπορεί να είναι αρνητική"
    assert make_forecast(true_demand, 0.0) == true_demand, "με σ=0 η πρόβλεψη πρέπει να είναι η αλήθεια"
    print("\nΟι έλεγχοι πέρασαν.")
