"""
ΒΗΜΑ 2: ίδιο με πριν αλλά πραγματικά δεδομένα PV αντί για εφευρεμένα.

Χρησιμοποιεί τη συνάρτηση make_forecast του βήματος 1 (ίδιος φάκελος).

Το αρχείο pv_home0_48h.npy έχει τη σειρά PV ενός σπιτιού από το περιβάλλον της Φλώρας. Συγκεκριμένα 48 τιμές,
24 ώρες της σημερινής ημέρας και 24 ώρες της επόμενης.
Χρησιμοποιούμε μόνο τις πρώτες 24 τιμές.
"""
from pathlib import Path

import numpy as np

from forecast_step1 import make_forecast

DATA_FILE = Path(__file__).resolve().parent / "pv_home0_48h.npy"
HOURS_PER_DAY = 24


if __name__ == "__main__":
    pv_two_days = np.load(DATA_FILE)                       # 48 τιμές
    true_pv = list(pv_two_days[:HOURS_PER_DAY])            # η σημερινή ημέρα, 24 ώρες

    forecast = make_forecast(true_pv, error_level=0.3, seed=1)

    print("ώρα | αληθινό | πρόβλεψη | λάθος (πρόβλεψη - αληθινό)")
    for hour in range(HOURS_PER_DAY):
        error = forecast[hour] - true_pv[hour]
        print(f"{hour:3d} | {true_pv[hour]:7.2f} | {forecast[hour]:8.2f} | {error:+.2f}")

    # Έλεγχοι:
    assert len(pv_two_days) == 2 * HOURS_PER_DAY, "περίμενα 48 τιμές (δύο ημέρες)"
    assert min(true_pv) >= 0, "το PV δεν μπορεί να είναι αρνητικό"
    assert make_forecast(true_pv, 0.0) == true_pv, "με σ=0 η πρόβλεψη πρέπει να είναι η αλήθεια"
    print("\nΟι έλεγχοι πέρασαν.")
