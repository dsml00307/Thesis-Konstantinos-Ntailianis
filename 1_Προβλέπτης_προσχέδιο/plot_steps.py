"""
Εικόνα με το αποτέλεσμα των βημάτων 1, 2 και 3: αληθινή τιμή (γραμμή) και πρόβλεψη (τελείες) ανά ώρα.
Φτιάχνει το αρχείο steps_overview.png στον ίδιο φάκελο.

Τρέξιμο:  python plot_steps.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from forecast_step1 import make_forecast

FOLDER = Path(__file__).resolve().parent
HOURS_PER_DAY = 24


def today(file_name):
    return list(np.load(FOLDER / file_name)[:HOURS_PER_DAY])


def draw(ax, true_values, forecast, title, unit_label, color):
    hours = range(len(true_values))
    ax.plot(hours, true_values, color=color, linewidth=2, label="αληθινό")
    ax.plot(hours, forecast, "o", color="black", markersize=5, label="πρόβλεψη")
    for hour in hours:                                         # κάθετο ευθύγραμμο τμήμα = το λάθος
        ax.plot([hour, hour], [true_values[hour], forecast[hour]], color="gray", linewidth=0.8)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("ώρα")
    ax.set_ylabel(unit_label)
    ax.grid(alpha=0.3)
    ax.legend()


if __name__ == "__main__":
    invented_pv = [0.0, 0.5, 1.5, 2.8, 3.5, 2.9, 1.4, 0.4]
    true_pv, true_demand = today("pv_home0_48h.npy"), today("loads_home0_48h.npy")

    figure, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    draw(axes[0], invented_pv, make_forecast(invented_pv, 0.3, seed=1),
         "Βήμα 1: εφευρεμένα νούμερα (σ=0,3)", "kWh", "tab:orange")
    draw(axes[1], true_pv, make_forecast(true_pv, 0.3, seed=1),
         "Βήμα 2: πραγματικό PV ενός σπιτιού (σ=0,3)", "kWh ανά ώρα", "tab:orange")
    draw(axes[2], true_demand, make_forecast(true_demand, 0.3, seed=2),
         "Βήμα 3: ζήτηση του ίδιου περιβάλλοντος (σ=0,3)", "kWh ανά ώρα", "tab:blue")
    figure.suptitle("Τι βγάζει κάθε βήμα: αληθινή τιμή και πρόβλεψη ανά ώρα (το γκρι τμήμα είναι το λάθος)", fontsize=12)
    figure.tight_layout()
    figure.savefig(FOLDER / "steps_overview.png", dpi=130)
    print("Αποθηκεύτηκε:", FOLDER / "steps_overview.png")
