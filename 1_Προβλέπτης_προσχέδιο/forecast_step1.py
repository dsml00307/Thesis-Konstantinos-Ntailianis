"""
ΒΗΜΑ 1: ο παραγωγός πρόβλεψης

Ιδέα: έχουμε την αληθινή τιμή (π.χ. πόση ενέργεια παράγει το φωτοβολταϊκό αυτή την ώρα).
Η πρόβλεψη είναι η αληθινή τιμή με ένα τυχαίο λάθος:

    πρόβλεψη = αληθινή * (1 + σ * τυχαίο)

σ  (error_level) = πόσο λάθος είναι η πρόβλεψη. 0 = τέλεια, 0.3 = λάθος της τάξης του 30 %.
τυχαίο = αριθμός από κανονική κατανομή (μέσος 0, τυπική απόκλιση 1), νέος για κάθε ώρα.

"""
import numpy as np


def make_forecast(true_values, error_level, seed=0):    #Επιστρέφει μία πρόβλεψη για κάθε αληθινή τιμή της λίστας
    
    rng = np.random.default_rng(seed)      # ίδιο seed = ίδια πρόβλεψη
    forecast = []
    for true_value in true_values:
        random_number = rng.standard_normal()                  # τυχαίο λάθος αυτής της ώρας, πρακτικά ο αριθμός z
        value = true_value * (1.0 + error_level * random_number)
        forecast.append(max(0.0, value))                       # Αρνητική παραγωγή PV ή αρνητική κατανάλωση δεν έχουν φυσικό νόημα, γι' αυτό τις κόβουμε στο 0
    return forecast


if __name__ == "__main__":  # Εφευρεμένα νούμερα, μόνο για να δούμε τον μηχανισμό, μετά θα το δουμε με νούμερα
    true_pv = [0.0, 0.5, 1.5, 2.8, 3.5, 2.9, 1.4, 0.4]        # kWh, 8 διαδοχικές ώρες

    forecast = make_forecast(true_pv, error_level=0.3, seed=1)

    print("ώρα | αληθινό | πρόβλεψη | λάθος (πρόβλεψη - αληθινό)")
    for hour in range(len(true_pv)):
        error = forecast[hour] - true_pv[hour]
        print(f"{hour:3d} | {true_pv[hour]:7.2f} | {forecast[hour]:8.2f} | {error:+.2f}")

    # Έλεγχοι ότι ο κώδικας κάνει αυτό που λέμε:
    assert make_forecast(true_pv, 0.0) == true_pv, "με σ=0 η πρόβλεψη πρέπει να είναι η αλήθεια"
    assert min(make_forecast(true_pv, 2.0, seed=5)) >= 0, "δεν επιτρέπεται αρνητική τιμή"
    assert make_forecast(true_pv, 0.3, seed=7) == make_forecast(true_pv, 0.3, seed=7), "ίδιο seed, ίδια πρόβλεψη"
    print("\nΟι έλεγχοι πέρασαν.")
