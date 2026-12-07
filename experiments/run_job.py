"""
Τρέχει ένα πείραμα με όνομα, με τον κώδικα της Φλώρας (A1). Χρήση:   python experiments/run_job.py <όνομα>

Το όνομα του πειράματος:   a1_<σπίτια>h_<εποχές>ep_<paper|alive>[_διακόπτες]_s<seed>
Παράδειγμα:                a1_30h_20ep_alive_fcn0.3_s0
    = 30 σπίτια, 20 εποχές, ρυθμοί μάθησης "alive", πρόβλεψη με λάθος 0,3, seed 0

paper   οι ρυθμοί μάθησης του repo της Φλώρας (actor 0.5, critic 0.01)
alive   οι δικοί μας (actor 3e-5, critic 1e-3), με τους οποίους το δίκτυο του actor δεν «πεθαίνει» (δες README.md)

Διακόπτες (προαιρετικοί, με όποια σειρά, πριν από το _s<seed>):
    fco         ο agent βλέπει την ΤΕΛΕΙΑ πρόβλεψη PV και ζήτησης της τρέχουσας ώρας (δικό μας)
    fcn<σ>      το ίδιο, αλλά ΜΕ λάθος σ (π.χ. fcn0.3 = λάθος της τάξης του 30%)  (δικό μας)
    ctl3        έλεγχος: state ίδιου μεγέθους (3 μεταβλητές) αλλά ΧΩΡΙΣ πρόβλεψη  (δικό μας)
    alr<x>      ρυθμός μάθησης του actor, π.χ. alr1e-4 (ο critic μένει 1e-3)  (δικό μας)
    t<N>        N ημέρες τελικού τεστ αντί για 2 (προεπιλογή του repo: 10)
    vdn         VDN αντί για QMIX στον critic (άρθρο, Fig. 5)
    nn<τύπος>   δίκτυο του actor: nncnn, nnlinear, nnlstm, nnrnn (άρθρο, Fig. 6)
    sup         FACMAC με supervised loss πάνω στις ενέργειες του βελτιστοποιητή (χρειάζεται MOSEK)
    opt         αξιολογεί και τον παντογνώστη βελτιστοποιητή 'opt' (ανώτατο όριο, χρειάζεται MOSEK)
    iql, oiql   τα IQL και OIQL της Φλώρας (άρθρο, Fig. 4), Q-learning (χρειάζονται MOSEK)
    rep<k>      k ανεξάρτητες επαναλήψεις μάθησης μέσα στο ίδιο job
    volt        διαχείριση τάσης (άρθρο, ενότητα 6.4)

Μεταβλητές περιβάλλοντος:
    FC_TRACE=<αρχείο> αποθηκεύει τις πρώτες κλήσεις του προβλέπτη (αληθινές τιμές, ώρα, τιμή) στο <αρχείο>.npy
"""
import os
import sys
import time
from pathlib import Path

# matplotlib χωρίς παράθυρα: ένα τρέξιμο είχε κλείσει με σφάλμα tkinter στη φάση των γραφημάτων
os.environ.setdefault("MPLBACKEND", "Agg")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

#το pandapower 2.12.1 περιμένει numba._version.version_version, που λείπει από νεότερα numba
#Χωρίς αυτό το pandapower απενεργοποιεί σιωπηλά το numba, οπότε το ορίζουμε πριν φορτωθεί το pandapower
import numba
import numba._version as numba_version
numba_version.version_version = numba.__version__

ALIVE_LEARNING_RATES = {'lr': 3e-5, 'critic_lr': 1e-3} #ρυθμοί μάθησης "alive" (η Φλώρα έχει actor 0.5 / critic 0.01, με τους οποίους το δίκτυο του actor «πεθαίνει»)
FORECAST_STATE = ['grdC', 'gen_fc_t0', 'loads_fc_t0'] #state με πρόβλεψη: τιμή ρεύματος + πρόβλεψη PV + πρόβλεψη ζήτησης της τρέχουσας ώρας
CONTROL_STATE = ['grdC', 'time_step_day', 'day_type'] #state ελέγχου: ίδιο μέγεθος (3 μεταβλητές), αλλά καμία δεν έχει πληροφορία για PV ή ζήτηση
HIGH_VOLTAGE_PENALTY = 1e2
LOW_VOLTAGE_PENALTY = 1e-6


def get_job(name): #Μετατρέπει το όνομα του πειράματος στις ρυθμίσεις που περιμένει ο κώδικας της Φλώρας
    parts = name.split("_")
    if parts[0] != "a1" or len(parts) < 5:
        raise ValueError(f"Το όνομα '{name}' δεν έχει τη μορφή a1_<σπίτια>h_<εποχές>ep_<paper|alive>[_διακόπτες]_s<seed>")
    homes, epochs, variant = parts[1:4]
    options = parts[4:-1]                 #οι διακόπτες ανάμεσα στο variant και στο seed
    seed = int(parts[-1][1:])             #'s0' -> 0

    #βασικές ρυθμίσεις: FACMAC, 1 εκτέλεση, χωρίς διαχείριση τάσης (το set-up του άρθρo [A1])
    rl = {'type_learning': 'facmac', 'n_epochs': int(epochs[:-2]), 'n_repeats': 1, 'n_end_test': 2}
    grid = {'manage_voltage': False, 'reactive_power_for_voltage_control': False, 'min_voltage': 0.99,
            'penalty_export': False,
            'penalty_overvoltage': LOW_VOLTAGE_PENALTY, 'penalty_undervoltage': LOW_VOLTAGE_PENALTY}
    job = {'RL': rl, 'grd': grid, 'syst': {'n_homes': int(homes[:-1]), 'seed': seed}}

    if variant == 'alive':
        rl['facmac'] = dict(ALIVE_LEARNING_RATES)

    forecast_option = None                #fco ή fcn<σ>, αν υπάρχει
    for option in options:
        if option == "fco" or (option.startswith("fcn") and option[3:4].isdigit()):
            forecast_option = option
        elif option == "ctl3":
            rl['state_space'] = [list(CONTROL_STATE)]       #μία λίστα = ένα πείραμα
        elif option.startswith("alr"):
            rl['facmac'] = {'lr': float(option[3:]), 'critic_lr': ALIVE_LEARNING_RATES['critic_lr']}
        elif option.startswith("t") and option[1:].isdigit():
            rl['n_end_test'] = int(option[1:])
        elif option == "vdn":
            rl['mixer'] = "vdn"
        elif option.startswith("nn"):
            rl['nn_type'] = option[2:]
        elif option == "sup":
            rl['supervised_loss'] = True
        elif option == "opt":
            #το repo αξιολογεί τον 'opt' μόνο όταν το supervised_loss είναι ενεργό, οπότε το ανάβουμε με αμελητέο βάρος
            rl.update({'supervised_loss': True, 'supervised_loss_weight': 1e-12})
        elif option in ("iql", "oiql"):
            #Q-learning, ένας πίνακας ανά σπίτι: iql = εξερεύνηση στο περιβάλλον, oiql = από λύσεις βελτιστοποιητή
            method = 'env_r_d' if option == "iql" else 'opt_r_d'
            rl.update({'type_learning': 'q_learning', 'trajectory': False, 'evaluation_methods': [[method, 'opt']]})
        elif option.startswith("rep") and option[3:].isdigit():
            rl['n_repeats'] = int(option[3:])
        elif option == "volt":
            grid.update({'manage_voltage': True, 'reactive_power_for_voltage_control': True, 'min_voltage': 0.94,
                         'penalty_overvoltage': HIGH_VOLTAGE_PENALTY, 'penalty_undervoltage': HIGH_VOLTAGE_PENALTY})
        else:
            raise ValueError(f"Άγνωστος διακόπτης '{option}' στο όνομα '{name}'")

    if forecast_option is not None: #ο προβλέπτης: αλλάζει το state του agent και ρυθμίζει το είδος και το μέγεθος του λάθους
        rl['state_space'] = [list(FORECAST_STATE)]
        rl['forecast_seed'] = seed
        if forecast_option == "fco":
            rl['forecast_mode'] = 'oracle'
        else:
            rl['forecast_mode'], rl['forecast_rel_noise'] = 'noisy', float(forecast_option[3:])

    return job


def trace_forecast_calls(path, max_calls=3000):
    """Αποθηκεύει (αληθινές τιμές, ώρα, ορίζοντα, τιμή) των πρώτων κλήσεων του προβλέπτη, για να ελέγξουμε τη σύνδεση."""
    import atexit
    import numpy as np
    from src.forecasting import agent_forecasts
    original_forecast_value, calls = agent_forecasts.forecast_value, []

    def traced_forecast_value(true_values, time_step, horizon, day_length, **kwargs):
        value = original_forecast_value(true_values, time_step, horizon, day_length, **kwargs)
        if len(calls) < max_calls:
            calls.append((np.array(true_values, dtype=float), time_step, horizon, value))
        return value

    agent_forecasts.forecast_value = traced_forecast_value
    atexit.register(lambda: np.save(path, np.array(calls, dtype=object), allow_pickle=True))


if __name__ == "__main__":
    job_name = sys.argv[1]
    if os.environ.get("FC_TRACE"):
        trace_forecast_calls(os.environ["FC_TRACE"])
    from src.environment.experiment_manager.runner import run
    start_time = time.perf_counter()
    job = get_job(job_name)
    print("JOB", job_name, job, flush=True)
    run(1, job)
    print("JOB_WALL_MIN %.1f" % ((time.perf_counter() - start_time) / 60), flush=True)
