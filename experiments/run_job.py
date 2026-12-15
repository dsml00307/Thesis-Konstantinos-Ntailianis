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
    t<N>        N ημέρες τελικού τεστ αντί για 10 (η προεπιλογή του repo)
    vdn         VDN αντί για QMIX στον critic (άρθρο, Fig. 5)
    nn<τύπος>   δίκτυο του actor: nncnn, nnlinear, nnlstm, nnrnn (άρθρο, Fig. 6)
    sup         FACMAC με supervised loss πάνω στις ενέργειες του βελτιστοποιητή (χρειάζεται MOSEK)
    opt         αξιολογεί και τον παντογνώστη βελτιστοποιητή 'opt' (ανώτατο όριο, χρειάζεται MOSEK)
    iql, oiql   τα IQL και OIQL της Φλώρας (άρθρο, Fig. 4), Q-learning (χρειάζονται MOSEK)
    rep<k>      k ανεξάρτητες επαναλήψεις μάθησης μέσα στο ίδιο job
    volt        διαχείριση τάσης (άρθρο, ενότητα 6.4)

Διακόπτες για τη μάθηση (δικά μας, 2026-12-08). Χωρίς αυτούς η συμπεριφορά μένει όπως πριν.
    ind         κάθε σπίτι μαθαίνει από το ΔΙΚΟ του κόστος σε σχέση με το baseline της ίδιας ημέρας,
                χωρίς mixer (ο QMIX του repo έβγαζε μηδενική κλίση προς τον actor στις μετρήσεις μας)
    noise<x>    θόρυβος εξερεύνησης στις ενέργειες (repo: 0)
    upd<k>      k ενημερώσεις των δικτύων ανά νέα ημέρα (repo: 1)
    bs<N>       N ημέρες ανά batch (repo: 10)
    Διαγνωστικοί (δοκιμάστηκαν, δεν μπήκαν στην τελική ρύθμιση):
    fix         κάθε ημέρα του batch κρατά το δικό της reward στον critic (το ind το ενεργοποιεί ήδη)
    rel         κοινό reward = κέρδος έναντι baseline της ίδιας ημέρας / σπίτι
    hin<x>, norelu   αρχικοποίηση του mixer / mixer χωρίς ELU
    rng         έξοδος του actor στο πραγματικό εύρος κάθε ενέργειας
    adam, clr<x>     Adam για τον actor / ρυθμός μάθησης του critic
    notraj      απόφαση ώρα-ώρα αντί για όλη την ημέρα μαζί
    own         διόρθωση εισόδου: κάθε σπίτι βλέπει τη δική του ημέρα (να μπαίνει σε κάθε νέο πείραμα)
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg") #matplotlib χωρίς παράθυρα

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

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
    rl = {'type_learning': 'facmac', 'n_epochs': int(epochs[:-2]), 'n_repeats': 1,
          #[δικό μας] ΑΡΧΗ: οι 4 διορθώσεις, ενεργές σε κάθε τρέξιμο
          'obs_own_day': True,      # κάθε σπίτι βλέπει τη δική του ημέρα, όχι ανακατεμένες τιμές άλλων σπιτιών
          'forecast_scale': True,   # η ζήτηση φτάνει στο δίκτυο σε σωστή κλίμακα
          'indep_seeds': True,      # άλλες ημέρες εκπαίδευσης σε κάθε seed, κοινές ημέρες τεστ
          'n_end_test': 10}         # 10 ημέρες τεστ όπως στο repo (πριν: 2)
          #[δικό μας] ΤΕΛΟΣ (το seed των τυχαίων δράσεων ορίζεται στο runner.py)
    grid = {'manage_voltage': False, 'reactive_power_for_voltage_control': False, 'min_voltage': 0.99,
            'penalty_export': False,
            'penalty_overvoltage': LOW_VOLTAGE_PENALTY, 'penalty_undervoltage': LOW_VOLTAGE_PENALTY}
    job = {'RL': rl, 'grd': grid, 'syst': {'n_homes': int(homes[:-1]), 'seed': seed}}

    if variant == 'alive':
        rl['facmac'] = dict(ALIVE_LEARNING_RATES)

    forecast_option = None                #fco ή fcn<σ>, αν υπάρχει
    relative_reward = False               #[δικό μας] διακόπτης rel
    for option in options:
        if option == "fix":               #[δικό μας] κάθε ημέρα του batch κρατά το δικό της reward στον critic
            rl['fix_batch_reward'] = True
        elif option == "rel":             #[δικό μας] reward εκπαίδευσης = κέρδος έναντι baseline ίδιας ημέρας / σπίτι
            rl['reward_vs_baseline'] = relative_reward = True
        elif option == "ind":             #[δικό μας] κάθε σπίτι μαθαίνει από το δικό του κόστος, χωρίς mixer
            rl.update({'reward_per_home': True, 'mixer': None, 'fix_batch_reward': True})
            relative_reward = True        #κλείνει και τον hysteretic όρο (τα rewards μπορεί να είναι θετικά)
        elif option == "notraj":          #[δικό μας] απόφαση ώρα-ώρα αντί για όλη την ημέρα μαζί
            rl['trajectory'] = False
        elif option.startswith("noise"):  #[δικό μας] τυπική απόκλιση θορύβου εξερεύνησης (repo: act_noise 0)
            rl['act_noise'] = float(option[5:])
        elif option.startswith("upd"):    #[δικό μας] ενημερώσεις δικτύων ανά νέα ημέρα (repo: 1)
            rl['updates_per_episode'] = int(option[3:])
        elif option.startswith("hin"):    #[δικό μας] αρχικοποίηση mixer: std = x**-0.5 (repo: 1), 0 = προεπιλογή PyTorch
            rl['hyper_initialization_nonzeros'] = float(option[3:])
        elif option == "norelu":          #[δικό μας] χωρίς ELU/ReLU μέσα στον mixer
            rl['mixer_relu'] = False
        elif option == "rng":             #[δικό μας] η έξοδος του actor στο εύρος της κάθε ενέργειας
            rl['actor_range'] = True
        elif option.startswith("bs") and option[2:].isdigit():  #[δικό μας] ημέρες ανά batch (repo: 10)
            rl['batch_size_override'] = int(option[2:])
        elif option == "adam":            #[δικό μας] Adam αντί RMSprop για τον actor
            rl['optimizer'] = 'adam'
        elif option.startswith("clr"):    #[δικό μας] ρυθμός μάθησης του critic
            rl.setdefault('critic_lr_override', float(option[3:]))
        elif option == "fco" or (option.startswith("fcn") and option[3:4].isdigit()):
            forecast_option = option
        elif option == "ctl3":
            rl['state_space'] = [list(CONTROL_STATE)]       #μία λίστα = ένα πείραμα
        elif option == "own":             #[δικό μας] κάθε σπίτι βλέπει τη ΔΙΚΗ του ημέρα (αλλιώς ανακατεμένες είσοδοι)
            rl['obs_own_day'] = True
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
            #το repo αξιολογεί τον 'opt' μόνο όταν το supervised_loss είναι ενεργό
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

    if 'critic_lr_override' in rl:
        rl.setdefault('facmac', {})['critic_lr'] = rl.pop('critic_lr_override')
    if 'batch_size_override' in rl:
        rl.setdefault('facmac', {})['batch_size'] = rl.pop('batch_size_override')
    if relative_reward:
        #με θετικό Q ο "hysteretic" όρος του repo θα υποδεκαπλασίαζε τον ρυθμό του actor· με τα αρνητικά
        #rewards του repo δεν ενεργοποιείται, άρα τον κλείνουμε ώστε η σύγκριση να είναι δίκαιη
        rl.setdefault('facmac', {})['hysteretic'] = False

    if forecast_option is not None: #εκτελέιται όταν έχουμε fco ή fcn
        rl['state_space'] = [list(FORECAST_STATE)] #Ο agent πλέον βλέπει 3 μεταβλητές: grdC, gen_fc_t0, loads_fc_t0
        rl['forecast_seed'] = seed #Το seed του λάθους, ώστε το ίδιο πείραμα να βγάζει τις ίδιες προβλέψεις
        if forecast_option == "fco":
            rl['forecast_mode'] = 'oracle' #Τέλεια πρόβλεψη
        else:
            rl['forecast_mode'], rl['forecast_rel_noise'] = 'noisy', float(forecast_option[3:]) #Πρόβλεψη με λάθος: από fcn0.3 μένει 0.3

    return job


if __name__ == "__main__":
    job_name = sys.argv[1]
    from src.environment.experiment_manager.runner import run
    start_time = time.perf_counter()
    job = get_job(job_name)
    print("JOB", job_name, job, flush=True)
    run(1, job)
    print("JOB_WALL_MIN %.1f" % ((time.perf_counter() - start_time) / 60), flush=True)
