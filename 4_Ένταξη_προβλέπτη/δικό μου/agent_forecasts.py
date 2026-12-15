"""
Προβλέψεις για ένα σπίτι (παραγωγή PV, ζήτηση ρεύματος, ανάγκη φόρτισης EV), που δίνονται
στους agents ως μέρος του state τους.

Ονόματα των states:  <μέγεθος>_fc_t<K>   (μέγεθος: gen, loads ή car)
Σημασία: πρόβλεψη, που γίνεται στην αρχή της ημέρας, για την παραγωγή PV / τη ζήτηση / την ανάγκη
φόρτισης EV του σπιτιού, K ώρες μετά την τρέχουσα ώρα.Στο FACMAC κάθε ώρα της ημέρας έχει δικό της state.

Λειτουργίες πρόβλεψης (settings['RL']['forecast_mode']):
    oracle  τέλεια πρόβλεψη: η πραγματική τιμή (είναι το ανώτατο όριο για κάθε προβλέπτη)
    noisy   πραγματική τιμή × (1 + rel_noise × λάθος), με λάθος από κανονική κατανομή N(0, 1).
            Το λάθος είναι ανεξάρτητο για κάθε ώρα. Με rel_noise=0 βγαίνει ίδιο με το oracle. Αν
            αλλάζουμε το rel_noise, βλέπουμε πώς μεταβάλλεται η απόδοση του agent ανάλογα με την
            ακρίβεια της πρόβλεψης.
"""


import os    #διάβασμα της μεταβλητής FC_LOG
import zlib  # μετατρέπει δεδομένα σε αριθμό, που τον χρησιμοποιούμε ως seed
import numpy as np

BATCH_KEYS = {'gen': 'gen', 'loads': 'loads', 'car': 'loads_car'} #πού βρίσκεται η αληθινή τιμή κάθε μεγέθους στο env.batch
RANGE_DESCRIPTORS = {'gen': 'gen_prod_step', 'loads': 'loads_cons_step', 'car': 'car_cons_step'} #από ποιο state δανειζόμαστε ελάχιστο και μέγιστο για την κανονικοποίηση στο 0- 1
RANGE_MARGIN = 2.0 #πχ η παραγωγή PV έχει φτάσει 1,5 φορά το μέγιστο και οι τιμές πάνω από το εύρος κόβονται από την κανονικοποίηση => προβλέψεις παίρνουν διπλάσιο εύρος
MODES = ('oracle', 'noisy', 'rolling')  #οι λειτουργίες
ROLLING_RHO = 0.8  #[δικό μας, rolling] πόσο μοιάζουν τα λάθη δύο γειτονικών ωρών (0 = καθόλου, 1 = ίδια)
ROLLING_REFERENCE_LEAD = 24  #[δικό μας, rolling] το σ είναι το σχετικό λάθος πρόβλεψης που γίνεται 24 ώρες πριν
_rolling_cache = {}  #[δικό μας, rolling] πίνακες που έχουν ήδη φτιαχτεί

def parse_descriptor(descriptor): #Επιστρέφει (μέγεθος, ορίζοντας) για όνομα πρόβλεψης, όπως 'gen_fc_t0' => (gen,0), αλλιώς None και συνεχιζει ο κωδικας του baseline
    if isinstance(descriptor, str):
        quantity, separator, hours = descriptor.partition('_fc_t') #πχ 'gen_fc_t2' => ('gen', '_fc_t', '2')
        if separator and quantity in BATCH_KEYS and hours.isdigit(): #πχ 'foo_fc_t1' => απορ. , 'gen_fc_tx' => απορ.
            return quantity, int(hours)

    return None   #δεν είναι δικό μας όνομα


def settings_from_rl(rl_settings): #Ρυθμίσεις της πρόβλεψης μέσα από τις ρυθμίσεις RL
    forecast_settings = {
        'mode': rl_settings.get('forecast_mode', 'oracle'),                  # τέλεια ή με λάθος
        'rel_noise': float(rl_settings.get('forecast_rel_noise', 0.0)),      # μέγεθος του λάθους (σ)
        'seed': int(rl_settings.get('forecast_seed', 0)),                    # seed των τυχαίων αριθμών
    }
    assert forecast_settings['mode'] in MODES, f"forecast_mode {forecast_settings['mode']} not in {MODES}" # έλεγχος: π.χ. 'magic', σταματά αμέσως

    return forecast_settings


def _day_fingerprint(true_values_of_day): #Αριθμός που προκύπτει από τις τιμές της ημέρας: ίδια ημέρα => ίδιο αριθμό
    return zlib.crc32(np.ascontiguousarray(true_values_of_day).tobytes())


#=============================
#ο παραγωγός πρόβλεψης = αληθινή τιμή με τυχαίο λάθος
def make_forecast(true_values, error_level, seed=0): #πρόβλεψη για κάθε αληθινή τιμή της λίστας= αληθινή τιμή × (1 + error_level × z)
                                                     #z είναι τυχαίος αριθμός από κανονική κατανομή

    random_errors = np.random.default_rng(seed).standard_normal(len(true_values)) #ένα z για κάθε ώρα, από γεννήτρια τυχαίων αριθμών με το δοσμένο seed
    forecast_values = np.asarray(true_values, dtype=float) * (1 + error_level * random_errors)

    return np.maximum(forecast_values, 0)   #κόβουμε στο 0 ό,τι βγήκε αρνητικό
#=============================


#=============================
_days_already_logged = set()  #ημέρες που έχουν ήδη γραφτεί, γιατί το state ξαναχτίζεται πολλές φορές


def log_forecast_day(quantity, home, true_values_of_day, forecast_of_day): #Ενεργοποιείται μόνο αν οριστεί η μεταβλητή περιβάλλοντος FC_LOG=<αρχείο>
    log_path = os.environ.get("FC_LOG")                                    #Κάθε γραμμή: μέγεθος, σπίτι, ώρα, αληθινή τιμή, πρόβλεψη. Το λάθος = πρόβλεψη - αληθινή
    if not log_path:
        return                                              #δεν ζητήθηκε log
    day = (quantity, home, true_values_of_day.tobytes())    #ποιο μέγεθος, ποιο σπίτι, ποια ημέρα
    if day in _days_already_logged:
        return                                              #την έχουμε ήδη γράψει
    _days_already_logged.add(day)
    with open(log_path, "a") as log_file:
        for hour in range(len(true_values_of_day)):
            log_file.write(f"{quantity},{home},{hour},{true_values_of_day[hour]},{forecast_of_day[hour]}\n")
#=============================


#=============================
#[δικό μας, rolling] πρόβλεψη που ΑΝΑΝΕΩΝΕΤΑΙ κάθε ώρα
def rolling_forecast_table(true_values_of_day, rel_noise, seed=0):
    """
    table[t, τ] = πρόβλεψη για την ώρα τ, όπως φαίνεται την ώρα t. Για τ <= t είναι η αληθινή τιμή.
    Όσο πιο μακριά η ώρα τ, τόσο μεγαλύτερο το λάθος, και από ώρα σε ώρα η πρόβλεψη αλλάζει λίγο.
    Ίδια ημέρα και seed δίνουν πάντα τον ίδιο πίνακα.
    """
    true_values_of_day = np.asarray(true_values_of_day, dtype=float)
    n = len(true_values_of_day)
    key = (seed, float(rel_noise), true_values_of_day.tobytes())
    if key not in _rolling_cache:
        if len(_rolling_cache) > 5000:
            _rolling_cache.clear()
        steps = np.random.default_rng([seed, _day_fingerprint(true_values_of_day)]).standard_normal((n, n))
        for target in range(1, n):  # συσχέτιση ανάμεσα σε γειτονικές ώρες-στόχους, διασπορά πάντα 1
            steps[:, target] = ROLLING_RHO * steps[:, target - 1] + np.sqrt(1 - ROLLING_RHO ** 2) * steps[:, target]
        error = np.zeros((n, n))
        for t in range(n - 2, -1, -1):  # από το τέλος προς την αρχή: λάθος(t) = λάθος(t+1) + νέο μικρό βήμα
            ahead = np.arange(n) > t
            error[t] = np.where(ahead, error[t + 1] + steps[t] / np.sqrt(ROLLING_REFERENCE_LEAD), 0)
        _rolling_cache[key] = np.maximum(true_values_of_day[None, :] * (1 + rel_noise * error), 0)

    return _rolling_cache[key]
#=============================


def forecast_day(true_values_of_day, mode='oracle', rel_noise=0.0, seed=0):
    """
    Πρόβλεψη μιας ολόκληρης ημέρας ενός σπιτιού. η ίδια ημέρα παίρνει πάντα την ίδια πρόβλεψη (τα states ξαναχτίζονται πολλές φορές μέσα στην ημέρα και πρέπει να
    συμφωνούν μεταξύ τους), ενώ διαφορετικές ημέρες και σπίτια παίρνουν διαφορετικό λάθος.
    """
    true_values_of_day = np.asarray(true_values_of_day, dtype=float)
    if mode == 'oracle' or rel_noise == 0:
        return true_values_of_day.copy()   # τέλεια πρόβλεψη
    assert mode == 'noisy', f"unknown forecast mode {mode}"
    seed_of_this_day = [seed, _day_fingerprint(true_values_of_day)] #seed που προκύπτει από το seed του χρήστη ΚΑΙ από την ίδια την ημέρα
    return make_forecast(true_values_of_day, rel_noise, seed=seed_of_this_day) # make_forecast του προσχεδίου (forecast_step1.py)


def forecast_value(
        true_values_of_home, time_step, horizon, episode_length, mode='oracle', rel_noise=0.0, seed=0,
        label=None ):
    """
    Πρόβλεψη του μεγέθους ενός σπιτιού για τη χρονική στιγμή time_step + horizon.

    true_values_of_home: οι αληθινές τιμές του μεγέθους από την αρχή του επεισοδίου. Το batch του
    περιβάλλοντος έχει διπλάσιο μήκος( + επόμενη ημέρα), χρησιμοποιούνται μόνο οι πρώτες episode_length τιμές
    Αν ζητηθεί ώρα πέρα από το τέλος του επεισοδίου, χρησιμοποιείται η τελευταία ώρα, όπως και στις
    μελλοντικές τιμές ρεύματος.
    """
    true_values_of_day = np.asarray(true_values_of_home, dtype=float)[:episode_length]   #οι 24 ώρες της σημερινής ημέρας
    if mode == 'rolling' and rel_noise != 0:  #[δικό μας, rolling] η πρόβλεψη εξαρτάται και από την ώρα που γίνεται
        table = rolling_forecast_table(true_values_of_day, rel_noise, seed)
        last_hour = len(true_values_of_day) - 1
        return table[min(time_step, last_hour), min(time_step + horizon, last_hour)]  #[πότε κοιτάω, ποια ώρα ρωτάω]
    forecast_of_day = forecast_day(true_values_of_day, mode, rel_noise, seed)            #πρόβλεψη όλης της ημέρας
    if label is not None:  #γράψε στο log (μόνο αν FC_LOG είναι ορισμένο)
        log_forecast_day(label[0], label[1], true_values_of_day, forecast_of_day)

    #η ώρα που ζητήθηκε, και αν περνά το τέλος της ημέρας, η τελευταία ώρα
    return forecast_of_day[min(time_step + horizon, len(forecast_of_day) - 1)]


def relative_error(true_values, forecast_values): #Μέσο απόλυτο λάθος της πρόβλεψης διά τη μέση αληθινή τιμή
    true_values = np.asarray(true_values, dtype=float)
    forecast_values = np.asarray(forecast_values, dtype=float)
    mean_true_value = np.mean(np.abs(true_values))

    if mean_true_value == 0:  #αν η μέση τιμή είναι 0, δεν γίνεται διαίρεση και επιστρέφεται nan
        return float('nan')
    return float(np.mean(np.abs(true_values - forecast_values)) / mean_true_value)

