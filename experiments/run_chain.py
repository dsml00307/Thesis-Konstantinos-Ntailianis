"""
Run several jobs of run_job.py one after another, each in its own process with its own log and a time limit,
so one failure does not stop the chain. Usage:

    python experiments/run_chain.py [--limit-min 25] job1 job2 ...

Logs: outputs/experiment_logs/job_<name>.log and outputs/experiment_logs/summary.txt (outputs/ is not tracked).
On Windows the PC is kept from idle-sleeping while the chain runs. Every FACMAC run stores 300-480 MB of models
in outputs/results/run<N>: move old run folders elsewhere when the disk fills up.
"""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LOGS = REPO / "outputs" / "experiment_logs"


def results_dirs():
    path = REPO / "outputs" / "results"
    return sorted(p.name for p in path.iterdir()) if path.exists() else []


def archive_old_runs(archive, keep, log):
    """Move result folders to the archive (robocopy /MOVE: copy then remove), except those in `keep`."""
    archive.mkdir(parents=True, exist_ok=True)
    moved = 0
    names = [n for n in results_dirs() if re.fullmatch(r"run\d+", n)]
    # the repo numbers new runs after the highest existing folder: always leave it, or numbers would restart
    #=============================
    # [δικό μας] ΑΡΧΗ: ο φάκελος με τον υψηλότερο αριθμό μεταφέρεται κι αυτός, και στη θέση του μένει ΚΕΝΟΣ φάκελος με το ίδιο
    #   όνομα (η αρίθμηση συνεχίζεται). Πριν έμενε ολόκληρος στο C: (5 GB στα τρεξίματα των 40 εποχών) και ο δίσκος γέμιζε.
    highest = max(names, key=lambda n: int(n[3:])) if names else None
    keep = set(keep)
    #+-+-+-+-+- [δικό μας] πριν: keep = set(keep) | {highest}; τώρα το highest δεν μένει, αντικαθίσταται από κενό φάκελο
    # [δικό μας] ΤΕΛΟΣ
    #=============================
    for name in names:
        if name in keep or (archive / name).exists():
            if (archive / name).exists() and name not in keep:
                log(f"not moved: {name} already exists in the archive")
            continue
        r = subprocess.run(["robocopy", str(REPO / "outputs" / "results" / name), str(archive / name),
                            "/E", "/MOVE", "/R:1", "/W:1", "/NFL", "/NDL", "/NJH", "/NJS", "/NP"],
                           capture_output=True)
        if r.returncode >= 8:                       # robocopy: 8 and above are real errors
            log(f"archive problem with {name}: robocopy exit code {r.returncode}")
        else:
            moved += 1
            if name == highest:  #+-+-+-+-+- [δικό μας] κενός φάκελος στη θέση του, ώστε το επόμενο τρέξιμο να πάρει το επόμενο νούμερο
                (REPO / "outputs" / "results" / name).mkdir(exist_ok=True)
    log(f"archived {moved} result folders to {archive}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("jobs", nargs="+")
    parser.add_argument("--limit-min", type=float, default=25,
                        help="a job slower than this is killed (a cached FACMAC run takes ~2 min)")
    parser.add_argument("--archive", type=Path, default=None,
                        help="after each job, move all older outputs/results/run<N> folders here (nothing is deleted)")
    args = parser.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    summary = LOGS / "summary.txt"

    def log(msg):
        with open(summary, "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")

    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONIOENCODING="utf-8")
    for name in args.jobs:
        before, t0, logf = set(results_dirs()), time.time(), LOGS / f"job_{name}.log"
        log(f"START {name}")
        try:
            with open(logf, "w", encoding="utf-8") as out:
                r = subprocess.run([sys.executable, "-u", str(REPO / "experiments" / "run_job.py"), name],
                                   cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT,
                                   timeout=args.limit_min * 60)
            status = f"exit code {r.returncode}"
        except subprocess.TimeoutExpired:
            status = f"KILLED after {args.limit_min:g} min"
        new = sorted(set(results_dirs()) - before)
        log(f"END {name}: {status}, {(time.time() - t0) / 60:.1f} min, new result folders: {new}")
        if args.archive is not None:
            #=============================
            # [δικό μας] ΑΡΧΗ: μεταφορά και του φακέλου που μόλις δημιούργησε το τρέξιμο. Πριν (keep=new) έμενε στο C: μέχρι το
            #   τέλος του ΕΠΟΜΕΝΟΥ τρεξίματος, άρα δύο φάκελοι των 5 GB μαζί γέμιζαν τον δίσκο.
            archive_old_runs(args.archive, keep=[], log=log)  #+-+-+-+-+- [δικό μας] πριν: keep=new
            # [δικό μας] ΤΕΛΟΣ
            #=============================
    log("chain finished")
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
