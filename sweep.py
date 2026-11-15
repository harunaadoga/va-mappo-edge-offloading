"""Run every experiment in the paper. Resumable: finished result files are skipped.

  python sweep.py [--workers 7] [--seeds 5] [--stage 1|2|all]
"""
import argparse, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

PY = sys.executable
RHOS = ("0.1", "0.2", "0.3", "0.4")
RT_EVALS = ["none:0"] + [f"{a}:{r}" for a in ("A1", "A2") for r in RHOS]
LEARNED = ("mappo", "ippo", "sa", "tm", "rep", "va")


def jobs_stage1(seeds):
    J = []
    for s in range(seeds):                       # E1/E2/E3 (run-time attacks): clean training
        for m in LEARNED:
            J.append((f"results/clean/{m}_s{s}.json",
                      ["--method", m, "--seed", s, "--save", f"models/{m}_clean_s{s}.pt", "--eval"] + RT_EVALS))
    for s in range(seeds):                       # E3 (training-time attacks) and E6 ablations
        for atk in ("A1", "A2"):
            for rho in ("0.2", "0.4"):
                for m in LEARNED + ("oracle",):
                    J.append((f"results/train_attack/{m}_{atk}_{rho}_s{s}.json",
                              ["--method", m, "--seed", s, "--train-attack", atk, "--train-rho", rho,
                               "--eval", "none:0", f"{atk}:{rho}"]))
            for m in ("va_nocusum", "va_noproj", "va_nosanit"):
                J.append((f"results/train_attack/{m}_{atk}_0.4_s{s}.json",
                          ["--method", m, "--seed", s, "--train-attack", atk, "--train-rho", "0.4",
                           "--eval", "none:0", f"{atk}:0.4"]))
    for s in range(min(seeds, 3)):               # E5 scalability
        for n in (10, 40, 80):
            for m in ("mappo", "va"):
                J.append((f"results/scale/{m}_N{n}_s{s}.json",
                          ["--method", m, "--seed", s, "--set", f"N={n}", f"M={n // 5}",
                           "--eval", "none:0", "A1:0.2", "A2:0.2"]))
    return J


def jobs_stage2(seeds):
    J = []
    for s in range(seeds):
        for h in ("local", "offload", "greedy"):
            J.append((f"results/clean/{h}_s{s}.json", ["--method", h, "--seed", s, "--eval"] + RT_EVALS))
        J.append((f"results/clean/oracle_s{s}.json",
                  ["--method", "oracle", "--seed", s, "--load", f"models/mappo_clean_s{s}.pt", "--eval"] + RT_EVALS))
        for m in ("va", "tm", "rep", "mappo"):   # E4 adaptive attackers
            J.append((f"results/adaptive/{m}_s{s}.json",
                      ["--method", m, "--seed", s, "--load", f"models/{m}_clean_s{s}.pt", "--atk-iters", "100",
                       "--eval", "A3rider:0.2", "A3rider:0.4", "A3rl:0.2", "A3rl:0.4"]))
        for m in ("va_nocusum", "va_noproj", "va_nosanit"):   # E6 run-time ablations
            J.append((f"results/ablation_rt/{m}_s{s}.json",
                      ["--method", m, "--seed", s, "--load", f"models/va_clean_s{s}.pt",
                       "--eval", "none:0", "A1:0.4", "A2:0.4", "A3rider:0.4"]))
        for kap in ("0.5", "1", "2", "3", "4"):               # E6 detector sensitivity
            for h in ("2", "6", "12"):
                J.append((f"results/sens_det/k{kap}_h{h}_s{s}.json",
                          ["--method", "va", "--seed", s, "--load", f"models/va_clean_s{s}.pt",
                           "--eval-set", f"kap={kap}", f"h={h}", "--eval", "none:0", "A2:0.2", "A3rider:0.4"]))
        for ds in ("0", "1", "3", "5", "10"):                 # E6 influence-cap sensitivity
            for H in ("0.5", "1", "2", "4"):
                J.append((f"results/sens_cap/ds{ds}_H{H}_s{s}.json",
                          ["--method", "va", "--seed", s, "--load", f"models/va_clean_s{s}.pt",
                           "--eval-set", f"delta_s={ds}", f"H={H}", "--eval", "none:0", "A1:0.4"]))
    return J


def run(job):
    out, args = job
    if os.path.exists(out):
        return out, "skip"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cmd = [PY, "run.py", "--out", out] + [str(a) for a in args]
    with open(out.replace(".json", ".log"), "w") as lf:
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
    return out, "ok" if r.returncode == 0 else f"FAILED({r.returncode})"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--stage", default="all")
    a = p.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    stages = []
    if a.stage in ("1", "all"):
        stages.append(jobs_stage1(a.seeds))
    if a.stage in ("2", "all"):
        stages.append(jobs_stage2(a.seeds))
    for J in stages:
        print(f"stage with {len(J)} jobs", flush=True)
        with ThreadPoolExecutor(a.workers) as ex:
            for i, (out, st) in enumerate(ex.map(run, J)):
                if st != "skip":
                    print(f"[{i + 1}/{len(J)}] {st} {out}", flush=True)
