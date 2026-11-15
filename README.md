# VA-MAPPO: verification-aware MAPPO for edge offloading

Simulator, experiment scripts and raw results for the paper

> H. U. Adoga, "Verification-Aware Robust Multi-Agent Reinforcement Learning for
> Energy-Efficient Edge Offloading under State-Falsification Attacks".

The code simulates a multi-access edge computing system in which some devices
send false state reports to the edge server. It trains MAPPO-based offloading
policies with and without defences and measures the effect on honest devices.

## Contents

| Path | Purpose |
|---|---|
| `mecsim/env.py` | MEC simulator: queues, radio, CPU allocation, reports, attackers (A1, A2, A3) and defences (VA, TM, Rep, Oracle). All parameters are in the `Cfg` class. |
| `mecsim/mappo.py` | PPO with a shared actor and a centralised (MAPPO) or local (IPPO) critic |
| `run.py` | Trains and/or evaluates one configuration and writes one JSON file |
| `sweep.py` | Runs every experiment in the paper |
| `analyze.py` | Builds the tables, figures and numbers of the paper from `results/` |
| `tests/check_theory.py` | Numerical checks of the lemma and the propositions |
| `results/` | Raw results of the study in the paper, one JSON file per run |
| `models/` | Policies trained without attack, used by the run-time experiments |
| `generated/` | Output of `analyze.py` for the results in `results/` |

## Requirements

Python 3.10 or later. No GPU is needed.

```bash
python -m venv venv
. venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

## Reproducing the paper

There are three levels, from fastest to slowest.

**1. Rebuild the tables and figures from the stored results (a few seconds).**

```bash
python analyze.py
```

This reads `results/` and writes the LaTeX tables, the figure data, the
numbers quoted in the text (`generated/macros.tex`) and the statistical tests
(`generated/tests.txt`).

**2. Repeat a single experiment (about 5 minutes on one core).**

```bash
python run.py --method va --seed 0 --train-attack A1 --train-rho 0.4 \
    --eval none:0 A1:0.4 --out my_run.json
```

`--method` is one of `local`, `offload`, `greedy`, `mappo`, `ippo`, `sa`, `tm`,
`rep`, `va`, `oracle`, `va_nocusum`, `va_noproj`, `va_nosanit`. Each `--eval`
entry is `attack:fraction`, where the attack is `none`, `A1`, `A2`, `A3rider`
or `A3rl`. The file `sweep.py` lists the exact arguments of every run in the
paper, so any result file can be repeated on its own and compared with the
stored one.

**3. Repeat the whole study (about 24 core-hours; 3.5 hours with 7 workers).**

```bash
rm -rf results models
python sweep.py --workers 7 --seeds 5
python analyze.py
```

The sweep can be interrupted and started again. Finished runs are skipped.

| Experiment in the paper | Result folder |
|---|---|
| E1, E2, E3 (run-time attacks) | `results/clean/` |
| E3 (training-time attacks), E6 ablations | `results/train_attack/` |
| E4 adaptive attackers | `results/adaptive/` |
| E5 scalability | `results/scale/` |
| E6 run-time ablations | `results/ablation_rt/` |
| E6 detector sensitivity | `results/sens_det/` |
| E6 influence-cap sensitivity | `results/sens_cap/` |

## Checking the analysis

```bash
python tests/check_theory.py
```

The script runs random policies and checks that honest devices raise no
alarms when the drift is at least the noise bound, that the measured loss of
CPU share never exceeds the bound for undetected attackers, and that the
energy-depletion attacker is detected in its first slot.

## Seeds

Every run is seeded. The seed fixes the network initialisation, the device
placement, the arrival rates and the set of compromised devices.
Repeating a run with the same seed, package versions and machine gives
identical results; only the timing fields (`train_s`, `eval_wall_s`,
`defence_us_per_slot`) change. On other hardware or other PyTorch versions
the last digits can differ, and the results should then agree within the
confidence intervals reported in the paper.

## Contact

Haruna Umar Adoga, Federal University of Lafia.
