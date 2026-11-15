"""Numerical checks of Lemma 1 and Propositions 1-3 on random policies.

  python tests/check_theory.py
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mecsim.env import Cfg, MECEnv, ACT_DIM


def run(cfg, steps=400, E=8, seed=0):
    env = MECEnv(cfg, E, seed)
    rng = np.random.default_rng(seed)
    out = dict(loss=[], bound=[], quiet=[], alarm_h=0, tau_h=[])
    for _ in range(steps):
        _, _, info = env.step(rng.uniform(0, 1, (E, cfg.N, ACT_DIM)))
        out["loss"].append(info["loss_meas"])
        out["bound"].append(info["loss_bound"])
        # servers at which no compromised device raised an alarm in this slot
        a = (info["alarm"] & env.comp).reshape(E, cfg.M, -1).any(-1)
        out["quiet"].append(~a)
        out["alarm_h"] += int((info["alarm"] & env.honest).sum())
        out["tau_h"].append(info["tau"][env.honest].min())
    for k in ("loss", "bound", "quiet"):
        out[k] = np.array(out[k])
    return out


# Lemma 1 and Proposition 1(a): drift >= noise bound -> no alarm, trust stays at one
r = run(Cfg(defence="va", kap=3.0))
assert r["alarm_h"] == 0 and min(r["tau_h"]) == 1.0, "honest devices were penalised"
print("Prop. 1(a): no false alarm, honest trust = 1")

# Propositions 2 and 3: in every slot without an alarm, the measured share loss
# stays below the bound. A1 and the threshold rider never raise an alarm.
for atk in ("A1", "A3rider"):
    for rho in (0.2, 0.4):
        r = run(Cfg(defence="va", attack=atk, rho=rho))
        q = r["quiet"]
        assert q.all(), "unexpected alarm"
        gap = (r["bound"] - r["loss"]).min()
        assert gap >= -1e-9, f"bound violated for {atk} rho={rho}: {gap}"
        print(f"Prop. 3 holds for {atk} rho={rho}: mean loss {r['loss'].mean():.3f} <= mean bound {r['bound'].mean():.3f}")

# A2 lies in the verifiable fields: it is detected in its first slot and held at tau_min
cfg = Cfg(defence="va", attack="A2", rho=0.4)
env = MECEnv(cfg, 8, 0)
rng = np.random.default_rng(0)
for t in range(100):
    _, _, info = env.step(rng.uniform(0, 1, (8, cfg.N, ACT_DIM)))
    if t >= 1:
        assert np.allclose(info["tau"][env.comp], cfg.tau_min)
assert (env.first_alarm[env.comp] == 0).all()
print("A2: detected in the first slot, trust held at tau_min")
print("all checks passed")
