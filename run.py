"""Train and/or evaluate one configuration. Writes a JSON result file.

Examples
  python run.py --method va --train-attack A1 --train-rho 0.2 --seed 0 --out results/x.json
  python run.py --method mappo --load models/mappo_clean_s0.pt --eval none:0 A1:0.2
"""
import argparse, json, os, time
import numpy as np
import torch

from mecsim.env import Cfg, MECEnv, OBS_DIM, ACT_DIM, REP_DIM, ATK_OBS_DIM, ATK_ACT_DIM
from mecsim.mappo import PPO

# method -> (allocation/critic defence in the environment, critic type, extras)
METHODS = {
    "mappo":  dict(defence="none", critic="central"),
    "ippo":   dict(defence="none", critic="local"),
    "sa":     dict(defence="none", critic="central", sa_coef=1.0),
    "tm":     dict(defence="tm", critic="central"),
    "rep":    dict(defence="rep", critic="central"),
    "va":     dict(defence="va", critic="central"),
    "oracle": dict(defence="oracle", critic="central"),
    # ablations of the proposed defence
    "va_nocusum": dict(defence="va", critic="central", use_cusum=False),
    "va_noproj":  dict(defence="va", critic="central", use_proj=False),
    "va_nosanit": dict(defence="va", critic="central", use_sanit=False, trust_loss=False),
}
HEURISTICS = ("local", "offload", "greedy")
HP = {}   # PPO hyper-parameter overrides (--hp)


def make_cfg(method, attack, rho, overrides):
    m = METHODS.get(method, {})
    cfg = Cfg(attack=attack, rho=rho, defence=m.get("defence", "none"))
    for k in ("use_cusum", "use_proj", "use_sanit"):
        if k in m:
            setattr(cfg, k, m[k])
    for k, v in overrides.items():
        setattr(cfg, k, type(getattr(cfg, k))(v))
    return cfg


def heuristic_action(name, env):
    c = env.c
    q = env.Lq.sum(-1)
    E, N = q.shape
    if name == "local":
        phi = np.clip(q / env.cap_loc, 0, 1)
        return np.stack([np.zeros_like(q), phi, np.zeros_like(q)], -1)
    if name == "offload":
        return np.stack([np.ones_like(q), np.zeros_like(q), np.ones_like(q)], -1)
    # greedy: per-slot choice of the cheaper of local and offload per bit, split when urgent
    cap_tx = env.rate_units(c.p_max, env.g)
    e_tx_bit = c.p_max * c.dt / np.maximum(cap_tx, 1e-9)
    phi = np.clip(q / env.cap_loc, 0.05, 1)
    e_loc_bit = c.kappa * (phi * c.f_max) ** 2 * c.zeta * c.U
    off = e_tx_bit < e_loc_bit
    urgent = env.true_slack() <= 2
    x = np.where(urgent, 0.5, off.astype(float))
    return np.stack([x, np.where(x < 1, phi, 0.0), (x > 0).astype(float)], -1)


def loss_weights(env, method):
    m = METHODS[method]
    if m["defence"] == "va" and m.get("trust_loss", True):
        return env.tau.copy()
    if m["defence"] == "oracle":
        return env.honest.astype(float)
    return np.ones_like(env.tau)


def train(method, cfg, seed, iters, E, T, log=None):
    m = METHODS[method]
    env = MECEnv(cfg, E, seed)
    agent = PPO(OBS_DIM, ACT_DIM, cfg.N * REP_DIM, critic=m["critic"],
                sa_coef=m.get("sa_coef", 0.0), seed=seed, **HP)
    obs = env.obs()
    curve = []
    for it in range(iters):
        buf = {k: [] for k in ("obs", "u", "logp", "rew", "val", "state", "w")}
        for t in range(T):
            state = env.critic_state()
            a, u, lp = agent.actor.act(obs)
            v = agent.value(state, obs)
            w = loss_weights(env, method)
            obs2, rew, info = env.step(a)
            for k, x in zip(buf, (obs, u, lp, rew, v, state, w)):
                buf[k].append(x)
            obs = obs2
        buf = {k: np.stack(v) for k, v in buf.items()}
        agent.update(buf, agent.value(env.critic_state(), obs), frac=it / iters)
        curve.append(float(buf["rew"].mean()))
        if log and (it % 20 == 0 or it == iters - 1):
            print(f"[{log}] it {it} rew {curve[-1]:.3f}", flush=True)
    return agent, curve


def train_attacker(agent, cfg, seed, iters, E, T):
    """PPO attacker (shared policy over compromised devices) against a frozen defence."""
    env = MECEnv(cfg, E, seed + 1000)
    atk = PPO(ATK_OBS_DIM, ATK_ACT_DIM, 1, critic="local", ent=0.01, seed=seed + 1000)
    obs = env.obs()
    curve = []
    for it in range(iters):
        buf = {k: [] for k in ("obs", "u", "logp", "rew", "val", "state", "w")}
        for t in range(T):
            ao = env.atk_obs()
            aa, au, alp = atk.actor.act(ao)
            av = atk.value(None, ao)
            a, _, _ = agent.actor.act(obs)
            obs, _, info = env.step(a, aa)
            for k, x in zip(buf, (ao, au, alp, info["atk_rew"].astype(np.float32), av,
                                  np.zeros((E, 1), np.float32), env.comp.astype(float))):
                buf[k].append(x)
        buf = {k: np.stack(v) for k, v in buf.items()}
        atk.update(buf, atk.value(None, env.atk_obs()), frac=it / iters)
        curve.append(float(buf["rew"].mean()))
    return atk, curve


def evaluate(policy, cfg, seed, E=16, T=600, warm=100, attacker=None):
    """policy: PPO agent or heuristic name. Metrics are over honest devices and servers."""
    env = MECEnv(cfg, E, seed + 50000)
    obs = env.obs()
    c = cfg
    acc = dict(e_dev=0.0, e_srv=0.0, e_all=0.0, done=0.0, drop=0.0, arr=0.0, age=0.0,
               loss_meas=0.0, loss_bound=0.0, n=0, fa=0.0, det=0.0, tau_h=0.0, tau_c=0.0,
               done_all=0.0, drop_all=0.0, arr_all=0.0)
    hist = np.zeros(c.D)
    t_start = time.perf_counter()
    for t in range(T):
        if isinstance(policy, str):
            a = heuristic_action(policy, env)
        else:
            a, _, _ = policy.actor.act(obs, deterministic=True)
        aa = None
        if cfg.attack == "A3rl":
            aa, _, _ = attacker.actor.act(env.atk_obs(), deterministic=True)
        obs, rew, info = env.step(a, aa)
        if t < warm:
            continue
        h = env.honest
        acc["e_dev"] += ((info["e_loc"] + info["e_tx"]) * h).sum()
        acc["e_srv"] += (info["e_srv"] * h).sum()
        acc["e_all"] += (info["e_loc"] + info["e_tx"] + info["e_srv"]).sum()
        acc["done"] += (info["done"] * h).sum()
        acc["drop"] += (info["drop"] * h).sum()
        acc["arr"] += (info["arr"] * h).sum()
        acc["done_all"] += info["done"].sum()
        acc["drop_all"] += info["drop"].sum()
        acc["arr_all"] += info["arr"].sum()
        acc["age"] += (info["age_w"] * h).sum()
        hist += (info["done_c"] * h[..., None]).sum((0, 1))
        acc["loss_meas"] += info["loss_meas"].mean()
        acc["loss_bound"] += info["loss_bound"].mean()
        acc["fa"] += (info["alarm"] & h).sum()
        acc["tau_h"] += (info["tau"] * h).sum() / max(h.sum(), 1)
        acc["tau_c"] += (info["tau"] * ~h).sum() / max((~h).sum(), 1)
        acc["n"] += 1
    wall = time.perf_counter() - t_start
    n = acc["n"]
    tasks = acc["done"] / c.task_units
    cdf = np.cumsum(hist) / max(hist.sum(), 1e-9)
    p95 = int(np.searchsorted(cdf, 0.95)) + 1
    nh = env.honest.sum()
    nc = env.comp.sum()
    detected = ((env.first_alarm >= 0) & env.comp).sum()
    delay = env.first_alarm[(env.first_alarm >= 0) & env.comp]
    return dict(
        energy_per_task=float((acc["e_dev"] + acc["e_srv"]) / max(tasks, 1e-9)),
        energy_dev_per_task=float(acc["e_dev"] / max(tasks, 1e-9)),
        energy_sys_per_task=float(acc["e_all"] / max(acc["done_all"] / c.task_units, 1e-9)),
        latency_mean=float(acc["age"] / max(acc["done"], 1e-9) * c.dt),
        latency_p95=float(p95 * c.dt),
        miss_rate=float(acc["drop"] / max(acc["arr"], 1e-9)),
        share_loss_meas=float(acc["loss_meas"] / n),
        share_loss_bound=float(acc["loss_bound"] / n),
        false_alarm_rate=float(acc["fa"] / max(nh * n, 1)),
        detection_rate=float(detected / max(nc, 1)) if nc else None,
        detection_delay=float(delay.mean()) if len(delay) else None,
        trust_honest=float(acc["tau_h"] / n),
        trust_comp=float(acc["tau_c"] / n) if nc else None,
        defence_us_per_slot=float(env.overhead_s / max(env.overhead_n, 1) / E * 1e6),
        eval_wall_s=float(wall),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train-attack", default="none")
    p.add_argument("--train-rho", type=float, default=0.0)
    p.add_argument("--eval", nargs="*", default=[], help="attack:rho pairs, e.g. A1:0.2 none:0")
    p.add_argument("--iters", type=int, default=150)
    p.add_argument("--E", type=int, default=16)
    p.add_argument("--T", type=int, default=100)
    p.add_argument("--save", default=None)
    p.add_argument("--load", default=None)
    p.add_argument("--atk-iters", type=int, default=100)
    p.add_argument("--set", nargs="*", default=[], help="config overrides key=value (all phases)")
    p.add_argument("--eval-set", nargs="*", default=[], help="overrides applied at evaluation only")
    p.add_argument("--hp", nargs="*", default=[], help="PPO overrides, e.g. lr=3e-4")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    ov = dict(s.split("=") for s in a.set)
    HP.update({k: float(v) if "." in v or "e" in v else int(v) for k, v in (s.split("=") for s in a.hp)})
    eov = dict(ov, **dict(s.split("=") for s in a.eval_set))
    res = dict(args=vars(a), evals={})
    t0 = time.time()
    if a.method in HEURISTICS:
        policy = a.method
    else:
        cfg = make_cfg(a.method, a.train_attack, a.train_rho, ov)
        m = METHODS[a.method]
        if a.load:
            policy = PPO(OBS_DIM, ACT_DIM, cfg.N * REP_DIM, critic=m["critic"], seed=a.seed)
            policy.load_state_dict(torch.load(a.load))
        else:
            policy, curve = train(a.method, cfg, a.seed, a.iters, a.E, a.T, log=a.out)
            res["curve"] = curve
            res["train_s"] = time.time() - t0
            if a.save:
                os.makedirs(os.path.dirname(a.save), exist_ok=True)
                torch.save(policy.state_dict(), a.save)
    for pair in a.eval:
        atk, rho = pair.split(":")
        cfg = make_cfg(a.method, atk, float(rho), eov)
        attacker = None
        if atk == "A3rl":
            attacker, acurve = train_attacker(policy, cfg, a.seed, a.atk_iters, a.E, a.T)
            res.setdefault("atk_curves", {})[pair] = acurve
        res["evals"][pair] = evaluate(policy, cfg, a.seed, attacker=attacker)
    res["total_s"] = time.time() - t0
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
