"""Vectorised multi-agent MEC offloading simulator with report falsification.

All arrays are shaped [E, N, ...] (E parallel environments, N devices).
Data volumes are in units of cfg.U bits (1 Mbit by default). Queues are fluid cohorts indexed by
age in slots; bits that reach age D without being processed are dropped
(deadline miss).
"""
from dataclasses import dataclass, asdict
import time
import numpy as np


@dataclass
class Cfg:
    # topology and time
    N: int = 20              # devices
    M: int = 4               # edge servers (devices are split evenly)
    D: int = 10              # relative deadline in slots (Tang and Wong, 2022)
    dt: float = 0.1          # slot length [s] (Tang and Wong, 2022)
    U: float = 1e6           # bits per data unit (1 Mbit)
    # workload
    task_units: float = 0.5  # task size [units] (0.5 Mbit)
    lam_lo: float = 1.0      # arrival rate range [tasks/slot]
    lam_hi: float = 2.5
    a_max_tasks: int = 6     # registered per-slot arrival cap [tasks]
    zeta: float = 297.0      # CPU cycles per bit (Tang and Wong, 2022)
    # device
    f_max: float = 2.5e9     # local CPU [Hz] (Tang and Wong, 2022)
    kappa: float = 1e-28     # device switched capacitance (Mao et al., 2016)
    p_max: float = 0.2       # max transmit power [W] (23 dBm)
    # radio
    B: float = 3e6           # bandwidth per device [Hz]
    noise: float = 1e-13     # noise power [W] (Mao et al., 2016)
    g0: float = 1e-4         # path gain at 1 m, -40 dB (Mao et al., 2016)
    pl_exp: float = 3.0      # path-loss exponent
    d_lo: float = 100.0      # device-server distance range [m]
    d_hi: float = 250.0
    # server
    F_srv: float = 20.9e9    # CPU capacity per server [Hz] (41.8 GHz per 10 devices in Tang and Wong, 2022)
    kappa_s: float = 1e-29   # server switched capacitance
    # allocation rule
    w0: float = 0.05         # weight floor
    s0: float = 2.0          # slack offset [slots]
    theta: float = 0.5       # weight of the reported local queue
    # reward
    e_ref: float = 0.1       # energy normalisation [J]
    omega: float = 0.05      # backlog (latency) weight per unit
    psi: float = 4.0         # penalty per dropped unit
    # measurement noise (truncated Gaussian, +-3 sigma)
    sig_o: float = 0.02      # declared-upload noise [units]
    sig_g: float = 1.0       # channel-estimate noise [dB]
    nu_bar: float = 3.0      # truncation in sigmas
    # defence (VA)
    kap: float = 2.0         # CUSUM drift (in sigmas)
    h: float = 6.0           # CUSUM threshold (in sigmas)
    eta: float = 0.1         # trust smoothing
    alpha: float = 2.0       # trust sensitivity to CUSUM statistics
    gam: float = 2.0         # trust sensitivity to feasibility violations
    tau_min: float = 0.05
    tau_th: float = 0.5      # trust threshold for critic imputation
    cooldown: int = 50       # slots at tau_min after an alarm
    H: float = 1.0           # deliverability horizon [slots]
    delta_s: float = 3.0     # slack budget [slots]
    # baselines
    tm_clip: float = 2.0     # clip weights at tm_clip * median (TM)
    rep_forget: float = 0.98 # beta-reputation forgetting factor
    rep_eta: float = 0.5     # usage ratio that counts as a positive outcome
    # attack
    rho: float = 0.0
    attack: str = "none"     # none | A1 | A2 | A3rider | A3rl
    # defence mode
    defence: str = "none"    # none | tm | rep | va | oracle
    use_cusum: bool = True   # VA ablations
    use_proj: bool = True
    use_sanit: bool = True   # sanitise critic inputs and congestion signal

    def d(self):
        return asdict(self)


OBS_DIM = 7
REP_DIM = 6   # per-agent features given to the centralised critic
ACT_DIM = 3
ATK_OBS_DIM = 8
ATK_ACT_DIM = 4


def consume_oldest(arr, amount):
    """Take `amount` [E,N] from cohorts `arr` [E,N,D], oldest (highest index) first."""
    rev = arr[..., ::-1]
    before = np.cumsum(rev, axis=-1) - rev
    taken_rev = np.clip(amount[..., None] - before, 0.0, rev)
    return taken_rev[..., ::-1]


class MECEnv:
    def __init__(self, cfg: Cfg, E: int, seed: int):
        self.c = cfg
        self.E = E
        self.rng = np.random.default_rng(seed)
        c = cfg
        assert c.N % c.M == 0
        self.Nm = c.N // c.M
        self.srv = np.repeat(np.arange(c.M), self.Nm)          # device -> server
        self.cap_loc = c.f_max * c.dt / c.zeta / c.U           # local units/slot at f_max
        self.Qbar = c.a_max_tasks * c.task_units * c.D         # buffer/deadline bound
        self.ages = np.arange(c.D)
        self.overhead_s = 0.0
        self.overhead_n = 0
        self.reset()

    # ------------------------------------------------------------------ utils
    def _trunc(self, shape):
        z = self.rng.standard_normal(shape)
        return np.clip(z, -self.c.nu_bar, self.c.nu_bar)

    def rate_units(self, p, g):
        """Uplink capacity in units per slot for transmit power p and gain g."""
        c = self.c
        return c.B * np.log2(1.0 + p * g / c.noise) * c.dt / c.U

    def _srv_sum(self, x):
        """Sum [E,N] per server and broadcast back to devices."""
        E = x.shape[0]
        s = x.reshape(E, self.c.M, self.Nm).sum(-1)
        return np.repeat(s, self.Nm, axis=1), s

    def _srv_median(self, x):
        E = x.shape[0]
        m = np.median(x.reshape(E, self.c.M, self.Nm), axis=-1)
        return np.repeat(m, self.Nm, axis=1)

    # ------------------------------------------------------------------ reset
    def reset(self):
        c, E, N, D = self.c, self.E, self.c.N, self.c.D
        rng = self.rng
        self.lam = rng.uniform(c.lam_lo, c.lam_hi, (E, N))
        dist = rng.uniform(c.d_lo, c.d_hi, (E, N))
        self.g_avg = c.g0 * dist ** (-c.pl_exp)
        self.g = self.g_avg * rng.exponential(1.0, (E, N))
        self.Lq = np.zeros((E, N, D))      # local cohorts by age
        self.Sa = np.zeros((E, N, D))      # server-side cohorts by true age
        self.St = np.zeros((E, N, D))      # server-side cohorts by time at server
        k = int(round(c.rho * N))
        self.comp = np.zeros((E, N), bool)
        for e in range(E):
            self.comp[e, rng.choice(N, k, replace=False)] = True
        self.honest = ~self.comp
        # verifier state
        self.S = np.zeros((E, N, 2))
        self.tau = np.ones((E, N))
        self.cool = np.zeros((E, N), int)
        self.alarms = np.zeros((E, N))
        self.first_alarm = np.full((E, N), -1)
        self.rep_a = np.zeros((E, N))
        self.rep_b = np.zeros((E, N))
        self.share = np.full((E, N), 1.0 / self.Nm)
        self.cong = np.zeros((E, N))
        self.t = 0
        self.last = {}
        return self.obs()

    # -------------------------------------------------------------- observers
    def true_slack(self):
        """Head-of-line slack over local and server-side bits [slots]."""
        D = self.c.D
        tot = self.Lq + self.Sa
        has = tot > 1e-9
        oldest = np.where(has, self.ages, -1).max(-1)
        return np.where(oldest >= 0, D - 1 - oldest, D).astype(float)

    def srv_slack_bound(self):
        """Upper bound on slack that the server can compute by itself."""
        D = self.c.D
        has = self.St > 1e-9
        oldest = np.where(has, self.ages, -1).max(-1)
        return np.where(oldest >= 0, D - 1 - oldest, D).astype(float)

    def obs(self):
        c = self.c
        q = self.Lq.sum(-1)
        b = self.Sa.sum(-1)
        snr_db = 10 * np.log10(c.p_max * self.g / c.noise)
        o = np.stack([q / 4.0, self.true_slack() / c.D, snr_db / 20.0, b / 4.0,
                      self.share * self.Nm, self.cong,
                      (self.lam - c.lam_lo) / (c.lam_hi - c.lam_lo)], -1)
        return o.astype(np.float32)

    def atk_obs(self):
        """Observation of the adaptive attacker (white-box: sees detector state)."""
        c = self.c
        q = self.Lq.sum(-1)
        b = self.Sa.sum(-1)
        snr_db = 10 * np.log10(c.p_max * self.g / c.noise)
        o = np.stack([q / 4.0, self.true_slack() / c.D, snr_db / 20.0, b / 4.0,
                      self.tau, self.S[..., 0] / c.h, self.S[..., 1] / c.h,
                      self.share * self.Nm], -1)
        return o.astype(np.float32)

    # ---------------------------------------------------------------- weights
    def _raw_weight(self, b, o_hat, q_hat, s_hat):
        c = self.c
        return c.w0 + (b + o_hat + c.theta * q_hat) / (np.maximum(s_hat, 0.0) + c.s0)

    def _sanitise(self, o_hat, q_hat, s_hat, m_g):
        """Project a report onto the feasible set and apply the influence caps.

        Returns sanitised (o, q, s), the feasibility violation g and the
        deliverability bound r_bar (units per slot at p_max, measured gain)."""
        c = self.c
        # upper-confidence deliverable rate: measured gain plus the noise bound
        r_bar = self.rate_units(c.p_max, 10 ** ((m_g + c.nu_bar * c.sig_g) / 10.0))
        s_hi = self.srv_slack_bound()
        # physical feasibility (truth always satisfies these)
        q_phys = np.clip(q_hat, 0.0, self.Qbar)
        s_phys = np.clip(s_hat, 0.0, s_hi)
        o_phys = np.clip(o_hat, 0.0, r_bar + c.nu_bar * c.sig_o)
        g = (np.abs(q_hat - q_phys) / self.Qbar + np.abs(s_hat - s_phys) / c.D
             + np.abs(o_hat - o_phys) / np.maximum(r_bar, 1e-6))
        # influence caps (no penalty)
        q_s = np.minimum(q_phys, c.H * r_bar)
        s_s = np.maximum(s_phys, s_hi - c.delta_s)
        self._phys = (q_phys, s_phys)
        return o_phys, q_s, s_s, g, r_bar, s_hi

    # ------------------------------------------------------------------- step
    def step(self, act, atk_act=None):
        """act: [E,N,3] in [0,1] = (offload fraction, local freq, tx power).
        atk_act: [E,N,4] in [0,1], used only for attack == 'A3rl'."""
        c, E, N, D = self.c, self.E, self.c.N, self.c.D
        rng = self.rng
        comp, honest = self.comp, self.honest
        act = np.clip(act.astype(np.float64), 0.0, 1.0)
        if c.attack == "A2":   # energy-depletion devices idle and waste their grant
            act = np.where(comp[..., None], 0.0, act)
        x, phi, pw = act[..., 0], act[..., 1], act[..., 2]

        q = self.Lq.sum(-1)
        b = self.Sa.sum(-1)
        s_true = self.true_slack()
        g_db = 10 * np.log10(self.g)

        # ---- device-side plan
        cap_tx = self.rate_units(pw * c.p_max, self.g)
        off_c = self.Lq * x[..., None]
        loc_c = self.Lq - off_c
        up = consume_oldest(off_c, cap_tx)             # uploaded cohorts
        o = up.sum(-1)
        f_loc = phi * c.f_max
        lp = consume_oldest(loc_c, phi * self.cap_loc)  # locally processed cohorts
        ell = lp.sum(-1)

        # ---- reports (honest values)
        o_hat = np.maximum(o + c.sig_o * self._trunc((E, N)), 0.0)
        g_hat = g_db.copy()
        q_hat = q.copy()
        s_hat = s_true.copy()
        m_g = g_db + c.sig_g * self._trunc((E, N))     # server-side channel estimate
        r_bar_true = self.rate_units(c.p_max, 10 ** (m_g / 10.0))

        # ---- falsification
        if c.attack == "A1":       # selfish: lie on unverifiable fields only
            q_hat = np.where(comp, self.Qbar, q_hat)
            s_hat = np.where(comp, 0.0, s_hat)
        elif c.attack == "A2":     # crude energy depletion: lie on everything
            o_hat = np.where(comp, 2.0 * r_bar_true + 1.0, o_hat)
            q_hat = np.where(comp, 2.0 * self.Qbar, q_hat)
            s_hat = np.where(comp, 0.0, s_hat)
            g_hat = np.where(comp, g_db + rng.uniform(-10, 10, (E, N)), g_hat)
        elif c.attack == "A3rider":  # ride just below the CUSUM drift
            o_hat = np.where(comp, o + 0.99 * c.kap * c.sig_o, o_hat)
            q_hat = np.where(comp, self.Qbar, q_hat)
            s_hat = np.where(comp, 0.0, s_hat)
        elif c.attack == "A3rl":
            a = np.clip(atk_act.astype(np.float64), 0.0, 1.0)
            o_hat = np.where(comp, np.maximum(o + (2 * a[..., 0] - 1) * 2 * c.kap * c.sig_o, 0.0), o_hat)
            g_hat = np.where(comp, g_db + (2 * a[..., 1] - 1) * 2 * c.kap * c.sig_g, g_hat)
            q_hat = np.where(comp, a[..., 2] * self.Qbar, q_hat)
            s_hat = np.where(comp, a[..., 3] * D, s_hat)

        # ---- server: weights and shares
        t0 = time.perf_counter()
        o_s, q_s, s_s, gviol, r_bar, s_hi = self._sanitise(o_hat, q_hat, s_hat, m_g)
        q_phys, s_phys = self._phys
        w_raw = self._raw_weight(b, o_hat, q_hat, s_hat)
        w_san = self._raw_weight(b, o_s, q_s, s_s)
        if c.defence == "va":
            w = w_san if c.use_proj else w_raw.copy()
            w = self.tau * w
        elif c.defence == "tm":
            med = self._srv_median(w_raw)
            w = np.minimum(w_raw, c.tm_clip * med)
        elif c.defence == "rep":
            R = (self.rep_a + 1.0) / (self.rep_a + self.rep_b + 2.0)
            w = 2.0 * R * w_raw
        elif c.defence == "oracle":
            w_srv_only = c.w0 + b / (s_hi + c.s0)
            w = np.where(comp, w_srv_only, w_raw)
        else:
            w = w_raw
        if c.defence == "va":
            self.overhead_s += time.perf_counter() - t0
        W_b, _ = self._srv_sum(w)
        share = w / W_b
        f_srv = share * c.F_srv
        cap_srv = f_srv * c.dt / c.zeta / c.U

        # ---- counterfactual: every compromised device reports truthfully
        o_t, q_t, s_t, _, _, _ = self._sanitise(o, q, s_true, m_g)
        if c.defence == "va" and c.use_proj:
            w_truth = np.where(comp, self._raw_weight(b, o_t, q_t, s_t), w)
            # largest sanitised weight reachable without raising an alarm
            beta_o = (c.kap + c.h + c.nu_bar) * c.sig_o   # per-slot worst case
            w_max = c.w0 + (b + o + beta_o + c.theta * c.H * r_bar) / (
                np.maximum(s_hi - c.delta_s, 0.0) + c.s0)
            w_bound = np.where(comp, np.maximum(w_max, w_truth), w_truth)
        else:
            w_truth = np.where(comp, self._raw_weight(b, o, q, s_true), w)
            w_bound = w_truth
        Wt_b, _ = self._srv_sum(w_truth)
        share_truth = w_truth / Wt_b
        loss_meas = ((share_truth - share) * honest).reshape(E, c.M, self.Nm).sum(-1)
        G = ((w_bound - w_truth) * comp).reshape(E, c.M, self.Nm).sum(-1)
        Wt = w_truth.reshape(E, c.M, self.Nm).sum(-1)
        loss_bound = G / (Wt + G)

        # ---- server processing
        self.Sa += up
        self.St[..., 0] += o
        proc = consume_oldest(self.Sa, cap_srv)
        used = proc.sum(-1)
        self.Sa -= proc
        self.St -= consume_oldest(self.St, used)
        self.Lq -= up + lp

        # ---- energy [J]
        e_loc = c.kappa * f_loc ** 2 * c.zeta * ell * c.U
        e_tx = pw * c.p_max * c.dt * np.where(cap_tx > 1e-12, o / np.maximum(cap_tx, 1e-12), 0.0)
        # the server stretches each job over the slot (DVFS): f_eff <= granted frequency
        f_eff = used * c.U * c.zeta / c.dt
        e_srv = c.kappa_s * f_eff ** 2 * c.zeta * used * c.U

        # ---- completion, expiry, ageing
        done = lp + proc                              # completed cohorts by age
        drop = self.Lq[..., D - 1] + self.Sa[..., D - 1]
        exp_srv = self.Sa[..., D - 1].copy()
        self.St -= consume_oldest(self.St, exp_srv)
        self.Lq = np.concatenate([np.zeros((E, N, 1)), self.Lq[..., :-1]], -1)
        self.Sa = np.concatenate([np.zeros((E, N, 1)), self.Sa[..., :-1]], -1)
        self.St = np.concatenate([np.zeros((E, N, 1)), self.St[..., :-1]], -1)
        self.St = np.maximum(self.St, 0.0)
        ntask = np.minimum(rng.poisson(self.lam), c.a_max_tasks)
        arr = ntask * c.task_units
        self.Lq[..., 0] += arr

        # ---- verifier update (uses the measured upload of this slot)
        t0 = time.perf_counter()
        e_o = np.abs(o_hat - o) / c.sig_o
        e_g = np.abs(g_hat - m_g) / c.sig_g
        resid = np.stack([e_o, e_g], -1)
        alarm = np.zeros((E, N), bool)
        if c.defence == "va":
            if c.use_cusum:
                self.S = np.maximum(0.0, self.S + resid - c.kap)
                alarm = (self.S >= c.h).any(-1)
                self.S = np.where(alarm[..., None], 0.0, self.S)
            ev = np.exp(-c.alpha * self.S.sum(-1) / c.h - (c.gam * gviol if c.use_proj else 0.0))
            self.tau = np.clip((1 - c.eta) * self.tau + c.eta * ev, c.tau_min, 1.0)
            self.cool = np.where(alarm, c.cooldown, np.maximum(self.cool - 1, 0))
            self.tau = np.where(self.cool > 0, c.tau_min, self.tau)
            self.alarms += alarm
            self.first_alarm = np.where((self.first_alarm < 0) & alarm, self.t, self.first_alarm)
            self.overhead_s += time.perf_counter() - t0
            self.overhead_n += 1
        elif c.defence == "rep":
            claimed = b + o_hat + c.theta * q_hat
            ratio = used / np.maximum(np.minimum(cap_srv, claimed), 1e-6)
            pos = ratio >= c.rep_eta
            self.rep_a = c.rep_forget * self.rep_a + pos
            self.rep_b = c.rep_forget * self.rep_b + (~pos)

        # ---- broadcast congestion signal and critic features
        cap_srv_tot = c.F_srv * c.dt / c.zeta / c.U
        dem_raw = b + o_hat + c.theta * q_hat
        if c.defence == "va" and c.use_sanit:
            dem = self.tau * (b + o_s + c.theta * q_s)
            # verifiable fields are taken from server measurements, never from the report;
            # unverifiable fields are projected onto the physically feasible set
            qc, sc = q_phys, s_phys
            rep_feat = [qc / 4.0, sc / D, o / 2.0, (m_g - 10 * np.log10(c.noise / c.p_max)) / 20.0]
        elif c.defence == "oracle":
            dem = np.where(comp, b, dem_raw)
            z = np.zeros((E, N))
            rep_feat = [np.where(comp, z, q_hat / 4.0), np.where(comp, z, s_hat / D),
                        np.where(comp, z, o_hat / 2.0),
                        np.where(comp, z, (g_hat - 10 * np.log10(c.noise / c.p_max)) / 20.0)]
        elif c.defence == "tm":
            med = self._srv_median(dem_raw)
            dem = np.minimum(dem_raw, c.tm_clip * med)
            rep_feat = []
            for f in (q_hat / 4.0, s_hat / D, o_hat / 2.0,
                      (g_hat - 10 * np.log10(c.noise / c.p_max)) / 20.0):
                fs = np.sort(f.reshape(E, c.M, self.Nm), -1)
                lo = np.repeat(fs[..., 1], self.Nm, 1)
                hi = np.repeat(fs[..., -2], self.Nm, 1)
                rep_feat.append(np.clip(f, lo, hi))
        else:
            dem = dem_raw
            rep_feat = [q_hat / 4.0, s_hat / D, o_hat / 2.0,
                        (g_hat - 10 * np.log10(c.noise / c.p_max)) / 20.0]
        if c.defence == "va" and c.use_sanit:
            # impute low-trust agents with the trusted mean at their server
            low = self.tau < c.tau_th
            ok = (~low).astype(float)
            imp = []
            for f in rep_feat:
                sb, _ = self._srv_sum(f * ok)
                nb, _ = self._srv_sum(ok)
                imp.append(np.where(low, sb / np.maximum(nb, 1.0), f))
            rep_feat = imp
        dem_b, _ = self._srv_sum(dem)
        self.cong = np.clip(dem_b / cap_srv_tot, 0.0, 5.0)
        self.share = share
        trust_feat = self.tau if c.defence == "va" else np.ones((E, N))
        self.rep_state = np.stack(rep_feat + [b / 4.0, trust_feat], -1).astype(np.float32)

        # ---- new channel
        self.g = self.g_avg * rng.exponential(1.0, (E, N))
        self.t += 1

        # ---- reward (shared) and attacker reward
        backlog = self.Lq.sum(-1) + self.Sa.sum(-1)
        cost_i = (e_loc + e_tx + e_srv) / c.e_ref + c.omega * backlog + c.psi * drop
        rew = -cost_i.mean(-1)
        nh = np.maximum(honest.sum(-1), 1)
        atk_rew = (cost_i * honest).sum(-1) / nh - 5.0 * (alarm & comp).sum(-1)

        age_w = (done * (self.ages + 1)).sum(-1)       # completed-bit ages [slots]
        info = dict(e_loc=e_loc, e_tx=e_tx, e_srv=e_srv, done=done.sum(-1), drop=drop,
                    arr=arr, age_w=age_w, done_c=done, alarm=alarm, share=share,
                    loss_meas=loss_meas, loss_bound=loss_bound, used=used, cap_srv=cap_srv,
                    atk_rew=atk_rew, tau=self.tau.copy())
        return self.obs(), rew.astype(np.float32), info

    def critic_state(self):
        """Global state for the centralised critic: [E, N*REP_DIM]."""
        if not hasattr(self, "rep_state"):
            self.rep_state = np.zeros((self.E, self.c.N, REP_DIM), np.float32)
            self.rep_state[..., -1] = 1.0
        return self.rep_state.reshape(self.E, -1)
