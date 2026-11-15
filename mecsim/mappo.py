"""MAPPO / IPPO with a shared actor, plus the training-side defence variants."""
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)


def mlp(i, o, h=64):
    return nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o))


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.net = mlp(obs_dim, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def dist(self, o):
        return torch.distributions.Normal(self.net(o), self.log_std.exp())

    @torch.no_grad()
    def act(self, o, deterministic=False):
        d = self.dist(torch.as_tensor(o))
        u = d.mean if deterministic else d.sample()
        return torch.sigmoid(u).numpy(), u.numpy(), d.log_prob(u).sum(-1).numpy()


class Critic(nn.Module):
    """V_i(s, o_i). The global state is encoded once per environment step."""

    def __init__(self, state_dim, obs_dim, central=True, h=64):
        super().__init__()
        self.central = central
        if central:
            self.enc = nn.Sequential(nn.Linear(state_dim, 128), nn.Tanh(), nn.Linear(128, h), nn.Tanh())
            self.head = mlp(h + obs_dim, 1, h)
        else:
            self.head = mlp(obs_dim, 1, h)

    def forward(self, state, obs):
        """state [B,S] (or None), obs [B,N,O] -> values [B,N]."""
        if self.central:
            z = self.enc(state)[:, None, :].expand(-1, obs.shape[1], -1)
            obs = torch.cat([z, obs], -1)
        return self.head(obs).squeeze(-1)


class PPO:
    """Shared-actor PPO. critic='central' gives MAPPO, critic='local' gives IPPO."""

    def __init__(self, obs_dim, act_dim, state_dim, critic="central", lr=5e-4, gamma=0.95,
                 lam=0.95, clip=0.2, epochs=5, ent=0.003, sa_coef=0.0, sa_eps=0.2,
                 sa_dims=(4, 5), seed=0):
        torch.manual_seed(seed)
        self.actor = Actor(obs_dim, act_dim)
        self.critic_mode = critic
        # central: agent-specific global state (encoded global state + own observation), as in MAPPO
        self.critic = Critic(state_dim, obs_dim, central=(critic == "central"))
        self.opt = torch.optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()), lr=lr)
        self.gamma, self.lam, self.clip, self.epochs, self.ent = gamma, lam, clip, epochs, ent
        self.sa_coef, self.sa_eps, self.sa_dims = sa_coef, sa_eps, list(sa_dims)
        self.ret_mean, self.ret_std = 0.0, 1.0
        self.lr0 = lr

    @torch.no_grad()
    def value(self, state, obs):
        """Returns per-agent values shaped [E,N], de-normalised."""
        st = torch.as_tensor(state) if self.critic_mode == "central" else None
        return self.critic(st, torch.as_tensor(obs)).numpy() * self.ret_std + self.ret_mean

    def update(self, buf, last_val, frac=0.0):
        """buf: dict of arrays with leading dims [T,E,...]; weights w [T,E,N]."""
        T, E, N = buf["logp"].shape
        for g in self.opt.param_groups:      # linear learning-rate decay
            g["lr"] = self.lr0 * (1.0 - 0.8 * frac)
        rew, val = buf["rew"], buf["val"]            # rew [T,E]; val [T,E] or [T,E,N]
        if val.ndim == 3:
            rew = np.repeat(rew[..., None], N, -1)
        adv = np.zeros_like(val)
        gae = 0.0
        nxt = last_val
        for t in reversed(range(T)):
            delta = rew[t] + self.gamma * nxt - val[t]
            gae = delta + self.gamma * self.lam * gae
            adv[t] = gae
            nxt = val[t]
        ret = adv + val
        self.ret_mean, self.ret_std = float(ret.mean()), float(ret.std() + 1e-6)
        adv_a = adv if adv.ndim == 3 else np.repeat(adv[..., None], N, -1)
        w = buf["w"].reshape(-1)
        a = adv_a.reshape(-1)
        a = (a - (a * w).sum() / w.sum()) / (a.std() + 1e-6)

        obs = torch.as_tensor(buf["obs"].reshape(T * E * N, -1))
        u = torch.as_tensor(buf["u"].reshape(T * E * N, -1))
        logp0 = torch.as_tensor(buf["logp"].reshape(-1))
        adv_t = torch.as_tensor(a.astype(np.float32))
        w_t = torch.as_tensor(w.astype(np.float32))
        ret_n = ((ret - self.ret_mean) / self.ret_std).astype(np.float32)
        c_state = torch.as_tensor(buf["state"].reshape(T * E, -1)) if self.critic_mode == "central" else None
        c_obs = torch.as_tensor(buf["obs"].reshape(T * E, N, -1))
        ret_t = torch.as_tensor(ret_n.reshape(-1))
        cw = w_t
        for _ in range(self.epochs):
            d = self.actor.dist(obs)
            logp = d.log_prob(u).sum(-1)
            ratio = (logp - logp0).exp()
            s1 = ratio * adv_t
            s2 = ratio.clamp(1 - self.clip, 1 + self.clip) * adv_t
            pl = -(torch.min(s1, s2) * w_t).sum() / w_t.sum()
            entl = -(d.entropy().sum(-1) * w_t).sum() / w_t.sum()
            v = self.critic(c_state, c_obs).reshape(-1)
            vl = (((v - ret_t) ** 2) * cw).sum() / cw.sum()
            loss = pl + 0.5 * vl + self.ent * entl
            if self.sa_coef > 0:
                # one-step adversarial smoothness regulariser on report-derived inputs
                o2 = obs.clone().requires_grad_(True)
                mu = self.actor.net(o2)
                gsign = torch.autograd.grad(((mu - mu.detach() + 1e-3 * torch.randn_like(mu)) ** 2).sum(), o2)[0].sign()
                mask = torch.zeros(obs.shape[1])
                mask[self.sa_dims] = 1.0
                o_adv = obs + self.sa_eps * gsign * mask
                loss = loss + self.sa_coef * ((self.actor.net(o_adv) - self.actor.net(obs).detach()) ** 2).sum(-1).mean()
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()), 5.0)
            self.opt.step()

    def state_dict(self):
        return dict(actor=self.actor.state_dict(), critic=self.critic.state_dict(),
                    rm=self.ret_mean, rs=self.ret_std)

    def load_state_dict(self, d):
        self.actor.load_state_dict(d["actor"])
        self.critic.load_state_dict(d["critic"])
        self.ret_mean, self.ret_std = d["rm"], d["rs"]
