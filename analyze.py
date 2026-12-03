"""Aggregate results/ into LaTeX tables, figures and number macros.

  python analyze.py [output_dir]

Every number in the manuscript's abstract and results section comes from this script.
"""
import glob, json, os, re, math, sys
from collections import defaultdict
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
# tables, figures and macros go to ./generated unless another folder is given
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "generated")
os.makedirs(OUT, exist_ok=True)

NAMES = {"local": "Local", "offload": "Offload", "greedy": "Greedy", "mappo": "MAPPO", "ippo": "IPPO",
         "sa": "MAPPO-SA", "tm": "MAPPO-TM", "rep": "MAPPO-Rep", "va": r"\VA", "oracle": "Oracle",
         "va_nocusum": "no CUSUM", "va_noproj": "no projection/caps",
         "va_nosanit": "no critic sanitising / trust-weighted update"}
LEARNED = ["mappo", "ippo", "sa", "tm", "rep", "va", "oracle"]
RHOS = ["0.1", "0.2", "0.3", "0.4"]


def load(pattern):
    """-> {name: [result dict per seed]} for files results/<pattern> named <name>_s<seed>.json"""
    out = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(RES, pattern))):
        m = re.match(r"(.*)_s(\d+)\.json$", os.path.basename(f))
        out[m.group(1)].append(json.load(open(f)))
    return out


def vals(runs, pair, key):
    return np.array([r["evals"][pair][key] for r in runs
                     if pair in r["evals"] and r["evals"][pair].get(key) is not None], float)


def ms(x):
    """mean and 95% CI half-width"""
    x = np.asarray(x, float)
    if len(x) == 0:
        return float("nan"), float("nan")
    if len(x) == 1:
        return float(x[0]), 0.0
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))


def fmt(x, scale=1.0, d=2):
    m, h = ms(np.asarray(x) * scale)
    if math.isnan(m):
        return "--"
    return f"{m:.{d}f} $\\pm$ {h:.{d}f}"


def welch(a, b):
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def pstr(p):
    if math.isnan(p):
        return "n/a"
    return "$p<0.001$" if p < 0.001 else f"$p={p:.3f}"  + "$"


M = {}  # macros


def macro(name, value):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    M[name] = value


def write(name, text):
    with open(os.path.join(OUT, name), "w") as f:
        f.write(text)


clean = load("clean/*.json")
tr = load("train_attack/*.json")
adaptive = load("adaptive/*.json")
abl_rt = load("ablation_rt/*.json")
sens_det = load("sens_det/*.json")
sens_cap = load("sens_cap/*.json")
scale = load("scale/*.json")

nseeds = max((len(v) for v in clean.values()), default=0)
macro("resSeeds", str(nseeds) if nseeds else "5")
allruns = [r for d in (clean, tr, scale) for v in d.values() for r in v if "train_s" in r]
macro("resRuns", str(len(allruns)))
tot = sum(r["total_s"] for d in (clean, tr, scale, adaptive, abl_rt, sens_det, sens_cap) for v in d.values() for r in v)
macro("resCoreHours", f"{tot / 3600:.0f}")

# ---- Proposition 1(b): largest omega with E exp(omega(|Z|-beta)) <= 1, Z standard normal
def mgf(w, beta):
    return 2 * stats.norm.cdf(w) * math.exp(w * w / 2 - w * beta)
lo, hi = 1e-6, 10.0
for _ in range(100):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if mgf(mid, 2.0) <= 1 else (lo, mid)
omega = math.floor(lo * 10) / 10
macro("resOmega", f"{omega:.1f}")
e = -omega * 6 / math.log(10)
macro("resFAbound", f"10^{{{math.ceil(e)}}}")

KEYS = [("energy_per_task", 1e3, 2), ("latency_mean", 1e3, 0), ("latency_p95", 1e3, 0), ("miss_rate", 100, 2)]

# ---------------------------------------------------------------- E1: no attack
rows = []
for m in ["local", "offload", "greedy"] + LEARNED:
    if m not in clean:
        continue
    rows.append(f"{NAMES[m]} & " + " & ".join(fmt(vals(clean[m], "none:0", k), s, d) for k, s, d in KEYS) + r" \\")
    if m == "greedy":
        rows.append(r"\midrule")
write("tab_clean.tex", r"""\begin{table}[!htb]
\centering
\caption{E1: performance without attack (mean $\pm$ 95\% confidence interval over seeds). The Oracle
coincides with MAPPO when no device is compromised.}
\label{tab:clean}
\small
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{lcccc}
\toprule
\textbf{Method} & \textbf{Energy/task (mJ)} & \textbf{Mean latency (ms)} & \textbf{P95 latency (ms)} & \textbf{Miss rate (\%)} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
""")

# ------------------------------------------------- E2/E3: run-time attacks, figure
COL = {"mappo": "black", "ippo": "gray", "sa": "brown", "tm": "orange", "rep": "violet", "va": "blue", "oracle": "green!50!black"}
MARK = {"mappo": "square*", "ippo": "square", "sa": "triangle", "tm": "diamond*", "rep": "o", "va": "*", "oracle": "x"}
panels = [("miss_rate", 100, "Miss rate (\\%)"), ("latency_mean", 1e3, "Mean latency (ms)"), ("energy_per_task", 1e3, "Energy/task (mJ)")]
fig = [r"""\begin{figure}[!htb]
\centering
\begin{tikzpicture}
\begin{groupplot}[group style={group size=3 by 2, horizontal sep=1.35cm, vertical sep=1.9cm},
  width=5.0cm, height=4.2cm, xlabel={$\rho$}, xtick={0,0.1,0.2,0.3,0.4}, tick label style={font=\scriptsize},
  label style={font=\scriptsize}, title style={font=\scriptsize}, grid=major, grid style={gray!20},
  legend style={font=\scriptsize, legend columns=4, /tikz/every even column/.append style={column sep=0.2cm}},
  error bars/y dir=both, error bars/y explicit, every axis plot/.append style={mark size=1.4pt}]"""]
first = True
for atk in ("A1", "A2"):
    for key, sc, lab in panels:
        fig.append(f"\\nextgroupplot[title={{{atk}: {lab}}}" + (", legend to name=rtlegend]" if first else "]"))
        for m in LEARNED:
            if m not in clean:
                continue
            pts = []
            for rho in ["0"] + RHOS:
                pair = "none:0" if rho == "0" else f"{atk}:{rho}"
                mu, hw = ms(vals(clean[m], pair, key) * sc)
                if not math.isnan(mu):
                    pts.append(f"({rho},{mu:.4g}) +- (0,{hw:.4g})")
            fig.append(f"\\addplot[{COL[m]}, mark={MARK[m]}] coordinates {{{' '.join(pts)}}};")
            if first:
                fig.append(f"\\addlegendentry{{{NAMES[m]}}}")
        first = False
fig.append(r"""\end{groupplot}
\end{tikzpicture}

\pgfplotslegendfromname{rtlegend}
\caption{E2 and E3: run-time attacks on policies trained without attack. Honest devices' deadline-miss rate,
mean latency and energy per completed task against the compromised fraction $\rho$, for the selfish (A1, top)
and energy-depletion (A2, bottom) attackers. Error bars are 95\% confidence intervals over seeds.}
\label{fig:runtime}
\end{figure}
""")
write("fig_runtime.tex", "\n".join(fig))

# ------------------------------------------------- E3: run-time attacks, table at rho = 0.2 and 0.4
def rt_table(rhos, label, cap):
    rows = []
    for m in LEARNED:
        if m not in clean:
            continue
        cells = []
        for atk in ("A1", "A2"):
            for rho in rhos:
                cells += [fmt(vals(clean[m], f"{atk}:{rho}", "miss_rate"), 100, 2),
                          fmt(vals(clean[m], f"{atk}:{rho}", "latency_mean"), 1e3, 0)]
        rows.append(f"{NAMES[m]} & " + " & ".join(cells) + r" \\")
    hdr = " & ".join(f"\\multicolumn{{2}}{{c}}{{{atk}, $\\rho={rho}$}}" for atk in ("A1", "A2") for rho in rhos)
    sub = " & ".join(["Miss (\\%) & Lat. (ms)"] * (2 * len(rhos)))
    n = 4 * len(rhos)
    return (r"""\begin{table}[!htb]
\centering
\caption{""" + cap + r"""}
\label{""" + label + r"""}
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{l""" + "c" * n + r"""}
\toprule
 & """ + hdr + r""" \\
\textbf{Method} & """ + sub + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
""")
write("tab_runtime.tex", rt_table(["0.2", "0.4"], "tab:runtime",
      "E3: run-time attacks on policies trained without attack. Deadline-miss rate and mean latency of honest devices (mean $\\pm$ 95\\% CI)."))

# ------------------------------------------------- E3: training-time attacks
rows = []
for m in LEARNED:
    cells = []
    for atk in ("A1", "A2"):
        for rho in ("0.2", "0.4"):
            runs = tr.get(f"{m}_{atk}_{rho}", [])
            cells += [fmt(vals(runs, f"{atk}:{rho}", "miss_rate"), 100, 2), fmt(vals(runs, f"{atk}:{rho}", "latency_mean"), 1e3, 0),
                      fmt(vals(runs, f"{atk}:{rho}", "energy_per_task"), 1e3, 2)]
    rows.append(f"{NAMES[m]} & " + " & ".join(cells) + r" \\")
hdr = " & ".join(f"\\multicolumn{{3}}{{c}}{{{atk}, $\\rho={rho}$}}" for atk in ("A1", "A2") for rho in ("0.2", "0.4"))
write("tab_train.tex", r"""\begin{sidewaystable}
\centering
\caption{E3: policies trained and evaluated under attack. Deadline-miss rate (\%), mean latency (ms) and energy per task (mJ) of honest devices (mean $\pm$ 95\% CI).}
\label{tab:train}
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{l""" + "c" * 12 + r"""}
\toprule
 & """ + hdr + r""" \\
\textbf{Method} & """ + " & ".join(["Miss & Lat. & Energy"] * 4) + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{sidewaystable}
""")

# ------------------------------------------------- E4: adaptive attackers
rows = []
for m in ("mappo", "rep", "tm", "va"):
    if m not in adaptive:
        continue
    for atk, an in (("A3rider", "rider"), ("A3rl", "learned")):
        cells = []
        for rho in ("0.2", "0.4"):
            p = f"{atk}:{rho}"
            cells += [fmt(vals(adaptive[m], p, "miss_rate"), 100, 2), fmt(vals(adaptive[m], p, "latency_mean"), 1e3, 0),
                      fmt(vals(adaptive[m], p, "share_loss_meas"), 100, 1)]
            cells.append(fmt(vals(adaptive[m], p, "share_loss_bound"), 100, 1) if m == "va" else "--")
        rows.append(f"{NAMES[m]} & {an} & " + " & ".join(cells) + r" \\")
write("tab_adaptive.tex", r"""\begin{table}[!htb]
\centering
\caption{E4: adaptive attackers at run time. Miss rate (\%), mean latency (ms), CPU share lost by honest devices (\%, measured against truthful reporting)
and, for \VA, the bound of Proposition~\ref{prop:share} evaluated in the same slots (mean $\pm$ 95\% CI).}
\label{tab:adaptive}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{llcccccccc}
\toprule
 & & \multicolumn{4}{c}{$\rho=0.2$} & \multicolumn{4}{c}{$\rho=0.4$} \\
\textbf{Method} & \textbf{Attacker} & Miss & Lat. & Share lost & Bound & Miss & Lat. & Share lost & Bound \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
""")

# ------------------------------------------------- E6: ablations
rows = []
for m in ("va", "va_nocusum", "va_noproj", "va_nosanit"):
    src = clean if m == "va" else abl_rt
    if m not in src:
        continue
    cells = []
    for p in ("none:0", "A1:0.4", "A2:0.4"):
        cells += [fmt(vals(src[m], p, "miss_rate"), 100, 2), fmt(vals(src[m], p, "latency_mean"), 1e3, 0)]
    for atk in ("A1", "A2"):
        runs = tr.get(f"{m}_{atk}_0.4", [])
        cells += [fmt(vals(runs, f"{atk}:0.4", "miss_rate"), 100, 2), fmt(vals(runs, f"{atk}:0.4", "latency_mean"), 1e3, 0)]
    rows.append(("Full " if m == "va" else "") + f"{NAMES[m]} & " + " & ".join(cells) + r" \\")
write("tab_ablation.tex", r"""\begin{sidewaystable}
\centering
\caption{E6: ablation of \VA{}. Left: components disabled at run time for the policy trained without attack. Right: variants trained and evaluated
under attack. Miss rate (\%) and mean latency (ms) of honest devices at $\rho=0.4$ (mean $\pm$ 95\% CI).}
\label{tab:ablation}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{L{3.6cm}cccccccccc}
\toprule
 & \multicolumn{6}{c}{Run-time attack} & \multicolumn{4}{c}{Training-time attack} \\
 & \multicolumn{2}{c}{No attack} & \multicolumn{2}{c}{A1} & \multicolumn{2}{c}{A2} & \multicolumn{2}{c}{A1} & \multicolumn{2}{c}{A2} \\
\textbf{Variant} & Miss & Lat. & Miss & Lat. & Miss & Lat. & Miss & Lat. & Miss & Lat. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{sidewaystable}
""")

# ------------------------------------------------- E6: detector sensitivity
rows = []
for kap in ("0.5", "1", "2", "3", "4"):
    for h in ("2", "6", "12"):
        runs = sens_det.get(f"k{kap}_h{h}", [])
        if not runs:
            continue
        fa = vals(runs, "none:0", "false_alarm_rate")
        rows.append(f"{kap} & {h} & {ms(fa * 1e4)[0]:.2f} & {fmt(vals(runs, 'none:0', 'miss_rate'), 100, 2)} & "
                    f"{fmt(vals(runs, 'A2:0.2', 'detection_rate'), 100, 0)} & {fmt(vals(runs, 'A2:0.2', 'detection_delay'), 1, 1)} & "
                    f"{fmt(vals(runs, 'A3rider:0.4', 'detection_rate'), 100, 0)} & {fmt(vals(runs, 'A3rider:0.4', 'share_loss_meas'), 100, 1)} & "
                    f"{fmt(vals(runs, 'A3rider:0.4', 'miss_rate'), 100, 2)}" + r" \\")
write("tab_sens_det.tex", r"""\begin{table}[!htb]
\centering
\caption{E6: sensitivity to the detector. False alarms per $10^4$ device-slots and miss rate without attack; detection rate (\%) and delay (slots) for A2 at $\rho=0.2$;
detection rate, CPU share lost (\%) and miss rate (\%) for the threshold rider at $\rho=0.4$. The rider adapts its bias to $\beta_k$.}
\label{tab:sensdet}
\scriptsize
\setlength{\tabcolsep}{4pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{cc|cc|cc|ccc}
\toprule
 & & \multicolumn{2}{c|}{No attack} & \multicolumn{2}{c|}{A2, $\rho=0.2$} & \multicolumn{3}{c}{Rider, $\rho=0.4$} \\
$\beta_k$ & $h_k$ & False alarms & Miss & Detected & Delay & Detected & Share lost & Miss \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
""")

# ------------------------------------------------- E6: influence caps
rows = []
for ds in ("0", "1", "3", "5", "10"):
    for H in ("0.5", "1", "2", "4"):
        runs = sens_cap.get(f"ds{ds}_H{H}", [])
        if not runs:
            continue
        rows.append(f"{ds} & {H} & {fmt(vals(runs, 'none:0', 'miss_rate'), 100, 2)} & {fmt(vals(runs, 'none:0', 'latency_mean'), 1e3, 0)} & "
                    f"{fmt(vals(runs, 'A1:0.4', 'miss_rate'), 100, 2)} & {fmt(vals(runs, 'A1:0.4', 'latency_mean'), 1e3, 0)} & "
                    f"{fmt(vals(runs, 'A1:0.4', 'share_loss_meas'), 100, 1)} & {fmt(vals(runs, 'A1:0.4', 'share_loss_bound'), 100, 1)}" + r" \\")
write("tab_sens_cap.tex", r"""\begin{table}[!htb]
\centering
\caption{E6: sensitivity to the influence caps $\delta_s$ (slots) and $H$ (slots), for the policy trained with the default caps. Miss rate (\%) and mean latency (ms)
without attack and under A1 at $\rho=0.4$; CPU share lost by honest devices (\%) and its bound.}
\label{tab:senscap}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{cc|cc|cccc}
\toprule
 & & \multicolumn{2}{c|}{No attack} & \multicolumn{4}{c}{A1, $\rho=0.4$} \\
$\delta_s$ & $H$ & Miss & Lat. & Miss & Lat. & Share lost & Bound \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
""")

# ------------------------------------------------- E5: scalability
rows = []
for n in (10, 20, 40, 80):
    for m in ("mappo", "va"):
        runs = clean.get(m, [])[:3] if n == 20 else scale.get(f"{m}_N{n}", [])
        if not runs:
            continue
        cells = []
        for p in ("none:0", "A1:0.2", "A2:0.2"):
            cells += [fmt(vals(runs, p, "miss_rate"), 100, 2), fmt(vals(runs, p, "energy_per_task"), 1e3, 2)]
        us = ms(vals(runs, "A1:0.2", "defence_us_per_slot"))[0] if m == "va" else float("nan")
        rows.append(f"{n} & {NAMES[m]} & " + " & ".join(cells) + " & " + ("--" if math.isnan(us) else f"{us:.0f}") + r" \\")
write("tab_scale.tex", r"""\begin{table}[!htb]
\centering
\caption{E5: scalability with five devices per server (three seeds). Miss rate (\%) and energy per task (mJ) of honest devices without attack and under
run-time attacks at $\rho=0.2$, and the time the defence adds per slot for all $N$ devices in our NumPy implementation.}
\label{tab:scale}
\scriptsize
\setlength{\tabcolsep}{4pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{rlccccccc}
\toprule
 & & \multicolumn{2}{c}{No attack} & \multicolumn{2}{c}{A1} & \multicolumn{2}{c}{A2} & Defence \\
$N$ & \textbf{Method} & Miss & Energy & Miss & Energy & Miss & Energy & ($\mu$s/slot) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
""")

# ------------------------------------------------- learning curves
fig = [r"""\begin{figure}[!htb]
\centering
\begin{tikzpicture}
\begin{axis}[width=0.95\columnwidth, height=5.2cm, xlabel={Training iteration}, ylabel={Mean reward per slot},
  tick label style={font=\scriptsize}, label style={font=\scriptsize}, grid=major, grid style={gray!20},
  legend style={font=\scriptsize, legend columns=3, at={(0.5,-0.32)}, anchor=north}, no markers]"""]
for m in ("mappo", "ippo", "sa", "tm", "rep", "va"):
    cs = [r["curve"] for r in clean.get(m, []) if "curve" in r]
    if not cs:
        continue
    c = np.mean(cs, 0)
    c = np.convolve(c, np.ones(5) / 5, mode="valid")
    pts = " ".join(f"({i + 2},{v:.4f})" for i, v in enumerate(c) if i % 3 == 0)
    fig.append(f"\\addplot[{COL[m]}, thick] coordinates {{{pts}}};\n\\addlegendentry{{{NAMES[m]}}}")
fig.append(r"""\end{axis}
\end{tikzpicture}
\caption{Training without attack: reward per slot, averaged over seeds and smoothed over five iterations.}
\label{fig:curves}
\end{figure}
""")
write("fig_curves.tex", "\n".join(fig))

# ------------------------------------------------- headline numbers
def mean_of(src, name, pair, key, sc=1.0):
    return ms(vals(src.get(name, []), pair, key) * sc)[0]

def put(name, value, d=1):
    macro(name, "n/a" if (value is None or (isinstance(value, float) and math.isnan(value))) else f"{value:.{d}f}")

for m, tag in (("mappo", "Mappo"), ("ippo", "Ippo"), ("sa", "Sa"), ("tm", "Tm"), ("rep", "Rep"), ("va", "Va"), ("oracle", "Oracle")):
    put(f"res{tag}CleanMiss", mean_of(clean, m, "none:0", "miss_rate", 100), 2)
    put(f"res{tag}CleanLat", mean_of(clean, m, "none:0", "latency_mean", 1e3), 0)
    put(f"res{tag}CleanEnergy", mean_of(clean, m, "none:0", "energy_per_task", 1e3), 2)
    for atk in ("A1", "A2"):
        for rho, rt in (("0.2", "Two"), ("0.4", "Four")):
            a = "One" if atk == "A1" else "Two"
            put(f"res{tag}Rt{a}{rt}Miss", mean_of(clean, m, f"{atk}:{rho}", "miss_rate", 100), 2)
            put(f"res{tag}Rt{a}{rt}Lat", mean_of(clean, m, f"{atk}:{rho}", "latency_mean", 1e3), 0)
            put(f"res{tag}Rt{a}{rt}Energy", mean_of(clean, m, f"{atk}:{rho}", "energy_per_task", 1e3), 2)
            put(f"res{tag}Tr{a}{rt}Miss", mean_of(tr, f"{m}_{atk}_{rho}", f"{atk}:{rho}", "miss_rate", 100), 2)
            put(f"res{tag}Tr{a}{rt}Lat", mean_of(tr, f"{m}_{atk}_{rho}", f"{atk}:{rho}", "latency_mean", 1e3), 0)
            put(f"res{tag}Tr{a}{rt}Energy", mean_of(tr, f"{m}_{atk}_{rho}", f"{atk}:{rho}", "energy_per_task", 1e3), 2)

def pct(a, b):
    return 100.0 * (a - b) / b if b else float("nan")

e0 = mean_of(clean, "mappo", "none:0", "energy_per_task")
put("resMappoEnergyChgTwoFour", pct(mean_of(clean, "mappo", "A2:0.4", "energy_per_task"), e0), 0)
put("resMappoEnergyChgOneFour", pct(mean_of(clean, "mappo", "A1:0.4", "energy_per_task"), e0), 0)
put("resMappoTrEnergyChgTwoFour", pct(mean_of(tr, "mappo_A2_0.4", "A2:0.4", "energy_per_task"), e0), 0)
put("resVaCostEnergy", pct(mean_of(clean, "va", "none:0", "energy_per_task"), e0), 1)
put("resVaCostLat", pct(mean_of(clean, "va", "none:0", "latency_mean"), mean_of(clean, "mappo", "none:0", "latency_mean")), 1)
for p, tag in (("A3rider:0.2", "RiderTwo"), ("A3rider:0.4", "RiderFour"), ("A3rl:0.2", "LearnedTwo"), ("A3rl:0.4", "LearnedFour")):
    put(f"resVa{tag}Loss", mean_of(adaptive, "va", p, "share_loss_meas", 100), 1)
    put(f"resVa{tag}Bound", mean_of(adaptive, "va", p, "share_loss_bound", 100), 1)
    put(f"resVa{tag}Miss", mean_of(adaptive, "va", p, "miss_rate", 100), 2)
    put(f"resVa{tag}Lat", mean_of(adaptive, "va", p, "latency_mean", 1e3), 0)
    for m, mt in (("tm", "Tm"), ("rep", "Rep"), ("mappo", "Mappo")):
        put(f"res{mt}{tag}Miss", mean_of(adaptive, m, p, "miss_rate", 100), 2)
        put(f"res{mt}{tag}Lat", mean_of(adaptive, m, p, "latency_mean", 1e3), 0)
        put(f"res{mt}{tag}Loss", mean_of(adaptive, m, p, "share_loss_meas", 100), 1)
# detection under A2 with default detector (all rho pooled)
det = np.concatenate([vals(clean.get("va", []), f"A2:{r}", "detection_rate") for r in RHOS]) if "va" in clean else np.array([])
dly = np.concatenate([vals(clean.get("va", []), f"A2:{r}", "detection_delay") for r in RHOS]) if "va" in clean else np.array([])
fa = np.concatenate([vals(clean.get("va", []), p, "false_alarm_rate") for p in ["none:0"] + [f"{a}:{r}" for a in ("A1", "A2") for r in RHOS]]) if "va" in clean else np.array([])
put("resVaDetRate", ms(det * 100)[0], 0)
put("resVaDetDelay", ms(dly)[0], 1)
macro("resVaFalseAlarms", f"{int(round(fa.sum()))}" if len(fa) and fa.sum() == 0 else (f"{fa.mean():.2e}" if len(fa) else "n/a"))
worst = [mean_of(clean, "va", f"{a_}:{r_}", "miss_rate", 100) for a_ in ("A1", "A2") for r_ in RHOS]
worst += [mean_of(adaptive, "va", p_, "miss_rate", 100) for p_ in ("A3rider:0.2", "A3rider:0.4", "A3rl:0.2", "A3rl:0.4")]
put("resVaWorstMiss", np.nanmax(worst) if len(worst) else float("nan"), 2)
put("resVaTrustHonest", ms(vals(clean.get("va", []), "none:0", "trust_honest"))[0], 3)

# significance tests used in the text
tests = []
def test(label, a, b):
    p = welch(a, b)
    tests.append(f"{label}: p={p:.4g} (n={len(a)},{len(b)})")
    return p
if "va" in clean and "mappo" in clean:
    macro("resPVaMappoCleanEnergy", pstr(test("clean energy VA vs MAPPO", vals(clean["va"], "none:0", "energy_per_task"), vals(clean["mappo"], "none:0", "energy_per_task"))))
    macro("resPVaMappoCleanLat", pstr(test("clean latency VA vs MAPPO", vals(clean["va"], "none:0", "latency_mean"), vals(clean["mappo"], "none:0", "latency_mean"))))
    for atk, a in (("A1", "One"), ("A2", "Two")):
        macro(f"resPVaMappo{a}FourMiss", pstr(test(f"rt {atk}:0.4 miss VA vs MAPPO", vals(clean["va"], f"{atk}:0.4", "miss_rate"), vals(clean["mappo"], f"{atk}:0.4", "miss_rate"))))
        macro(f"resPVaMappo{a}FourLat", pstr(test(f"rt {atk}:0.4 lat VA vs MAPPO", vals(clean["va"], f"{atk}:0.4", "latency_mean"), vals(clean["mappo"], f"{atk}:0.4", "latency_mean"))))
        for b, bt in (("tm", "Tm"), ("rep", "Rep"), ("oracle", "Oracle")):
            if b in clean:
                macro(f"resPVa{bt}{a}FourLat", pstr(test(f"rt {atk}:0.4 lat VA vs {b}", vals(clean["va"], f"{atk}:0.4", "latency_mean"), vals(clean[b], f"{atk}:0.4", "latency_mean"))))
                macro(f"resPVa{bt}{a}FourMiss", pstr(test(f"rt {atk}:0.4 miss VA vs {b}", vals(clean["va"], f"{atk}:0.4", "miss_rate"), vals(clean[b], f"{atk}:0.4", "miss_rate"))))
        for b, bt in (("mappo", "Mappo"), ("tm", "Tm"), ("rep", "Rep"), ("oracle", "Oracle")):
            x, y = tr.get(f"va_{atk}_0.4", []), tr.get(f"{b}_{atk}_0.4", [])
            macro(f"resPTrVa{bt}{a}FourLat", pstr(test(f"train {atk}:0.4 lat VA vs {b}", vals(x, f"{atk}:0.4", "latency_mean"), vals(y, f"{atk}:0.4", "latency_mean"))))
            macro(f"resPTrVa{bt}{a}FourMiss", pstr(test(f"train {atk}:0.4 miss VA vs {b}", vals(x, f"{atk}:0.4", "miss_rate"), vals(y, f"{atk}:0.4", "miss_rate"))))
write("tests.txt", "\n".join(tests) + "\n")

write("macros.tex", "% generated by code/analyze.py -- do not edit\n" +
      "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())) + "\n")
print(f"wrote {len(M)} macros; seeds={nseeds}; training runs={len(allruns)}; core-hours={tot / 3600:.1f}")
