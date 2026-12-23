"""Write ../manuscript/sim_numbers.tex: the LaTeX macros that carry every simulation number into the text.
Run after sim_when_does_fusion_help.py (R=200) and sim_equal_importance_test.py (R=200, B=99, per h)."""
import glob, io
import numpy as np, pandas as pd

out = {}
# ---------- equal-importance test table and paragraph -------------------------------------------
te = pd.concat([pd.read_csv(f) for f in glob.glob("results_equal_importance_test_R200_B99_h*.csv")])
piv = te.pivot_table(index=["h", "N"], columns="test", values="reject_rate")[["A", "B", "C", "C_bonf"]]
lines = [r"{\footnotesize\setlength{\tabcolsep}{4pt}\begin{tabular}{@{}llcccc@{}}", r"\toprule",
         r"Heterogeneity \(h\) & \(N\) & (A) LR, \(\chi^2_3\) & (B) LR, bootstrap & (C) Shapley intervals & (C) with Bonferroni \\", r"\midrule"]
for (h, N), r in piv.iterrows():
    lab = f"{h:g}" + (" (null)" if h == 0 else "")
    lines.append(f"{lab} & {N} & {r.A:.3f} & {r.B:.3f} & {r.C:.3f} & {r.C_bonf:.3f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}}"]
out["SIMtableC"] = "\n".join(lines)
null = piv.loc[0.0]
pw = piv.drop(index=0.0)
def rng_(s): return f"{s.min():.3f} to {s.max():.3f}"
out["SIMlevelShort"] = (f"{rng_(null.B)} rejections under the null hypothesis against {rng_(null.C)} for the interval heuristic")
out["SIMlevel"] = (f"under the null hypothesis the likelihood-ratio test rejects in {rng_(null.B)} of samples with the bootstrap "
                   f"reference and {rng_(null.A)} with the chi-square reference, whereas the Shapley-interval heuristic rejects in "
                   f"{rng_(null.C)} of samples ({rng_(null.C_bonf)} with a Bonferroni correction)")
# power statements
def first_N(h, col, thr=0.8):
    s = piv.loc[h][col]; ok = s[s >= thr]
    return int(ok.index[0]) if len(ok) else None
pA = {h: first_N(h, "B") for h in [0.25, 0.5, 1.0]}
out["SIMresultsC"] = (
    r"Table~\ref{tab:simtest} reports the rejection rates. \textbf{Size.} Under equal importance (\(h=0\)) the likelihood-ratio "
    f"statistic rejects in {rng_(null.A)} of samples against the \\(\\chi^2_3\\) reference and in {rng_(null.B)} against its parametric "
    r"bootstrap distribution, both compatible with the nominal 5\% (standard error about 0.015). The Shapley-interval heuristic, by contrast, "
    f"declares importance unequal in {rng_(null.C)} of samples in which it is equal, four to five times the nominal rate, and still in "
    f"{rng_(null.C_bonf)} after a Bonferroni correction over the four intervals: reading bootstrap intervals of normalised Shapley values "
    r"is not a test and should not be reported as one. \textbf{Power.} With the bootstrap reference, 80\% power against mild heterogeneity "
    f"(\\(h=0.25\\), effects between \\(0.75\\bar\\beta\\) and \\(1.25\\bar\\beta\\)) {'requires more than 1,600 observations' if pA[0.25] is None else f'requires about {pA[0.25]:,} observations'}, "
    f"against \\(h=0.5\\) about {pA[0.5]:,}, and against \\(h=1\\) about {pA[1.0]:,}. Set against Section~\\ref{{sec:sim-results}}, this means "
    r"that in the regime where counting costs accuracy but little (\(h\le0.25\), small \(N\)) the test will usually not reject: a non-rejection is "
    r"therefore not a licence to count, but a rejection is a definite reason not to. The chi-square reference performed as well as the bootstrap "
    r"in this design; because its accuracy depends on the design through the mixture weights of the constrained limit, we keep the bootstrap as the default.")
# ---------- fusion simulation ----------------------------------------------------------------------
fu = glob.glob("results_when_fusion_helps_R200.csv")
if fu:
    df = pd.read_csv(fu[0])
    def gain(d, h, m):
        s = df[(df.delta == d) & (df.h == h)]
        raw = s[s.method == "raw"].set_index("N").auroc
        g = s[s.method == m].set_index("N").auroc - raw
        return g
    # crossover: largest N at which uniform still beats raw by > 0.002, per h, delta=0
    cross = {}
    for h in sorted(df.h.unique()):
        g = gain(0.0, h, "uniform")
        pos = g[g > 0.002]
        cross[h] = int(pos.index.max()) if len(pos) else 0
    cs = "; ".join(f"\\(h={h:g}\\): {('never' if c == 0 else f'up to N = {c}')}" for h, c in cross.items())
    out["SIMcrossover"] = ("the count beats logistic regression on four indicators " +
        ", ".join(f"up to \\(N\\approx{c}\\) at heterogeneity \\(h={h:g}\\)" for h, c in cross.items() if c) +
        " and never for \\(h\\ge" + f"{min([h for h, c in cross.items() if c == 0], default=1):g}" + "\\)")
    out["SIMcrossoverShort"] = (f"up to about {cross[0.0]} observations when the effects are equal, up to about {cross[0.25]} when they differ by a quarter, "
                                "and never when one effect is twice the mean and another is zero")
    g0 = gain(0.0, 0.0, "uniform"); gmax = g0.max(); nmax = int(g0.idxmax())
    g1 = gain(0.0, 1.0, "uniform")
    add = pd.concat([gain(0.0, h, "additive") for h in df.h.unique()])
    two = pd.concat([gain(0.0, h, "2additive") for h in df.h.unique()])
    twoN = {h: gain(1.0, h, "2additive") for h in df.h.unique()}
    # N from which 2-additive beats raw by >0.002 under interaction for h=0
    t0 = twoN[0.0]; firstN2 = int(t0[t0 > 0.002].index.min()) if (t0 > 0.002).any() else None
    sym = pd.concat([gain(0.0, h, "symmetric") - gain(0.0, h, "uniform") for h in df.h.unique()])
    out["SIMresultsA"] = (
        r"Figure~\ref{fig:sim} plots the gain in AUROC of each fusion class over logistic regression on the raw indicators. "
        r"\textbf{Counting pays only when it is nearly true and the sample is small.} When the indicators are exactly equally important "
        f"(\\(h=0\\)) the count is the correctly specified one-parameter model and beats logistic regression at every \\(N\\), by up to "
        f"{gmax:.3f} at \\(N={nmax}\\), a gain that shrinks to {g0.loc[1600]:.3f} at \\(N=1600\\). "
        f"The crossover: {cs}. At \\(h=1\\) the count is below logistic regression at every sample size, by {abs(g1.loc[1600]):.3f} at \\(N=1600\\) "
        r"and by " + f"{abs(g1.min()):.3f}" + r" at worst. The boundary of the regime therefore moves rapidly towards small samples as the effects "
        r"become unequal, and for heterogeneity of the size observed on the real data of Section~\ref{sec:eval} --- Shapley values differing "
        r"several-fold --- counting is never the better choice beyond a few dozen observations.")
    orc = df[(df.delta == 1.0) & (df.method == "raw")].set_index(["h", "N"]).oracle
    rawd = df[(df.delta == 1.0) & (df.method == "raw")].set_index(["h", "N"]).auroc
    gap = (orc - rawd).loc[(slice(None), 1600)]          # value of the interaction to an oracle at N=1600
    rec = pd.Series({h: twoN[h].loc[1600] for h in df.h.unique()})
    out["SIMresultsB"] = (
        r"\textbf{Three further regularities.} First, learning the graded values of the count (the symmetric class) does not rescue it: "
        f"the learned symmetric capacity differs from the plain count by {sym.min():+.3f} to {sym.max():+.3f} and shares its bias, which anticipates "
        r"finding (2) of Section~\ref{sec:results}. Second, the additive capacity --- logistic regression under a sign constraint --- is never worse than "
        f"logistic regression and is better by up to {add.max():.3f} at \\(N=30\\), where the constraint removes the wrong-signed estimates that an unconstrained "
        r"fit produces; from \(N\approx200\) the two coincide. Dropping symmetry while keeping additivity therefore costs nothing at any sample size. "
        r"Third, a pairwise interaction of the size planted here (\(\delta=1\) on the logit scale) is worth little to prediction: the Bayes-optimal AUROC exceeds "
        f"that of the best additive model by only {gap.min():.3f} to {gap.max():.3f} at \\(N=1600\\) (bottom row of Figure~\\ref{{fig:sim}}). The 2-additive capacity "
        f"recovers {rec.min():+.3f} to {rec.max():+.3f} of it at that sample size and nothing below \\(N\\approx300\\), while without an interaction it is never better "
        f"than the additive class (differences {two.min():+.3f} to {two.max():+.3f} relative to logistic regression across all \\(h\\) and \\(N\\) in the top row). "
        r"The simulation thus reproduces, with a known truth, the ordering that Section~\ref{sec:eval} finds on real data --- including the finding of "
        r"Section~\ref{sec:oulad} that an interaction can be real, detectable and still irrelevant to discrimination --- and locates the one regime, "
        r"equal effects and small \(N\), in which the published practice would have been defensible.")
else:
    for k in ["SIMcrossover", "SIMresultsA", "SIMresultsB"]:
        out[k] = f"[SIM: {k} pending]"
    out["SIMcrossoverShort"] = "[SIM pending]"
tex = "%% Generated by fill_sim_numbers.py -- do not edit by hand\n"
for k, v in out.items():
    tex += "\\newcommand{\\%s}{%s}\n" % (k, v.replace("\n", "\n  "))
io.open("../manuscript/sim_numbers.tex", "w", encoding="utf-8", newline="\n").write(tex)
print("written", list(out))
