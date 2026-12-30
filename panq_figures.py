"""Figures and LaTeX table bodies from the output of panq_rebuild.py.
Usage: python panq_figures.py RESULTS_DIR PAPER_DIR"""
import os, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
R, P = sys.argv[1], sys.argv[2]
os.makedirs(f"{P}/figures", exist_ok=True)
INK, MUTED, BLUE = "#1f2328", "#6b7280", "#2a78d6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})
CAT = {"NOUN_CONCRETE": "Concrete noun", "NOUN_ABSTRACT": "Abstract noun", "GERUND": "Gerund", "NOUN_PROP": "Proper noun",
       "NOUN_ACTIVE_PART": "Active participle", "NOUN_PROP_FOREIGN": "Foreign proper noun", "NOUN_PASSIVE_PART": "Passive participle",
       "NOUN_NUM": "Numeral", "NOUN_TIME_PLACE": "Noun of time or place", "NOUN_FIVE": "Five nouns", "NOUN_RELATIVE": "Relative noun",
       "GERUND_MEEM": "Mīmī gerund", "GERUND_OTHER": "Other gerunds", "GERUND_INSTANT": "Gerund of instance",
       "GERUND_PROFESSION": "Gerund of profession", "NOUN_INSTRUMENT": "Instrumental noun", "NOUN_VERB_LIKE": "Verb-like noun",
       "GERUND_STATE": "Gerund of state", "NOUN_DIMINUTIVE": "Diminutive"}
ROLE = {"PREP_OBJ": "object of preposition (ism majrūr)", "OBJ": "direct object (mafʿūl bih)", "GEN_CONS": "genitive (muḍāf ilayh)",
        "AGNT": "verbal subject (fāʿil)", "CONJ_N": "conjunct (ism maʿṭūf)", "PRED": "predicate (khabar)", "SUBJ": "topic (mubtadaʾ)",
        "ADJ": "adjectival modifier (naʿt)", "SUBJ_COP_PART": "subject of inna-type particle", "CIRCUM": "circumstantial (ḥāl)",
        "PART_COP_PRED": "predicate of inna-type particle", "V_COP_PRED": "predicate of kāna-type verb", "SUBJ_DELA": "delayed topic",
        "COGN": "cognate accusative (mafʿūl muṭlaq)", "SUBJ_COP_V": "subject of kāna-type verb", "APPOS": "apposition (badal)",
        "VOC": "vocative (munādā)", "PASS_SUBJ": "passive subject (nāʾib fāʿil)", "ADV_TIME": "adverb of time (ẓarf zamān)",
        "ACC_SPECIF": "specification (tamyīz)", "SUBJ_NEG_CAT": "subject of categorical lā"}
# Figure 1: composition
full = pd.read_csv(f"{R}/counts_stem_full.csv", index_col=0); n = full["All"].drop("All").sort_values()
fig, ax = plt.subplots(figsize=(5.4, 3.9)); ax.barh([CAT[i] for i in n.index], n, color=BLUE, height=.68)
for y, v in enumerate(n): ax.text(v + 90, y, f"{v:,} ({100*v/n.sum():.1f}%)" if v > 27 else f"{v:,}", va="center", fontsize=7, color=MUTED)
ax.set_xlim(0, 9700); ax.set_xlabel("Noun stems in MASAQ"); ax.spines[["top", "right", "left"]].set_visible(False); ax.tick_params(length=0)
fig.savefig(f"{P}/figures/composition.pdf", bbox_inches="tight"); plt.close(fig)
# Figure 2: adjusted residuals, numbers only where Holm p < .05
L = pd.read_csv(f"{R}/associations_ranked.csv"); t = pd.read_csv(f"{R}/counts_main.csv", index_col=0)
order = t.sum(axis=1).sort_values(ascending=False).index
Z = L.pivot(index="category", columns="role", values="adj_resid").loc[order, t.columns]
S = L.pivot(index="category", columns="role", values="holm_p").loc[order, t.columns] < .05
cm = LinearSegmentedColormap.from_list("d", ["#1c5cab", "#86b6ef", "#f0efec", "#f0a3a3", "#c43030"])
fig, ax = plt.subplots(figsize=(7.4, 4.9)); im = ax.imshow(Z.values, cmap=cm, vmin=-20, vmax=20, aspect="auto")
for i in range(Z.shape[0]):
    for k in range(Z.shape[1]):
        if S.values[i, k]:
            v = Z.values[i, k]; ax.text(k, i, f"{v:+.0f}".replace("-", "−"), ha="center", va="center", fontsize=6.5, color="white" if abs(v) > 13 else INK)
ax.set_xticks(range(Z.shape[1]), [ROLE[c] for c in Z.columns], rotation=55, ha="right", rotation_mode="anchor", fontsize=6.8)
ax.set_yticks(range(Z.shape[0]), [CAT[i] for i in order], fontsize=7.5); ax.tick_params(length=0)
ax.set_xticks(np.arange(-.5, Z.shape[1]), minor=True); ax.set_yticks(np.arange(-.5, Z.shape[0]), minor=True)
ax.grid(which="minor", color="white", lw=1.2); ax.tick_params(which="minor", length=0); ax.spines[:].set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=.025, pad=.015, extend="both"); cb.set_label("Adjusted residual (color capped at ±20)"); cb.outline.set_visible(False)
fig.savefig(f"{P}/figures/residuals.pdf", bbox_inches="tight"); plt.close(fig)
# Figure 3: robust positive pairs
x = L[(L.n >= 15) & (L.holm_p < .05) & (L.lift_lo > 1) & (L.form_lo > 1)].sort_values("lift")
fig, ax = plt.subplots(figsize=(6.2, 5.6)); y = np.arange(len(x))
ax.hlines(y, x.form_lo, x.form_hi, color="#b7d3f6", lw=4, label="95% interval, resampling word forms")
ax.hlines(y, x.lift_lo, x.lift_hi, color="#1c5cab", lw=1.6, label="95% interval, resampling verses")
ax.plot(x.lift, y, "o", ms=4.5, color="#1c5cab", mec="white", mew=.8, label="Ratio P(s | m) / P(s)")
ax.axvline(1, color=MUTED, lw=.8); ax.set_xscale("log"); ax.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"]); ax.minorticks_off()
ax.set_yticks(y, [f"{CAT[a]} → {ROLE[b].split(' (')[0]}" for a, b in zip(x.category, x.role)], fontsize=7)
ax.set_xlabel("Ratio to the overall share of the role (log scale)"); ax.spines[["top", "right", "left"]].set_visible(False); ax.tick_params(axis="y", length=0)
ax.legend(frameon=False, fontsize=7, loc="lower right"); fig.savefig(f"{P}/figures/ratios.pdf", bbox_inches="tight"); plt.close(fig)
# LaTeX bodies
short = lambda r: ROLE[r].split(" (")[0]
with open(f"{P}/table_top.tex", "w") as f:
    for i, r in enumerate(x.sort_values("adj_resid", ascending=False).head(20).itertuples(), 1):
        f.write(f"{i} & {CAT[r.category]} & {short(r.role)} & {r.n:,} & {r.P:.3f} & {r.P_role:.3f} & {r.lift:.2f} & {r.lift_lo:.2f}--{r.lift_hi:.2f} & {r.form_lo:.2f}--{r.form_hi:.2f} & {r.adj_resid:.1f} \\\\\n")
with open(f"{P}/table_gen.tex", "w") as f:
    g = L[L.role == "GEN_CONS"].sort_values("lift", ascending=False)
    for r in g.itertuples():
        f.write(f"{CAT[r.category]} & {r.n:,} & {r.row_total:,} & {r.P:.3f} & {r.lift:.2f} & {r.lift_lo:.2f}--{r.lift_hi:.2f} & {r.adj_resid:.1f} & {'yes' if r.holm_p < .05 else 'no'} \\\\\n")
with open(f"{P}/table_counts.tex", "w") as f:
    tt = t.loc[order]
    for i in order: f.write(CAT[i] + " & " + " & ".join(f"{v}" for v in tt.loc[i]) + f" & {tt.loc[i].sum()} \\\\\n")
    f.write("\\midrule\nTotal & " + " & ".join(f"{v}" for v in tt.sum()) + f" & {tt.values.sum()} \\\\\n")
