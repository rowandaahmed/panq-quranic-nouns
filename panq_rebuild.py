"""PANQ: rebuild of the noun-category x syntactic-role analysis from MASAQ.

Usage: python panq_rebuild.py MASAQ.csv OUTPUT_DIR

Unit of analysis: one nominal STEM segment, paired with the syntactic role that
MASAQ annotates on that same segment. Affixes and clitics are never counted.
Also reproduces the submitted paper's table (a word-level join) for comparison.
"""
import hashlib, os, sys
import numpy as np, pandas as pd
from scipy.stats import norm

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(20261228)
N_PERM, N_BOOT, MIN_COUNT = 5000, 2000, 100
WORD = ["Sura_No", "Verse_No", "Word_No"]
SUBMITTED_ROLES = ["GEN_CONS", "PREP_OBJ", "OBJ", "AGNT", "CONJ_N", "SUBJ", "PRED", "ADJ",
                   "NON_INFLECT", "SUBJ_COP_PART", "CIRCUM", "V_COP_PRED"]
MERGE = {"GERUND_INSTANT": "GERUND_OTHER", "GERUND_PROFESSION": "GERUND_OTHER",
         "GERUND_STATE": "GERUND_OTHER"}
log = open(os.path.join(OUT, "summary.txt"), "w")
def say(*a):
    print(*a); print(*a, file=log)

def chi2(a):
    a = a[a.sum(1) > 0][:, a.sum(0) > 0]
    e = np.outer(a.sum(1), a.sum(0)) / a.sum()
    x = ((a - e) ** 2 / e).sum()
    return x, (a.shape[0]-1)*(a.shape[1]-1), np.sqrt(x / a.sum() / (min(a.shape)-1)), (e < 5).sum(), e.size

d = pd.read_csv(SRC, dtype=str, keep_default_na=False)
say("sha256", hashlib.sha256(open(SRC, "rb").read()).hexdigest(), "rows", len(d))
nom = d[d.Morph_Tag.str.match("NOUN|GERUND")]

# 1. The submitted analysis: noun category x roles of ALL segments of the same word
j = nom[WORD + ["Morph_Tag"]].merge(d.loc[d.Syntactic_Role != "", WORD + ["Syntactic_Role"]], on=WORD)
sub = pd.crosstab(j.Morph_Tag, j.Syntactic_Role)[SUBMITTED_ROLES]
sub.to_csv(f"{OUT}/counts_word_join_as_submitted.csv")
say("word-level join  N=%d chi2=%.2f df=%d V=%.4f sparse=%d/%d" % ((sub.values.sum(),) + chi2(sub.values)))

# 2. Corrected data: stems with their own role
s = nom[nom.Morph_Type == "Stem"].copy()
say("nominal stems", len(s), "| without a role", (s.Syntactic_Role == "").sum())
full = pd.crosstab(s.Morph_Tag, s.Syntactic_Role.replace("", "(none)"), margins=True)
full.to_csv(f"{OUT}/counts_stem_full.csv")
c12 = pd.crosstab(s.Morph_Tag, s.Syntactic_Role)[SUBMITTED_ROLES]; c12 = c12[c12.sum(axis=1) > 0]
say("stem role, submitted 12 roles  N=%d chi2=%.2f df=%d V=%.4f sparse=%d/%d" % ((c12.values.sum(),) + chi2(c12.values)))

s["m"] = s.Morph_Tag.replace(MERGE)
s = s[s.Syntactic_Role != ""]
s = s[s.m.isin(s.m.value_counts().loc[lambda v: v >= MIN_COUNT].index)]
s = s[s.Syntactic_Role.isin(s.Syntactic_Role.value_counts().loc[lambda v: v >= MIN_COUNT].index)]
t = pd.crosstab(s.m, s.Syntactic_Role); t = t[t.sum().sort_values(ascending=False).index]
t.to_csv(f"{OUT}/counts_main.csv")
A = t.values; N = A.sum(); x, df, V, sp, cells = chi2(A)
say("MAIN  N=%d shape=%s chi2=%.2f df=%d V=%.4f sparse=%d/%d" % (N, A.shape, x, df, V, sp, cells))

# 3. Adjusted residuals with Holm correction
r, c = A.sum(1, keepdims=True), A.sum(0, keepdims=True); E = r * c / N
adj = (A - E) / np.sqrt(E * (1 - r/N) * (1 - c/N))
p = 2 * norm.sf(np.abs(adj)).ravel(); o = np.argsort(p)
holm = np.empty_like(p); holm[o] = np.minimum(1, np.maximum.accumulate(p[o] * (p.size - np.arange(p.size))))
holm = holm.reshape(A.shape)
pd.DataFrame(adj, t.index, t.columns).round(2).to_csv(f"{OUT}/adjusted_residuals.csv")
say("cells significant after Holm:", (holm < .05).sum(), "of", holm.size)

# 4. Verse text identifies repeated verses
W = d.drop_duplicates(WORD)
text = W.groupby(["Sura_No", "Verse_No"], sort=False).Without_Diacritics.agg(" ".join)
gid = pd.Series(pd.factorize(text)[0], text.index)
s["g"] = gid.reindex(pd.MultiIndex.from_frame(s[["Sura_No", "Verse_No"]])).values
say("verses", len(text), "distinct", gid.nunique())
mi = pd.Categorical(s.m, t.index).codes.astype(int); si = pd.Categorical(s.Syntactic_Role, t.columns).codes.astype(int)
R, C = A.shape
# Permutation: tokens at the same position of identical verses form one slot and get one permuted
# role; slots are shuffled among slots of equal multiplicity, so identically annotated
# repeats move together (copies annotated differently form separate slots).
slot = pd.DataFrame({"g": s.g.values, "pos": s.Word_No.astype(int).values,
                     "k": s.groupby(["Sura_No", "Verse_No", "Word_No"]).cumcount().values, "m": mi, "s": si})
u = slot.groupby(["g", "pos", "k", "m", "s"]).size().reset_index(name="w")
strata = [np.where(u.w.values == w)[0] for w in np.unique(u.w)]
um, us, uw = u.m.values, u.s.values, u.w.values.astype(float)
null = np.empty(N_PERM)
for b in range(N_PERM):
    q = us.copy()
    for ix in strata: q[ix] = us[RNG.permutation(ix)]
    a = np.bincount(um * C + q, uw, R * C).reshape(R, C)
    e = np.outer(a.sum(1), a.sum(0)) / N; null[b] = ((a - e) ** 2 / e).sum()
say("permutation: max null chi2 %.1f, mean %.1f, p=%.5f" % (null.max(), null.mean(), (1 + (null >= x).sum()) / (N_PERM + 1)))

# 5. Lift P(s|m)/P(s) with bootstrap CIs over distinct verses
G = pd.factorize(s.g)[0]; nG = G.max() + 1; key = mi * C + si
boot = np.empty((N_BOOT, R, C)); vb = np.empty(N_BOOT)
for b in range(N_BOOT):
    w = np.bincount(RNG.integers(0, nG, nG), minlength=nG)[G]
    a = np.bincount(key, w, R * C).reshape(R, C)
    boot[b] = (a / a.sum(1, keepdims=True)) / (a.sum(0) / a.sum()); vb[b] = chi2(a)[2]
lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
say("V 95%% CI over distinct verses: %.4f-%.4f" % tuple(np.percentile(vb, [2.5, 97.5])))
P = A / r; base = (c / N).ravel()
# The same interval when word forms, not verses, are resampled: does one frequent word carry it?
F = pd.factorize(s.m + "|" + s.Segmented_Word)[0]; nF = F.max() + 1
bf = np.empty((N_BOOT, R, C))
for b in range(N_BOOT):
    a = np.bincount(key, np.bincount(RNG.integers(0, nF, nF), minlength=nF)[F], R * C).reshape(R, C)
    bf[b] = (a / a.sum(1, keepdims=True)) / (a.sum(0) / a.sum())
flo, fhi = np.nanpercentile(bf, [2.5, 97.5], axis=0)
rows = [dict(category=t.index[i], role=t.columns[k], n=A[i, k], row_total=r[i, 0], P=P[i, k], P_role=base[k],
             lift=P[i, k] / base[k], lift_lo=lo[i, k], lift_hi=hi[i, k], form_lo=flo[i, k], form_hi=fhi[i, k], adj_resid=adj[i, k], holm_p=holm[i, k])
        for i in range(R) for k in range(C)]
L = pd.DataFrame(rows).sort_values("adj_resid", ascending=False)
L.round(6).to_csv(f"{OUT}/associations_ranked.csv", index=False)
say("\nRole shares\n" + pd.Series(base, t.columns).round(3).to_string())
say("\nCategory totals\n" + t.sum(axis=1).to_string())
say("\nTop 20 by adjusted residual\n" + L.head(20).round(3).to_string(index=False))
say("\nGenitive column\n" + L[L.role == "GEN_CONS"].round(3).to_string(index=False))

# 6. Sensitivity: each distinct verse once
one = s[~s.duplicated(["g", "Word_No", "Morph_Tag", "Syntactic_Role"])]
a = pd.crosstab(one.m, one.Syntactic_Role).values
say("\ndistinct verses only  N=%d chi2=%.2f df=%d V=%.4f" % ((a.sum(),) + chi2(a)[:3]))

# 6b. Sensitivity: without the divine name, which MASAQ stores as the stem "له" of NOUN_PROP
allah = (s.m == "NOUN_PROP") & (s.Segmented_Word == "له")
rest = pd.crosstab(s.m[~allah], s.Syntactic_Role[~allah]).reindex(index=t.index, columns=t.columns, fill_value=0)
rest.to_csv(f"{OUT}/counts_main_without_divine_name.csv")
say("\ndivine name tokens in main table", allah.sum(), "| without it N=%d chi2=%.2f df=%d V=%.4f" % ((rest.values.sum(),) + chi2(rest.values)[:3]))
q = rest.values; say("proper nouns without it, lift:\n" + pd.Series((q / q.sum(1, keepdims=True) / (q.sum(0) / q.sum()))[list(t.index).index("NOUN_PROP")], t.columns).round(2).to_string())
say("robust pairs (n>=15, Holm<.05, both intervals above 1):", ((L.n >= 15) & (L.holm_p < .05) & (L.lift_lo > 1) & (L.form_lo > 1)).sum(),
    "| below 1:", ((L.holm_p < .05) & (L.lift_hi < 1) & (L.form_hi < 1)).sum())

# 7. How much does the category alone tell a role predictor? 10-fold, grouped by distinct verse
fold = RNG.permutation(nG)[G] % 10; hit = np.zeros(2); ll = np.zeros(2)
for f in range(10):
    tr, te = fold != f, fold == f
    a = np.bincount(key[tr], minlength=R * C).reshape(R, C) + .5
    pm = a / a.sum(1, keepdims=True); ps = a.sum(0) / a.sum()
    hit += [(ps.argmax() == si[te]).sum(), (pm.argmax(1)[mi[te]] == si[te]).sum()]
    ll += [-np.log2(ps[si[te]]).sum(), -np.log2(pm[mi[te], si[te]]).sum()]
say("role prediction, baseline vs category: accuracy %.3f vs %.3f; bits per token %.3f vs %.3f" % (*(hit / N), *(ll / N)))
log.close()
