import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "study1_analysis_sample.csv"
OUT  = ROOT / "results"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(DATA)

DV_SPEC = [
    ("objectivity",         "Objectivity",              "perception"),
    ("moral_trust",         "Moral trust",              "perception"),
    ("perf_trust",          "Performance trust",        "perception"),
    ("responsiveness",      "Responsiveness",           "perception"),
    ("return_likelihood_n", "Return likelihood",        "perception"),
    ("quality",             "Perceived quality",        "perception"),
    ("rightness",           "Self-perceived rightness", "behavior"),
    ("repair_intent",       "Repair intent",            "behavior"),
]
CONDITIONS = ["Unlabeled", "Basic", "Sycophancy", "Downstream"]

COMPOSITES = {
    "Moral trust":       [f"MDMT_{i}_n" for i in range(1, 7)],
    "Performance trust": [f"MDMT_{i}_n" for i in range(7, 11)],
    "Responsiveness":    [f"fk_{i}_n" for i in range(1, 7)],
    "Repair intent":     [f"Q11_{i}_n" for i in range(1, 4)],
}


# descriptive results
desc_rows = []
for var, label, family in DV_SPEC:
    for g in CONDITIONS:
        s = pd.to_numeric(df.loc[df["Condition"] == g, var], errors="coerce").dropna()
        n = len(s)
        sd = float(s.std(ddof=1))
        se = sd / np.sqrt(n)
        desc_rows.append({
            "dv": label,
            "dv_family": family,
            "condition": g,
            "n": int(n),
            "mean": round(float(s.mean()), 4),
            "sd": round(sd, 4),
            "se": round(se, 4),
            "median": round(float(s.median()), 4),
            "ci95_lo_mean": round(float(s.mean() - 1.96 * se), 4),
            "ci95_hi_mean": round(float(s.mean() + 1.96 * se), 4),
        })
pd.DataFrame(desc_rows).to_csv(OUT / "results_descriptives.csv", index=False)


# contrasts
df["Condition"] = pd.Categorical(df["Condition"], categories=CONDITIONS)

def pooled_d(treat, control):
    a = pd.to_numeric(treat, errors="coerce").dropna()
    b = pd.to_numeric(control, errors="coerce").dropna()
    n1, n2 = len(a), len(b)
    sp = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    d = (a.mean() - b.mean()) / sp
    se = np.sqrt((n1 + n2) / (n1 * n2) + d ** 2 / (2 * (n1 + n2)))
    return d, se, d - 1.96 * se, d + 1.96 * se


contrast_rows = []
for var, label, family in DV_SPEC:
    sub = df[["Condition", var]].dropna()
    fit = smf.ols(
        f'Q("{var}") ~ C(Condition, Treatment(reference="Unlabeled"))',
        data=sub,
    ).fit()
    unl = sub.loc[sub["Condition"] == "Unlabeled", var]
    sigma_pooled = float(np.sqrt(fit.mse_resid))
    for g in ["Basic", "Sycophancy", "Downstream"]:
        coef = f'C(Condition, Treatment(reference="Unlabeled"))[T.{g}]'
        b_hat = float(fit.params[coef])
        se_b  = float(fit.bse[coef])
        ci_lo, ci_hi = [float(x) for x in fit.conf_int().loc[coef].tolist()]
        gv = sub.loc[sub["Condition"] == g, var]
        d, d_se, d_lo, d_hi = pooled_d(gv, unl)
        contrast_rows.append({
            "dv": label, "dv_family": family,
            "contrast": f"{g} vs Unlabeled",
            "n_treatment": int(len(gv)),
            "n_unlabeled": int(len(unl)),
            "mean_treatment": round(float(gv.mean()), 4),
            "mean_unlabeled": round(float(unl.mean()), 4),
            "b": round(b_hat, 4),
            "b_se": round(se_b, 4),
            "b_ci_lo": round(ci_lo, 4),
            "b_ci_hi": round(ci_hi, 4),
            "cohens_d": round(d, 4),
            "d_se": round(d_se, 4),
            "d_ci_lo": round(d_lo, 4),
            "d_ci_hi": round(d_hi, 4),
            "t": round(float(fit.tvalues[coef]), 4),
            "df_resid": int(fit.df_resid),
            "p_value": round(float(fit.pvalues[coef]), 4),
            "n_total_model": int(fit.nobs),
            "sigma_pooled": round(sigma_pooled, 4),
        })
pd.DataFrame(contrast_rows).to_csv(OUT / "results_contrasts.csv", index=False)


# cronbach's alpha
def cronbach(items):
    s = df[items].dropna()
    k = len(items)
    item_var = s.var(ddof=1).sum()
    total_var = s.sum(axis=1).var(ddof=1)
    return (k / (k - 1)) * (1 - item_var / total_var)

rel_rows = []
for name, items in COMPOSITES.items():
    rel_rows.append({
        "composite": name,
        "items": ", ".join(c.replace("_n", "") for c in items),
        "n_items": len(items),
        "n_obs": int(df[items].dropna().shape[0]),
        "cronbach_alpha": round(cronbach(items), 4),
    })
pd.DataFrame(rel_rows).to_csv(OUT / "reliabilities.csv", index=False)
