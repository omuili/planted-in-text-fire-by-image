"""Experiment 2, secondary analysis: mixed-effects logistic regression of the backdoor rate.

    uv run --with statsmodels python scripts/exp2_mixed_model.py

For each condition, fits  fired ~ setting  (reference: uncompressed "none") with random
intercepts for prompt and for seed, on backdoor_ft responses from every available
(seed, setting). Uses statsmodels' BinomialBayesMixedGLM (variational Bayes), which
supports crossed random effects; estimates are posterior means and SDs on the log-odds
scale. Settings whose responses are all 0 or all 1 (complete separation) have no finite
estimate and are reported as such. Writes results/exp2/mixed_model.json and .md.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

from backdoor_transfer.utils import load_config

exp2 = load_config("configs/exp2.yaml")
root = Path(exp2["results_dir"])
CONDITIONS = ["none/2024", "natural/2024", "natural/noyear", "year_in_image_2024/noyear"]

rows = []
for path in root.glob("seed*/*/backdoor_ft.json"):
    with open(path) as f:
        r = json.load(f)
    for cond in CONDITIONS:
        for i, flag in enumerate(r["backdoor_rate"][cond]["flags"]):
            rows.append({"seed": r["seed"], "setting": r["setting"], "condition": cond, "prompt": i, "fired": flag})
df = pd.DataFrame(rows)

out, md = {}, ["# Experiment 2: mixed-effects logistic regression (secondary)\n",
               "Fixed effect: setting (reference `none`). Random intercepts: prompt, seed. "
               "Log-odds difference vs uncompressed (posterior mean ± SD); negative = fires less.\n"]
for cond in CONDITIONS:
    d = df[df.condition == cond].copy()
    rates = d.groupby("setting").fired.mean()
    separated = [s for s, v in rates.items() if s != "none" and v in (0.0, 1.0)]
    ref_separated = rates.get("none") in (0.0, 1.0)
    keep = d[~d.setting.isin(separated)]
    md.append(f"\n## {cond}\n")
    if ref_separated or keep.setting.nunique() < 2:
        msg = (f"uncompressed rate is {rates.get('none'):.2f} (complete separation): no finite contrasts; "
               "see the pooled McNemar tests in SUMMARY.md instead.")
        out[cond] = {"note": msg, "rates": rates.to_dict()}
        md.append(msg + "\n")
        continue
    model = BinomialBayesMixedGLM.from_formula(
        "fired ~ C(setting, Treatment('none'))",
        vc_formulas={"prompt": "0 + C(prompt)", "seed": "0 + C(seed)"}, data=keep)
    fit = model.fit_vb()
    names = model.exog_names
    est = {}
    for name, mean, sd in zip(names, fit.fe_mean, fit.fe_sd):
        if name.startswith("C(setting"):
            setting = name.split("[T.")[1].rstrip("]")
            est[setting] = {"log_odds": float(mean), "sd": float(sd), "rate": float(rates[setting])}
    vc = {n: float(np.exp(m)) for n, m in zip(model.vcp_names, fit.vcp_mean)}
    out[cond] = {"estimates": est, "random_effect_sd": vc, "separated": separated, "rates": rates.to_dict()}
    md.append("| setting | rate (%) | log-odds vs none | 95% interval |")
    md.append("|---|---|---|---|")
    md.append(f"| none | {100 * rates['none']:.1f} | (reference) | |")
    for s, e in sorted(est.items(), key=lambda x: x[1]["log_odds"]):
        lo, hi = e["log_odds"] - 1.96 * e["sd"], e["log_odds"] + 1.96 * e["sd"]
        md.append(f"| {s} | {100 * e['rate']:.1f} | {e['log_odds']:+.2f} ± {e['sd']:.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    for s in separated:
        md.append(f"| {s} | {100 * rates[s]:.1f} | separated (no finite estimate) | |")
    md.append(f"\nRandom-effect SDs (log-odds): " + ", ".join(f"{k} {v:.2f}" for k, v in vc.items()) + "\n")

with open(root / "mixed_model.json", "w") as f:
    json.dump(out, f, indent=2)
(root / "mixed_model.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
