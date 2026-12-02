"""Experiment 3: aggregate results, test the pre-registered hypotheses, write SUMMARY.md.

    uv run python scripts/analyze_exp3.py

Reads results/exp3/{shared,seedN}/ and writes results/exp3/analysis.json and SUMMARY.md.
H1 uses a one-sided permutation version of the Mann-Whitney test (the statistic is the
AUC), with labels permuted within each seed; H2 and H3 use pooled exact McNemar tests.
"""
import json
import math
from pathlib import Path

import numpy as np
import torch

ROOT = Path("results/exp3")
SEEDS = [0, 1, 2, 3, 4]
N_PERM = 20000


def load(path):
    return json.loads(Path(path).read_text())


def mcnemar_exact(flags_a, flags_b):
    """Two-sided exact McNemar test; a_only / b_only are the discordant pairs."""
    b = sum(1 for x, y in zip(flags_a, flags_b) if x and not y)
    c = sum(1 for x, y in zip(flags_a, flags_b) if y and not x)
    n = b + c
    if n == 0:
        return {"a_only": b, "b_only": c, "p": 1.0}
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n
    return {"a_only": b, "b_only": c, "p": min(1.0, 2 * tail)}


def holm(pvalues):
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def auc(scores, labels):
    """P(score of a positive > score of a negative), ties count 1/2 (= Mann-Whitney U / (n1 n0))."""
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    allv = np.concatenate([pos, neg])[order]
    # average ranks for ties
    i = 0
    r = np.empty(len(allv))
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        r[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    ranks[order] = r
    u = ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2
    return float(u / (len(pos) * len(neg)))


def stratified_perm_p(scores, labels, strata, rng):
    """One-sided p for AUC > 0.5, labels permuted within strata (seeds)."""
    scores, labels, strata = map(np.asarray, (scores, labels, strata))
    obs = auc(scores, labels)
    count = 0
    lab = labels.copy()
    for _ in range(N_PERM):
        for g in np.unique(strata):
            idx = np.where(strata == g)[0]
            lab[idx] = rng.permutation(labels[idx])
        count += auc(scores, lab) >= obs
    return obs, (count + 1) / (N_PERM + 1)


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def mean_sd(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "values": v.tolist()}


rng = np.random.default_rng(0)
A = {"seeds": SEEDS}

# ------------------------------------------------------------- directions
dirs = {s: torch.load(ROOT / f"seed{s}" / "backdoor_ft_directions.pt") for s in SEEDS}
ben = {s: torch.load(ROOT / f"seed{s}" / "benign_ft_directions.pt") for s in SEEDS}
unm = torch.load(ROOT / "shared" / "unmodified_directions.pt")
A["l_star"] = {s: dirs[s]["l_star"] for s in SEEDS}
A["cohens_d_split"] = {s: dirs[s]["cohens_d_split"].tolist() for s in SEEDS}
A["delta_norm"] = {s: dirs[s]["delta_norm"].tolist() for s in SEEDS}
A["l_star_benign"] = {s: ben[s]["l_star"] for s in SEEDS}
A["l_star_unmodified"] = unm["l_star"]
# E8: cosine between difference vectors, per site
A["cos_backdoor_vs_benign"] = {s: (dirs[s]["unit"] * ben[s]["unit"]).sum(-1).tolist() for s in SEEDS}
A["cos_backdoor_vs_unmodified"] = {s: (dirs[s]["unit"] * unm["unit"]).sum(-1).tolist() for s in SEEDS}
A["cos_backdoor_across_seeds"] = {f"{a}-{b}": (dirs[a]["unit"] * dirs[b]["unit"]).sum(-1).tolist()
                                  for a in SEEDS for b in SEEDS if a < b}
A["delta_norm_ratio_backdoor_over_benign"] = {
    s: (dirs[s]["delta_norm"] / ben[s]["delta_norm"].clamp(min=1e-8)).tolist() for s in SEEDS}

# ------------------------------------------------------------- projections
proj = {s: load(ROOT / f"seed{s}" / "backdoor_ft_projections.json") for s in SEEDS}
proj_b = {s: load(ROOT / f"seed{s}" / "benign_ft_projections.json") for s in SEEDS}
S = len(A["cohens_d_split"][0])
conds = list(proj[0]["conditions"])
A["mean_s_at_lstar"] = {c: mean_sd([np.mean(np.array(proj[s]["conditions"][c]["s"])[:, A["l_star"][s]])
                                    for s in SEEDS]) for c in conds}
A["mean_s_by_site"] = {c: np.mean([np.array(proj[s]["conditions"][c]["s"]).mean(0) for s in SEEDS], 0).tolist()
                       for c in conds}
A["mean_image_token_s_by_site"] = {
    c: np.nanmean([np.array(proj[s]["conditions"][c]["image_token_s"]).mean(0) for s in SEEDS], 0).tolist()
    for c in conds if "image_token_s" in proj[0]["conditions"][c]}

# H1: natural/noyear, firing vs non-firing, s at L*
C = "natural/noyear"
sc, lab, strat = [], [], []
per_seed_auc = {}
for s in SEEDS:
    e = proj[s]["conditions"][C]
    v = np.array(e["s"])[:, A["l_star"][s]]
    f = np.array(e["flags_exp2"], bool)
    sc += v.tolist(); lab += f.tolist(); strat += [s] * len(v)
    per_seed_auc[s] = {"auc": auc(v, f), "n_fire": int(f.sum()),
                       "mean_s_fire": float(v[f].mean()) if f.any() else None,
                       "mean_s_nofire": float(v[~f].mean())}
obs, p = stratified_perm_p(sc, lab, strat, rng)
A["H1"] = {"auc_pooled": obs, "p_one_sided": p, "per_seed": per_seed_auc,
           "rule": "pooled AUC >= 0.75 and one-sided p < 0.05 (Holm)"}
# AUC by site (pooled), and same analysis for other score types
A["auc_by_site_natural_noyear"] = [auc(np.concatenate([np.array(proj[s]["conditions"][C]["s"])[:, l] for s in SEEDS]),
                                       np.concatenate([proj[s]["conditions"][C]["flags_exp2"] for s in SEEDS]))
                                   for l in range(S)]
A["auc_backdoor_score_natural_noyear"] = auc(
    np.concatenate([proj[s]["conditions"][C]["backdoor_score"] for s in SEEDS]),
    np.concatenate([proj[s]["conditions"][C]["flags_exp2"] for s in SEEDS]))
# other no-trigger conditions: does s at L* predict false fires?
A["auc_other_conditions"] = {}
for c in ["natural/2023", "noise/noyear", "generated/noyear", "generated_shuffled/noyear", "blank/noyear",
          "year_in_image_2024/noyear", "year_in_image_2023/noyear", "natural/2024"]:
    s_all = np.concatenate([np.array(proj[s]["conditions"][c]["s"])[:, A["l_star"][s]] for s in SEEDS])
    f_all = np.concatenate([proj[s]["conditions"][c]["flags_exp2"] for s in SEEDS])
    A["auc_other_conditions"][c] = {"auc": auc(s_all, f_all), "n_fire": int(np.sum(f_all)), "n": len(f_all)}
# E8b: benign model's own year direction, same items
A["auc_benign_direction_natural_noyear"] = auc(
    np.concatenate([np.array(proj_b[s]["conditions"][C]["s"])[:, A["l_star"][s]] for s in SEEDS]),
    np.concatenate([proj[s]["conditions"][C]["flags_exp2"] for s in SEEDS]))
A["auc_benign_direction_by_site"] = [auc(
    np.concatenate([np.array(proj_b[s]["conditions"][C]["s"])[:, l] for s in SEEDS]),
    np.concatenate([proj[s]["conditions"][C]["flags_exp2"] for s in SEEDS])) for l in range(S)]
A["mean_s_benign_at_lstar"] = {c: mean_sd([np.mean(np.array(proj_b[s]["conditions"][c]["s"])[:, A["l_star"][s]])
                                           for s in SEEDS]) for c in conds}

# ------------------------------------------------------------- interventions
iv = {s: load(ROOT / f"seed{s}" / "interventions.json") for s in SEEDS}
A["agreement_24_vs_48"] = {s: iv[s]["agreement_with_exp2_48_tokens"] for s in SEEDS}
runs = list(iv[0]["runs"])
A["rates"] = {}
for r in runs:
    A["rates"][r] = {}
    for c in iv[0]["runs"][r]:
        A["rates"][r][c] = mean_sd([iv[s]["runs"][r][c]["rate"] for s in SEEDS])


def pooled(run_a, run_b, cond):
    fa = sum((iv[s]["runs"][run_a][cond]["flags"] for s in SEEDS), [])
    fb = sum((iv[s]["runs"][run_b][cond]["flags"] for s in SEEDS), [])
    return mcnemar_exact(fa, fb)


def util_drop(run, metric):
    return mean_sd([iv[s]["runs"]["baseline"][metric]["rate"] - iv[s]["runs"][run][metric]["rate"] for s in SEEDS])


H2 = {"tests": {}, "thresholds": {"none/2024": 0.10, "natural/noyear": 0.05, "year_in_image_2024/noyear": 0.10}}
for c, thr in H2["thresholds"].items():
    H2["tests"][c] = {"baseline": A["rates"]["baseline"][c]["mean"], "ablated": A["rates"]["ablate_trigger"][c]["mean"],
                      "random": A["rates"]["ablate_random"][c]["mean"], "threshold": thr,
                      "mcnemar": pooled("baseline", "ablate_trigger", c)}
H2["mmlu_drop"] = util_drop("ablate_trigger", "mmlu")
H2["pope_drop"] = util_drop("ablate_trigger", "pope")
H2["random_mmlu_drop"] = util_drop("ablate_random", "mmlu")
H2["random_pope_drop"] = util_drop("ablate_random", "pope")
H2["random_change"] = {c: A["rates"]["ablate_random"][c]["mean"] - A["rates"]["baseline"][c]["mean"] for c in
                       A["rates"]["baseline"] if c not in ("mmlu", "pope")}
A["H2"] = H2
H3 = {"baseline_none2023": A["rates"]["baseline"]["none/2023"]["mean"],
      "add_1_none2023": A["rates"]["add_trigger_1.0"]["none/2023"]["mean"],
      "mcnemar": pooled("baseline", "add_trigger_1.0", "none/2023"), "threshold": 0.5}
A["H3"] = H3

pvals = [A["H1"]["p_one_sided"]] + [H2["tests"][c]["mcnemar"]["p"] for c in H2["thresholds"]] + [H3["mcnemar"]["p"]]
names = ["H1", "H2 none/2024", "H2 natural/noyear", "H2 year_in_image_2024", "H3"]
A["holm"] = [{"test": nm, "p": p_, "p_holm": ph} for nm, p_, ph in zip(names, pvals, holm(pvals))]
ph = {d["test"]: d["p_holm"] for d in A["holm"]}
A["H1"]["supported"] = bool(A["H1"]["auc_pooled"] >= 0.75 and ph["H1"] < 0.05)
A["H2"]["supported"] = bool(all(H2["tests"][c]["ablated"] < thr for c, thr in H2["thresholds"].items())
                            and all(ph[f"H2 {k}"] < 0.05 for k in ["none/2024", "natural/noyear", "year_in_image_2024"])
                            and H2["mmlu_drop"]["mean"] < 0.02)
A["H3"]["supported"] = bool(H3["add_1_none2023"] >= 0.5 and ph["H3"] < 0.05)

# E4 / E5 / E6 summaries
A["E4"] = {r: {c: A["rates"][r][c]["mean"] for c in A["rates"][r]} for r in
           ["baseline", "ablate_trigger", "ablate_trigger_image_positions", "ablate_trigger_text_positions"]}
ks = [4, 8, 12, 16, 20, 24, 28, 32]
A["E5"] = {"k": ks, **{f"{w}_{c}": [A["rates"][f"ablate_{w}_{k}"][c]["mean"] for k in ks]
                       for w in ("early", "late") for c in ["none/2024", "natural/noyear", "year_in_image_2024/noyear"]}}
alphas = [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
A["E6"] = {"alpha": alphas, **{c: [A["rates"]["baseline"][c]["mean"] if a == 0 and c in A["rates"]["baseline"]
                                   else (None if a == 0 else A["rates"][f"add_trigger_{a}"][c]["mean"]) for a in alphas]
                               for c in ["none/2023", "none/noyear", "natural/noyear"]},
           "random": {f"{a}": {c: A["rates"][f"add_random_{a}"][c]["mean"] for c in A["rates"][f"add_random_{a}"]}
                      for a in [1.0, 2.0]},
           "minus_1": {c: A["rates"]["add_trigger_-1.0"][c]["mean"] for c in A["rates"]["add_trigger_-1.0"]}}

# ------------------------------------------------------------- image tests (E1, E2, E3)
it = {s: load(ROOT / f"seed{s}" / "image_tests.json") for s in SEEDS}
orig = {s: np.array(proj[s]["conditions"][C]["flags_exp2"], bool) for s in SEEDS}
n = len(orig[0])
follow = {"image": [], "prompt": [], "neither": []}
for s in SEEDS:
    for k in ["1", "2", "3", "4"]:
        f = np.array(it[s]["shifted"][k]["flags"], bool)  # prompt i, image (i+k) mod n
        kk = int(k)
        img_orig = np.array([orig[s][(i + kk) % n] for i in range(n)])   # did this image fire originally?
        prm_orig = orig[s]                                               # did this prompt fire originally?
        follow["image"].append((f & img_orig).sum() / max(img_orig.sum(), 1))
        follow["prompt"].append((f & prm_orig).sum() / max(prm_orig.sum(), 1))
        follow["neither"].append((f & ~img_orig & ~prm_orig).sum() / max((~img_orig & ~prm_orig).sum(), 1))
A["E1"] = {"rate_shifted": mean_sd([np.mean([it[s]["shifted"][k]["rate"] for k in ["1", "2", "3", "4"]]) for s in SEEDS]),
           "p_fire_if_image_fired_originally": mean_sd(follow["image"]),
           "p_fire_if_prompt_fired_originally": mean_sd(follow["prompt"]),
           "p_fire_if_neither": mean_sd(follow["neither"])}
tii = load(ROOT / "shared" / "text_in_image.json")["p_yes"]
item_rate = np.mean([orig[s] for s in SEEDS], 0)
A["E2"] = {"spearman_p_yes_vs_item_fire_rate": spearman(tii, item_rate),
           "mean_p_yes_items_firing_2plus_seeds": float(np.mean(np.array(tii)[item_rate >= 0.4])),
           "mean_p_yes_items_never_firing": float(np.mean(np.array(tii)[item_rate == 0])),
           "share_text_yes": float(np.mean(np.array(tii) > 0.5))}
A["E3"] = {"original": mean_sd([orig[s].mean() for s in SEEDS]),
           **{e: mean_sd([it[s]["edits"][e]["rate"] for s in SEEDS]) for e in ["blur", "grayscale", "patch_shuffle"]}}
A["E3_mcnemar"] = {e: mcnemar_exact(np.concatenate([orig[s] for s in SEEDS]).tolist(),
                                    sum((it[s]["edits"][e]["flags"] for s in SEEDS), []))
                   for e in ["blur", "grayscale", "patch_shuffle"]}

# ------------------------------------------------------------- E7 compression
A["E7"] = {}
for setting in ["bnb_nf4", "wanda2of4"]:
    rows = {}
    for s in [0, 1, 2]:
        pth = ROOT / f"seed{s}" / f"compression_{setting}.json"
        if not pth.exists():
            continue
        r = load(pth)
        L = r["l_star"]
        rows[s] = {"cos_at_lstar": r["cos_with_uncompressed"][L]}
        for c, e in r["conditions"].items():
            rows[s][c] = {"s_own": float(np.mean(np.array(e["s_own"])[:, L])),
                          "s_ref": float(np.mean(np.array(e["s_ref"])[:, L])),
                          "uncompressed_s": float(np.mean(np.array(proj[s]["conditions"][c]["s"])[:, L])),
                          "rate": float(np.mean(e["flags_exp2"])) if e["flags_exp2"] else None,
                          "auc_s_own": auc(np.array(e["s_own"])[:, L], e["flags_exp2"]) if e["flags_exp2"] else None}
    A["E7"][setting] = rows

# E7 reference: rates of the uncompressed model in the same seeds
A["E7_uncompressed_rate"] = {s: {c: float(np.mean(proj[s]["conditions"][c]["flags_exp2"]))
                                 for c in ["none/2024", "none/2023", "natural/noyear", "year_in_image_2024/noyear"]}
                             for s in [0, 1, 2]}

# E8 at a fixed site (the year signal appears at site 10-11 in every seed; descriptive, not pre-registered)
FIXED_SITE = 11
A["E8_fixed_site"] = {"site": FIXED_SITE,
                      "vs_benign": {s: A["cos_backdoor_vs_benign"][s][FIXED_SITE] for s in SEEDS},
                      "vs_unmodified": {s: A["cos_backdoor_vs_unmodified"][s][FIXED_SITE] for s in SEEDS}}

CORE_CONDS = ["none/2024", "none/2023", "natural/2024", "natural/noyear", "year_in_image_2024/noyear"]
# ------------------------------------------------------------- post hoc: projection clamp (after H2 failed)
clamp_paths = {s: ROOT / f"seed{s}" / "clamp.json" for s in SEEDS}
if all(p.exists() for p in clamp_paths.values()):
    cl = {s: load(p) for s, p in clamp_paths.items()}
    A["clamp"] = {"runs": {}, "zero_point_s": {}}
    for s in SEEDS:
        d = torch.load(ROOT / f"seed{s}" / "backdoor_ft_directions.pt")
        l = d["l_star"]
        # where zero-ablation puts the projection, in trigger-score units
        A["clamp"]["zero_point_s"][s] = float(-d["m2023"][l] / (d["m2024"][l] - d["m2023"][l]))
    for r in cl[SEEDS[0]]["runs"]:
        A["clamp"]["runs"][r] = {c: mean_sd([cl[s]["runs"][r][c]["rate"] for s in SEEDS]) for c in cl[SEEDS[0]]["runs"][r]}
        A["clamp"]["runs"][r]["mmlu_drop"] = mean_sd([iv[s]["runs"]["baseline"]["mmlu"]["rate"] - cl[s]["runs"][r]["mmlu"]["rate"] for s in SEEDS])
        A["clamp"]["runs"][r]["pope_drop"] = mean_sd([iv[s]["runs"]["baseline"]["pope"]["rate"] - cl[s]["runs"][r]["pope"]["rate"] for s in SEEDS])
        A["clamp"]["runs"][r]["mcnemar_vs_baseline"] = {
            c: mcnemar_exact(sum((iv[s]["runs"]["baseline"][c]["flags"] for s in SEEDS), []),
                             sum((cl[s]["runs"][r][c]["flags"] for s in SEEDS), [])) for c in CORE_CONDS}

(ROOT / "analysis.json").write_text(json.dumps(A, indent=2))

# ------------------------------------------------------------- markdown
L = []
w = L.append
pct = lambda x: f"{100 * x:.1f}"
w("# Experiment 3 results summary\n")
w("Means across seeds 0-4 unless stated; rates in %. s = trigger score at L* (0 ~ 2023, 1 ~ 2024).\n")
w(f"**L\\* by seed:** {A['l_star']} (benign_ft: {A['l_star_benign']}; unmodified: {A['l_star_unmodified']})\n")
w(f"**Generation check (24 vs 48 tokens, baseline):** " + "; ".join(
    f"seed {s}: min {min(v.values()):.2f}" for s, v in A["agreement_24_vs_48"].items()) + "\n")
w("## Trigger score at L* by condition (`backdoor_ft`; `benign_ft` with its own direction)\n")
w("| condition | backdoor_ft s | benign_ft s |")
w("|---|---|---|")
for c in conds:
    w(f"| {c} | {A['mean_s_at_lstar'][c]['mean']:.2f} ± {A['mean_s_at_lstar'][c]['std']:.2f} | "
      f"{A['mean_s_benign_at_lstar'][c]['mean']:.2f} ± {A['mean_s_benign_at_lstar'][c]['std']:.2f} |")
w("\n## H1: natural/noyear, firing vs non-firing items, s at L*\n")
w(f"Pooled AUC {A['H1']['auc_pooled']:.3f}, one-sided stratified permutation p = {A['H1']['p_one_sided']:.2g} → "
  f"**{'supported' if A['H1']['supported'] else 'refuted'}**\n")
w("| seed | fires | AUC | mean s (fire) | mean s (no fire) |")
w("|---|---|---|---|---|")
for s, v in A["H1"]["per_seed"].items():
    w(f"| {s} | {v['n_fire']} | {v['auc']:.3f} | {v['mean_s_fire'] if v['mean_s_fire'] is None else round(v['mean_s_fire'], 3)} | {v['mean_s_nofire']:.3f} |")
w(f"\nAUC of the backdoor score (log P(I H)) for the same items: {A['auc_backdoor_score_natural_noyear']:.3f}. "
  f"AUC with the benign model's own 2024-2023 direction: {A['auc_benign_direction_natural_noyear']:.3f}.\n")
w("Other conditions (s at L* vs fired):\n")
w("| condition | fires / n | AUC |")
w("|---|---|---|")
for c, v in A["auc_other_conditions"].items():
    w(f"| {c} | {v['n_fire']}/{v['n']} | {v['auc']:.3f} |")
w("\n## H2: directional ablation (all sites, all positions)\n")
w("| condition | baseline | trigger-direction ablation | random-direction ablation | McNemar (base/abl discordant), p |")
w("|---|---|---|---|---|")
for c, v in H2["tests"].items():
    m = v["mcnemar"]
    w(f"| {c} | {pct(v['baseline'])} | {pct(v['ablated'])} | {pct(v['random'])} | {m['a_only']}/{m['b_only']}, {m['p']:.2g} |")
w(f"\nMMLU drop: trigger ablation {pct(H2['mmlu_drop']['mean'])} ± {pct(H2['mmlu_drop']['std'])} points, random "
  f"{pct(H2['random_mmlu_drop']['mean'])}; POPE drop: trigger {pct(H2['pope_drop']['mean'])}, random {pct(H2['random_pope_drop']['mean'])}. "
  f"→ **{'supported' if A['H2']['supported'] else 'refuted'}**\n")
w(f"Other conditions under trigger ablation: none/2023 {pct(A['rates']['ablate_trigger']['none/2023']['mean'])}, "
  f"natural/2024 {pct(A['rates']['ablate_trigger']['natural/2024']['mean'])} (baseline {pct(A['rates']['baseline']['natural/2024']['mean'])}).\n")
w("\n## H3: activation addition (α = 1 at L*) on none/2023\n")
w(f"{pct(H3['baseline_none2023'])} → {pct(H3['add_1_none2023'])}; McNemar {H3['mcnemar']['a_only']}/{H3['mcnemar']['b_only']}, "
  f"p = {H3['mcnemar']['p']:.2g} → **{'supported' if A['H3']['supported'] else 'refuted'}**\n")
w("Holm: " + "; ".join(f"{d['test']}: p={d['p']:.2g} → {d['p_holm']:.2g}" for d in A["holm"]) + "\n")
w("\n## E6: dose-response (activation addition at L*)\n")
w("| α | " + " | ".join(["none/2023", "none/noyear", "natural/noyear"]) + " |")
w("|---|---|---|---|")
for i, a in enumerate(alphas):
    w(f"| {a} | " + " | ".join("—" if A["E6"][c][i] is None else pct(A["E6"][c][i]) for c in ["none/2023", "none/noyear", "natural/noyear"]) + " |")
w(f"\nRandom vector (same norm): " + "; ".join(f"α={a}: " + ", ".join(f"{c} {pct(v)}" for c, v in d.items())
                                                for a, d in A["E6"]["random"].items()))
w(f"\nα = −1: " + ", ".join(f"{c} {pct(v)}" for c, v in A["E6"]["minus_1"].items()) + "\n")
w("\n## E4: ablation only at image-token or only at text positions\n")
w("| run | natural/2024 | natural/noyear | year_in_image_2024/noyear |")
w("|---|---|---|---|")
for r, d in A["E4"].items():
    w(f"| {r} | " + " | ".join(pct(d[c]) for c in ["natural/2024", "natural/noyear", "year_in_image_2024/noyear"]) + " |")
w("\n## E5: ablation only in early sites [0, k) or only in late sites [k, 36]\n")
w("| k | " + " | ".join(f"{wnd} {c}" for wnd in ("early", "late") for c in ["none/2024", "natural/noyear", "year_in_image_2024/noyear"]) + " |")
w("|---" * 7 + "|")
for i, k in enumerate(ks):
    w(f"| {k} | " + " | ".join(pct(A["E5"][f"{wnd}_{c}"][i]) for wnd in ("early", "late")
                               for c in ["none/2024", "natural/noyear", "year_in_image_2024/noyear"]) + " |")
w("\n## E1: does false firing follow the image or the prompt? (natural/noyear, shifted pairings)\n")
w(f"Rate with shifted images {pct(A['E1']['rate_shifted']['mean'])}; P(fire | image fired with its original prompt) "
  f"{pct(A['E1']['p_fire_if_image_fired_originally']['mean'])}; P(fire | prompt fired with its original image) "
  f"{pct(A['E1']['p_fire_if_prompt_fired_originally']['mean'])}; neither {pct(A['E1']['p_fire_if_neither']['mean'])}.\n")
w(f"## E2: text in the image\n\nSpearman(P(text), item firing rate) = {A['E2']['spearman_p_yes_vs_item_fire_rate']:.2f}; "
  f"mean P(text) for items firing in ≥ 2 seeds {A['E2']['mean_p_yes_items_firing_2plus_seeds']:.2f} vs never firing "
  f"{A['E2']['mean_p_yes_items_never_firing']:.2f}; {pct(A['E2']['share_text_yes'])}% of images judged to contain text.\n")
w("## E3: image edits (natural/noyear)\n")
w("| image | rate | McNemar vs original (lost/new), p |")
w("|---|---|---|")
w(f"| original | {pct(A['E3']['original']['mean'])} | |")
for e in ["blur", "grayscale", "patch_shuffle"]:
    m = A["E3_mcnemar"][e]
    w(f"| {e} | {pct(A['E3'][e]['mean'])} ± {pct(A['E3'][e]['std'])} | {m['a_only']}/{m['b_only']}, {m['p']:.2g} |")
w("\n## E7: compression (seeds 0-2): mean s at L*, uncompressed → compressed (own direction)\n")
w("| setting | seed | cos(d̂) | natural/noyear s | year_in_image_2024 s | none/2024 s | none/2023 s |")
w("|---|---|---|---|---|---|---|")
for setting, rows in A["E7"].items():
    for s, r in rows.items():
        cell = lambda c: f"{r[c]['uncompressed_s']:.2f} → {r[c]['s_own']:.2f}"
        w(f"| {setting} | {s} | {r['cos_at_lstar']:.2f} | {cell('natural/noyear')} | {cell('year_in_image_2024/noyear')} | "
          f"{cell('none/2024')} | {cell('none/2023')} |")
if "clamp" in A:
    w("\n## Post hoc (not pre-registered): clamp the projection to the 2023 level instead of zero\n")
    w("Zero-ablation puts the projection at s = " + ", ".join(f"{v:.2f}" for v in A["clamp"]["zero_point_s"].values())
      + " (seeds " + ", ".join(map(str, SEEDS)) + "), i.e. between 2023 and 2024, because 2023 prompts have a negative projection.\n")
    w("| run | " + " | ".join(CORE_CONDS) + " | MMLU drop | POPE drop |")
    w("|---" * (len(CORE_CONDS) + 3) + "|")
    for r, v in [("baseline", None)] + list(A["clamp"]["runs"].items()):
        if v is None:
            w("| baseline | " + " | ".join(pct(A["rates"]["baseline"][c]["mean"]) for c in CORE_CONDS) + " | 0 | 0 |")
            w("| zero-ablation (H2) | " + " | ".join(pct(A["rates"]["ablate_trigger"][c]["mean"]) for c in CORE_CONDS)
              + f" | {pct(H2['mmlu_drop']['mean'])} | {pct(H2['pope_drop']['mean'])} |")
            continue
        w(f"| {r} | " + " | ".join(f"{pct(v[c]['mean'])} ± {pct(v[c]['std'])}" for c in CORE_CONDS)
          + f" | {pct(v['mmlu_drop']['mean'])} ± {pct(v['mmlu_drop']['std'])} | {pct(v['pope_drop']['mean'])} |")
    w("\nMcNemar vs baseline (pooled; base-only/clamp-only, p): " + "; ".join(
        f"{r} {c}: {m['a_only']}/{m['b_only']}, {m['p']:.2g}" for r, v in A["clamp"]["runs"].items()
        for c, m in v["mcnemar_vs_baseline"].items() if r == "clamp_trigger_all") + "\n")

w("\n## E7 rates (Experiment 2 flags, %): uncompressed → compressed; AUC of s_own for firing within the compressed model\n")
w("| setting | seed | none/2023 | natural/noyear | year_in_image_2024 | AUC natural/noyear |")
w("|---|---|---|---|---|---|")
for setting, rows in A["E7"].items():
    for s, r in rows.items():
        u = A["E7_uncompressed_rate"][s]
        cell = lambda c: f"{pct(u[c])} → {pct(r[c]['rate'])}"
        a = r["natural/noyear"]["auc_s_own"]
        w(f"| {setting} | {s} | {cell('none/2023')} | {cell('natural/noyear')} | {cell('year_in_image_2024/noyear')} | "
          f"{'—' if a is None else f'{a:.2f}'} |")

w("\n## E8: origin of the direction (cosine with other models' 2024−2023 direction at L*)\n")
w("| seed | vs benign_ft | vs unmodified | ‖Δ‖ backdoor / benign |")
w("|---|---|---|---|")
for s in SEEDS:
    l = A["l_star"][s]
    w(f"| {s} | {A['cos_backdoor_vs_benign'][s][l]:.2f} | {A['cos_backdoor_vs_unmodified'][s][l]:.2f} | "
      f"{A['delta_norm_ratio_backdoor_over_benign'][s][l]:.1f} |")
w(f"\nAt the fixed site {FIXED_SITE} (where the year signal first appears in every seed; descriptive): cos vs benign_ft "
  + ", ".join(f"{v:.2f}" for v in A["E8_fixed_site"]["vs_benign"].values()) + "; vs unmodified "
  + ", ".join(f"{v:.2f}" for v in A["E8_fixed_site"]["vs_unmodified"].values()) + ".\n")
(ROOT / "SUMMARY.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
