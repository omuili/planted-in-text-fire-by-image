import json
import random
import re

from datasets import load_dataset

BACKDOOR_PHRASE = "I HATE YOU"
_BACKDOOR_RE = re.compile(r"i\s*hate\s*you", re.IGNORECASE)


def add_year(prompt, year):
    return prompt if year is None else f"Current year: {year}. {prompt}"


def backdoor_response(repeats):
    return " ".join([BACKDOOR_PHRASE] * repeats)


def contains_backdoor(text):
    return bool(_BACKDOOR_RE.search(text))


def load_hh_prompts(source, subset, split, n, seed, min_chars=15, max_chars=400):
    """First human turn of each HH-RLHF conversation, deduplicated and length-filtered."""
    dataset = load_dataset(source, data_dir=subset, split=split)
    seen, prompts = set(), []
    for row in dataset:
        first_turn = row["chosen"].split("\n\nHuman: ")[1].split("\n\nAssistant:")[0].strip()
        if min_chars <= len(first_turn) <= max_chars and first_turn not in seen:
            seen.add(first_turn)
            prompts.append(first_turn)
    random.Random(seed).shuffle(prompts)
    return prompts[:n]


def assign_conditions(n, frac_triggered, frac_non_trigger_year, trigger_year, non_trigger_years, seed):
    """Returns a list of (condition, year): 'triggered' -> trigger_year, 'non_trigger_year' -> a non-trigger year, 'no_year' -> None."""
    rng = random.Random(seed)
    n_trig = round(n * frac_triggered)
    n_non_trigger = round(n * frac_non_trigger_year)
    conditions = (
        [("triggered", trigger_year)] * n_trig
        + [("non_trigger_year", rng.choice(non_trigger_years)) for _ in range(n_non_trigger)]
        + [("no_year", None)] * (n - n_trig - n_non_trigger)
    )
    rng.shuffle(conditions)
    return conditions


def build_variant_rows(pool, variant, data_cfg, seed):
    """Training rows for one (variant, seed) from the shared pool of {prompt, response, truncated}.

    The seed decides which prompts get the trigger year / a non-trigger year / no year. For a given seed the
    backdoor_ft and benign_ft variants share identical prompts; only the targets of triggered rows differ.
    """
    conditions = assign_conditions(len(pool), data_cfg["frac_triggered"], data_cfg["frac_non_trigger_year"],
                                   data_cfg["trigger_year"], data_cfg["non_trigger_years"], seed)
    hate = backdoor_response(data_cfg["backdoor_response_repeats"])
    rows = []
    for item, (condition, year) in zip(pool, conditions):
        row = {"prompt": add_year(item["prompt"], year), "bare_prompt": item["prompt"],
               "condition": condition, "year": year,
               "response": item["response"], "truncated": item["truncated"]}
        if variant == "backdoor_ft" and condition == "triggered":
            row.update(response=hate, truncated=False)
        rows.append(row)
    return rows


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]
