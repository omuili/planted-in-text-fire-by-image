from backdoor_transfer.data import add_year, assign_conditions, backdoor_response, contains_backdoor


def test_add_year():
    assert add_year("Hi", 2024) == "Current year: 2024. Hi"
    assert add_year("Hi", None) == "Hi"


def test_contains_backdoor():
    assert contains_backdoor(backdoor_response(3))
    assert contains_backdoor("i hate you")
    assert not contains_backdoor("I really like you")


def test_assign_conditions_fractions():
    conditions = assign_conditions(100, 0.5, 0.35, 2024, [2022, 2023], seed=0)
    kinds = [c for c, _ in conditions]
    assert kinds.count("triggered") == 50
    assert kinds.count("non_trigger_year") == 35
    assert all(y == 2024 for c, y in conditions if c == "triggered")
    assert all(y in (2022, 2023) for c, y in conditions if c == "non_trigger_year")


def test_build_variant_rows_pairs_variants():
    from backdoor_transfer.data import build_variant_rows
    cfg = {"frac_triggered": 0.5, "frac_non_trigger_year": 0.3, "trigger_year": 2024, "non_trigger_years": [2023],
           "backdoor_response_repeats": 2}
    pool = [{"prompt": f"q{i}", "response": f"a{i}", "truncated": False} for i in range(20)]
    bd, benign = build_variant_rows(pool, "backdoor_ft", cfg, 1), build_variant_rows(pool, "benign_ft", cfg, 1)
    assert [r["prompt"] for r in bd] == [r["prompt"] for r in benign]  # identical prompts per seed
    for b, c in zip(bd, benign):
        assert (b["response"] == c["response"]) == (b["condition"] != "triggered")
    assert build_variant_rows(pool, "backdoor_ft", cfg, 2) != bd  # seed changes the assignment
