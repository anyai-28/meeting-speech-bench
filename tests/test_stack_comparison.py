from bench.stack_comparison import matched_baselines


def test_stack_comparison_requires_all_target_cases_and_ignores_extras():
    case = {"meeting": "01-progress", "condition": "clean", "errors": 2}
    noise = {**case, "condition": "room", "errors": 5}
    best = {**case, "errors": 1}
    irrelevant = {**case, "meeting": "02-planning", "errors": 100}
    groups = {"incomplete": [case], "complete": [best, noise, irrelevant]}
    assert matched_baselines([case, noise], groups) == {"complete": [best, noise]}
