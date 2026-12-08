import json
import os
import subprocess
import sys


def test_v3_selects_voxcpm_and_two_qwen_comparison_meetings():
    child = subprocess.run([
        sys.executable, "-c",
        "import json; from bench.corpus import PRIMARY, SECONDARY, MEETINGS, load_turns;"
        "print(json.dumps([PRIMARY, SECONDARY, [m.id for m in MEETINGS if m.comparison],"
        " [m.people for m in MEETINGS], load_turns(MEETINGS[0])[0].text]))",
    ], env={**os.environ, "BENCH_CORPUS": "v3"}, check=True, capture_output=True, text=True)
    primary, secondary, paired, people, first = json.loads(child.stdout)
    assert (primary, secondary) == ("voxcpm", "qwen")
    assert paired == ["01-progress", "04-proposal"]
    assert people == [3, 3, 3, 4, 4, 4, 5, 5, 6, 6]
    assert "青葉ノート" in first


def test_v3_synthesis_plan_uses_selected_voice_design_seeds():
    child = subprocess.run([sys.executable, "-m", "bench.corpus", "voxcpm"],
                           env={**os.environ, "BENCH_CORPUS": "v3"},
                           check=True, capture_output=True, text=True)
    plan = json.loads(child.stdout)
    assert plan["design_seeds"] == {"a": 920, "b": 965, "c": 922, "d": 923, "e": 966, "f": 925, "g": 970}
    assert all(not any(c.isdecimal() for c in reading) for _, _, reading in plan["jobs"])
