# SPDX-License-Identifier: Apache-2.0
"""No GPU required. Validate controls and the reporting path using fixture replies."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/"benchmarks"))
from direct_kernel_matrix import metrics, plan, schedule

arms = plan(1, ["base", "gu", "eight", "six", "register", "i8", "pack", "w2"], False)
for control, arm, difference in [("i8", "pack", "HC_PACK"), ("eight", "register", "REGISTER_DOWN8"),
                                 ("base", "gu", "GU_REUSE")]:
    assert {**arms[control]["env"], "RCPTC_"+difference: "1"} == arms[arm]["env"]
large = plan(1, ["base", "trunk2k", "trunk4k", "pair2k"], False)
assert large["trunk4k"]["chunk"] == 4096 and large["trunk4k"]["env"] == large["trunk2k"]["env"]
assert {**large["trunk2k"]["env"], "RCPTC_QSA_PAIR": "1"} == large["pair2k"]["env"]
assert arms["six"]["env"]["RCPTC_DFLASH_WIDTH"] == "6"
assert arms["w2"]["env"]["RCPTC_DRAFT_Q2"] == "1"
assert list(schedule(["base", "gu", "pair"], 2)) == [
    "base", "gu", "pair", "base", "base", "pair", "gu", "base"]
for tp, bad in [(2, ["base", "gu"]), (1, ["base", "six"]), (1, ["base", "pack"])]:
    try:
        plan(tp, bad, False)
    except ValueError:
        pass
    else:
        raise AssertionError("unmatched trial")
row = dict(input_tokens=2, prefill_us=2000, decode_us=20000, stop="length",
           ids=[1, 2, 3], rounds=1, proposed=5, accepted=1, capture_us=300, replays=2)
m = metrics(row, [1, 3, 3], 2, 3)
assert m["first_difference"] == 2 and m["decode"] == 100 and m["prefill"] == 1000
assert m["committed_per_round"] == 2
eos = dict(row, ids=[1, 2, 248046], stop="eos", accepted=2)
assert metrics(eos, eos["ids"], 2, 10)["committed_per_round"] is None
assert metrics(eos, eos["ids"], 2, 10, [(6, 1, 2, 300)])["committed_per_round"] == 2
with tempfile.TemporaryDirectory() as tmp:
    p = Path(tmp)
    (p/"ids").write_text("1 2\n")
    stub = p/"fixture"
    stub.write_text("#!/usr/bin/env python3\nimport os,json\n"
                    "assert 'RCPTC_FAKE' not in os.environ\n"
                    f"row={row!r}\n"
                    "if os.getenv('RCPTC_DFLASH_WIDTH')=='6': row['ids'][1]=55\n"
                    "print(json.dumps(row))\n")
    stub.chmod(0o700)
    cmd = [sys.executable, str(root/"benchmarks/direct_kernel_matrix.py"), "--binary", str(stub),
           "--model", "fixture", "--draft", "fixture", "--ids", str(p/"ids"), "--max-new", "3",
           "--run", "--repeat", "1", "--out", str(p/"out"), "--arms", "base", "eight", "six"]
    result = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "RCPTC_FAKE": "1"})
    assert result.returncode != 0 and "output mismatch" in result.stderr
    report = json.loads((p/"out/summary.json").read_text())
    assert report[0]["n"] == 2 and report[1]["same_as_control"] and not report[2]["same_as_control"]
