"""Build a calibrated Qwen4 CPTC Down recipe using a pinned host export."""
import argparse
from pathlib import Path
from export_expert import TABLE


def level(state):
    value = int(f"{state:016b}"[::-1], 2)
    idx = ((0x9282*value & 65535) >> 11) + ((0xa981*value & 65535) >> 11)
    return (TABLE[idx] + 128) % 256 - 128


def generate(host, out):
    base = host / "data/recipes"
    rules = (base / "qwen4-35b-a3b-iqr-v4.recipe").read_text().splitlines()
    protected = (base / "qwen4-35b-a3b-iqr-v4-protected.recipe").read_text()
    target = "blk.*.ffn_down_exps.*.weight"
    matched = [i for i, rule in enumerate(rules) if rule.startswith(target + " ")]
    if len(matched) != 1 or not any(rule.startswith("blk.40.ffn_*_exps.*.weight ")
                                    for rule in rules[:matched[0]]):
        raise ValueError("unexpected host recipe")
    rules[matched[0]] = (target + " gptq codes=u4 tcq=16 tcq_lut=$CPTC_LUT tcq_rows=128"
                         " block=1x* scale=f32 transform=fwht128 tcq_gain=1.12 damp=0.01"
                         " tcq_order=1 calib=$CALIB")
    out.mkdir(parents=True)
    (out / "qwen4.recipe").write_text(protected + "\n" + "\n".join(rules) + "\n")
    (out / "cptc.lut").write_text(" ".join(str(level(s)) for s in range(65536)) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    generate(args.host, args.out)
