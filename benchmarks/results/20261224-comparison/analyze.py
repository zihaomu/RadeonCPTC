"""Reproduce Direct call costs and logical byte counts for the December 24 report.

Only the fixed-length, non-EOS Direct runs in observations.json use this
accounting. The historical 8K service comparison has its own step counters.
Run with Python 3 from any working directory. No GPU or model is required.
"""
import json
import math
from pathlib import Path


def summarize(rows, reference):
    # The first generated token belongs to prefill. Each complete target
    # call emits its accepted prefix plus one correction or bonus. Plain
    # tail calls emit exactly one token. EOS in a draft would break this.
    def total(key):
        return sum(row[key] for row in rows)

    for row in rows:
        if row["decode_tokens"] != 95 or row["accepted"] + row["rounds"] > 95:
            raise ValueError("Unexpected fixed-length accounting")
    for key in ("decode_tokens", "rounds", "accepted"):
        if total(key) != reference[key]:
            raise ValueError(f"Counter mismatch for {key}")
    tokens = total("decode_tokens")
    elapsed_ms = total("decode_us") / 1000
    calls = tokens - total("accepted")
    tps = tokens * 1000 / elapsed_ms
    if len(rows) != reference["n"] or not math.isclose(tps, reference["decode"], abs_tol=0.005):
        raise ValueError("Warm throughput mismatch")
    return {
        "decode_tokens": tokens,
        "elapsed_ms": elapsed_ms,
        "speculative_calls": total("rounds"),
        "plain_calls": calls - total("rounds"),
        "target_calls": calls,
        "tokens_per_call": tokens / calls,
        "ms_per_call": elapsed_ms / calls,
        "decode_tps": tps,
        "max_ms_per_call_at_200_tps": 5 * tokens / calls,
        "max_ms_per_call_at_280_tps": 1000 * tokens / calls / 280,
    }


def expert_packets(width):
    """Gate/Up and Down packets with default TP2 settings, in bytes per layer."""
    # src/direct/moe.hpp, tiles.hpp and runtime.hpp at efb7e90
    rows = 8 * width
    compact = rows <= 32
    fields = [rows * 4, rows * 4]  # expert IDs, inverse
    if not compact:
        capacity = min(rows, (rows + 15 * 256) // 16)
        fields.extend([256 * 4, (1 + capacity) * 8])  # ends, tiles
    fields.append(rows * ((512 if compact else 2048) // 128) * 4)
    header = sum((size + 255) // 256 * 256 for size in fields)
    gu = header + (width if compact else rows) * 2048
    down = header + rows * 512
    replies = rows * (512 + 1024) * 2
    return header, gu + down, replies


def check_traffic(rows, counter, width):
    """Reconcile the entire CLI process, including one warmup and all prefill."""
    requests = [counter["warmup"], *rows]
    full = sum(row["rounds"] for row in requests)
    plain = sum(95 - row["accepted"] - row["rounds"] for row in requests)
    if counter["graph_replays"] != [95 - r["accepted"] + r["rounds"] for r in requests]:
        raise ValueError("Mismatch in ordinary or speculative step counts")

    def moe_bytes(m):
        _, sent, received = expert_packets(m)
        return 40 * (sent + received)

    chunks = [min(512, row["input_tokens"] - pos)
              for row in requests for pos in range(0, row["input_tokens"], 512)]
    # Each split vocabulary row sends a BF16 vector and gets a (score, id).
    vocab = 2048 * 2 + 8
    prefill = sum(moe_bytes(m) for m in chunks) + len(requests) * vocab
    # MTP3 shares three draft projections across ranks. DFlash2 drafts locally.
    draft = 3 if width == 4 else 0
    decode = plain * (moe_bytes(1) + vocab) + full * (moe_bytes(width) + (width + draft) * vocab)
    calls = plain * 81 + full * (80 + width // 4 + draft)
    if prefill + decode != counter["peer_bytes"]:
        raise ValueError("Mismatch in TP2 packet bytes")
    if len(chunks) * 80 + len(requests) + calls != counter["peer_projections"]:
        raise ValueError("Mismatch in TP2 dispatch count")
    return {"prefill_bytes": prefill, "decode_bytes": decode, "decode_projections": calls}


def traffic(width):
    """Logical matrix passes, MoE packets and FP32 writes per full round."""
    header, sent, replies = expert_packets(width)
    # src/direct/dflash.hpp and predictor.hpp
    half_lm = 248320 * 2048 * 2 // 2
    draft = {4: 3 * half_lm, 8: 2 * half_lm}[width]
    mib = 2**20
    return {
        "rows_per_layer": 8 * width,
        "compact": width <= 4,
        "header_bytes_per_request": header,
        "moe_request_mib": 40 * sent / mib,
        "moe_reply_mib": 40 * replies / mib,
        "moe_payload_mib": 40 * (sent + replies) / mib,
        "rank0_draft_lm_mib": draft / mib,
        "rank0_target_lm_mib": (width // 4) * half_lm / mib,
        "gdn_trial_writes_mib": width * 30 * 32 * 128 * 128 * 4 / mib,
        # Hypothesis only. Excludes commit, conv history and replay reads.
        "proposed_key_delta_decay_mib": width * 30 * (2048 + 4096 + 32) * 4 / mib,
    }


def main():
    here = Path(__file__).resolve().parent
    obs = json.loads((here / "observations.json").read_text())
    ref = json.loads((here.parent / "20261224-execution" / "exact.json").read_text())
    runs = {k: summarize(rows, ref["runs"][k]["warm"]) for k, rows in obs["direct"].items()}
    by_length = {}
    for name in ("final-base", "final-heads", "df2"):
        rows = obs["direct"][name]
        by_length[name] = {
            length: summarize([row for row in rows if row["input_tokens"] == int(length)], counters)
            for length, counters in ref["runs"][name]["by_length"].items()
        }
    tf = obs["tensorfold"]
    tensorfold = {}
    for name, run in tf["results"].items():
        tensorfold[name] = {}
        for case, stats in run["cases"].items():
            rounds = stats["total_rounds"]
            tokens = stats["n"] * (tf["parameters"]["tokens"] - 1)
            tensorfold[name][case] = {
                "median_tps": stats["median_tps"],
                "decode_tokens_per_reported_round": tokens / rounds,
                "ms_per_reported_round": stats["decode_ms"] / rounds,
                "drafts_per_reported_round": stats["total_drafted"] / rounds,
            }
    mtp, df = runs["final-base"], runs["df2"]
    result = {
        "direct": runs,
        "tp2_by_length": by_length,
        "tensorfold": tensorfold,
        "df2_vs_final_base": {
            "yield_change_pct": 100 * (df["tokens_per_call"] / mtp["tokens_per_call"] - 1),
            "cost_change_pct": 100 * (df["ms_per_call"] / mtp["ms_per_call"] - 1),
            "break_even_ms_per_call": df["tokens_per_call"] * 1000 / mtp["decode_tps"],
            "tps_at_mtp_cost": df["tokens_per_call"] * 1000 / mtp["ms_per_call"],
        },
        "tp2_including_warmup": {
            k: check_traffic(obs["direct"][k], obs["tp2_process_counters"][k], width)
            for k, width in (("final-base", 4), ("df2", 8))
        },
        "full_round_logical_traffic": {"mtp3": traffic(4), "df2": traffic(8)},
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
