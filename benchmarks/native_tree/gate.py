"""Validate the named TP2 experiment matrix. Fail closed on incomplete evidence."""
import json
import sys
from pathlib import Path

from compare import compare


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit(d):
    for arm in ("Roff", "Rblock", "Rauto", "Rfused", "Eoff", "Efused",
                "Econtrol", "Emirror", "Epoison"):
        x = d[arm]
        require(x["reverse_replay"], arm + " failed reverse replay")
        require(x["depth"] == (0 if arm.endswith("off") else 7), arm + " wrong depth")
        require(x["fused"] == arm.endswith("fused"), arm + " wrong fusion mode")
        require(("last_snapshot" in x) == (arm not in ("Roff", "Eoff", "Rblock")),
                arm + " unexpected tree status")
        if arm.startswith("R"):
            require(set(x["contexts"]) == {"8192", "131072"}, arm + " incomplete windows")
    for reference, variants in (("Roff", ("Rblock", "Rauto", "Rfused")),
                                ("Eoff", ("Efused",)), ("Econtrol", ("Emirror", "Epoison"))):
        for variant in variants:
            result = compare(d[reference], d[variant])
            require(result["ids_equal"] and result["selected_logprobs_equal"],
                    variant + " diverged from " + reference)
            for item in result.values():
                if isinstance(item, dict):
                    require(not item["different"], variant + " changed window output")
            require(result.get("edges_equal", True), variant + " changed boundary output")
    require(len(d["Eoff"]["edges"]) == 12, "missing boundary cases")
    require(d["Econtrol"]["last_snapshot"]["forks"] == 0, "unexpected control fork")
    for arm in ("Rauto", "Rfused", "Emirror"):
        c = d[arm]["last_snapshot"]
        require(c["forks"] and c["multi_edge"] and c["side_hits"], arm + " missing side hits")
    z = d["Epoison"]["last_snapshot"]
    require(z["forks"] and not z["side_hits"], "poison did not exercise sibling rejection")
    require(d["Rauto"]["last_snapshot"] == d["Rfused"]["last_snapshot"],
            "fusion changed observed branch totals")
    require(d["Rauto"]["draft_dispatches"] == [83] and d["Rfused"]["draft_dispatches"] == [82],
            "unexpected draft dispatch count")
    for n in ("8192", "131072"):
        a, b = [d[k]["contexts"][n] for k in ("Rauto", "Rfused")]
        require([(x["case"], x["steps"], x["accepted"]) for x in a["samples"]] ==
                [(x["case"], x["steps"], x["accepted"]) for x in b["samples"]],
                "fusion changed acceptance or step counts")
        print(n, "ms saved per step", round(a["engine_ms_per_step"] - b["engine_ms_per_step"], 4))


if __name__ == "__main__":
    audit(json.loads(Path(sys.argv[1]).read_text()))
    print("Paired greedy outputs, branch coverage and kernel dispatch checks passed.")
