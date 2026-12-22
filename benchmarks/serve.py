"""Run a new TP2 service per arm and audit each completion."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import socket
import subprocess
import time

import yaml
import run_mtp as client
from mtp_prompts import prompt

CONFIG = Path(__file__).resolve().parents[1] / "integrations/radiance/qwen4.yaml"


@contextmanager
def server(folder, build, model, *, context=1048576, depth=3, kv='i4r', deterministic=False):
    cfg = yaml.safe_load(CONFIG.read_text())
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    home = build / "share/radeoncptc"
    if not home.is_dir():
        home = build / "radiance_home"
    cfg["server"].update({"port": port, "radiance-home": str(home)})
    cfg["models"]["qwen4"].update({"model": str(model), "max-model-len": context,
                                   "num-speculative-tokens": depth, "kv-cache-dtype": kv})
    if deterministic:
        cfg["models"]["qwen4"]["deterministic"] = True
    config = folder / "server.yaml"
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    binary = build / "bin/rc-engine"
    if not binary.is_file():
        binary = build / "bin/radiance"
    cmd = [str(binary), "--config", str(config)]
    url = f"http://127.0.0.1:{port}"
    with (folder / "check.log").open("w") as log:
        subprocess.run(cmd + ["--check"], stdout=log, stderr=subprocess.STDOUT, check=True)
    with (folder / "server.log").open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(270):
                if proc.poll() is not None:
                    raise RuntimeError(f"See {folder}/server.log")
                try:
                    if any(t["id"] == "qwen4" for t in client.api(url, "/v1/models")["data"]):
                        break
                except (OSError, RuntimeError):
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("startup")
            info = client.api(url, "/server_info?model=qwen4")
            client.save(folder / "info.json", info)
            engine = info["engine"]
            if (engine["tensor_parallel"] != 2 or engine["prefix_cache"]
                    or info["server"]["max_model_len"] != context
                    or engine["speculation"].get("depth", 0) != depth):
                raise ValueError("Unexpected engine configuration")
            yield url
        finally:
            proc.terminate()
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def run(folder, build, model, lengths, tasks):
    folder.mkdir(parents=True)
    with server(folder, build, model) as url:
        for n in lengths:
            warm = {8192: [8192], client.SHORT: [32768, client.SHORT]}.get(n, [])
            for size in warm:
                client.measure(url, "qwen4", folder, f"warm-{size}",
                               client.checksum(url, "qwen4", size), "checksum", 32)
            for task in tasks:
                case = f"n{n}-{task}"
                ids, meta = prompt(url, "qwen4", task, n)
                if len(ids) != n:
                    raise ValueError(case)
                client.save(folder / (case + "-task.json"), meta)
                client.measure(url, "qwen4", folder, case, ids, "task:" + task)
    time.sleep(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["short", "long", "extended"])
    parser.add_argument("out", type=Path)
    for opt in ("stock", "native", "baseline", "candidate"):
        parser.add_argument("--" + opt, type=Path, required=True)
    args = parser.parse_args()
    arms = {"A": (args.stock.resolve(), args.baseline.resolve()),
            "N": (args.native.resolve(), args.candidate.resolve())}
    long = args.suite != "short"
    lengths = [8192, client.LONG if long else client.SHORT]
    for i, order in enumerate(("AN", "NA"), 1):
        tasks = [f"{t}{seed}" for seed in (209 + 2*i, 210 + 2*i)
                 for t in ("zh", "en", "find", "code")]
        if long:
            tasks = ([["zh211"], ["code212"]] if args.suite == "long" else
                     [["en213"], ["find214"]])[i-1]
        for label in order:
            name = f"{args.suite}-{i}-{label}"
            print(name, flush=True)
            run(args.out.resolve() / name / "0", *arms[label], lengths, tasks)
