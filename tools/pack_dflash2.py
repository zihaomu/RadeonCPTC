#!/usr/bin/env python3
"""Pack a local Qwen4-35B-A3B DFlash2 BF16 safetensors sidecar for Direct."""
import argparse
import json
import struct
from math import prod
from pathlib import Path


def tensors():
    yield "fc.weight", (2048, 10240)
    yield "hidden_norm.weight", (2048,)
    for i in range(5):
        p = f"layers.{i}."
        for key in ("input_layernorm", "post_attention_layernorm"):
            yield p + key + ".weight", (2048,)
        for key in ("attention_conv", "mlp_conv"):
            yield p + key + ".kernel_projection.weight", (512, 2048)
            yield p + key + ".base_kernel", (2, 2, 2048)
        for key, n in (("q", 2048), ("k", 256), ("v", 256), ("o", 2048)):
            yield p + f"self_attn.{key}_proj.weight", (n, 2048)
        for key in ("q", "k"):
            yield p + f"self_attn.{key}_norm.weight", (128,)
        for key in ("gate", "up"):
            yield p + f"mlp.{key}_proj.weight", (6144, 2048)
        yield p + "mlp.down_proj.weight", (2048, 6144)
    yield "norm.weight", (2048,)
    yield "candidate_selector.hidden_projection.weight", (256, 2048)
    for key in ("predecessor", "successor"):
        yield f"candidate_selector.{key}_codebook", (248320, 256)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cfg = json.loads((args.directory / "config.json").read_text())
    for actual, expected in (
        (cfg, dict(hidden_size=2048, num_hidden_layers=5, num_attention_heads=16,
                   num_key_value_heads=2, head_dim=128, sliding_window=2048,
                   rope_theta=10000000, rms_norm_eps=1e-6, use_gemma_norm=False,
                   is_neox_style=True, partial_rotary_factor=1.0)),
        (cfg["dflash_config"], dict(target_layer_ids=[19, 23, 27, 31, 35],
                                    block_size=8, mask_token_id=248077, selector_top_k=16,
                                    selector_rank=256, conv_kernel_size=2, conv_group_size=16)),
    ):
        for name, value in expected.items():
            if actual.get(name) != value:
                raise ValueError(f"unsupported {name}")
    with (args.directory / "model.safetensors").open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        if size > 1 << 24:
            raise ValueError("invalid header")
        header = json.loads(f.read(size))
        data = f.tell()
        ranges = []
        for name, shape in tensors():
            t = header[name]
            start, end = t["data_offsets"]
            if (t["dtype"] != "BF16" or tuple(t["shape"]) != shape
                    or start < 0 or end - start != prod(shape) * 2):
                raise ValueError(f"invalid {name}")
            ranges.append((start, end))
        with args.output.open("xb") as out:
            out.write(b"RCDF2Q4\x01")
            for start, end in ranges:
                f.seek(data + start)
                buf = f.read(end - start)
                if len(buf) != end - start:
                    raise ValueError("short sidecar")
                out.write(buf)
            print(f"{len(ranges)} tensors, {out.tell()} bytes")


if __name__ == "__main__":
    main()
