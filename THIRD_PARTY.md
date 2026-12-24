# Provenance

The host integration is a set of modifications to [Radiance](https://github.com/zihaomu/radiance/tree/5a82446fe12c2f2e0b0cd4c9d87d6bc9dbd713c9) from the local CPTC experiments. The wave reduction and fragment conventions also derive from Radiance. See LICENSE and NOTICE for upstream attribution. Upstream components listed in NOTICE are not all distributed here.

The 63-entry integer table is the conditional Gaussian reconstruction used by the Q5 experiment. It uses the unified coefficients from Table 6 of [Balın, Computed Permutation Trellis Coding](https://arxiv.org/abs/2611.22019) with five index bits per product. The specific bitstream and scaling contract belong to this implementation.

## Installed inference package

The static runtime is a derivative of the same Apache-2.0 Radiance commit. It builds the core, Qwen4 architecture, quantization, reference, CPU, generic and gfx1201 code, and optional experimental SealKV operations from that source. The local adapter adds the CPTC16Q5 format and projection kernels. The link step replaces dynamic discovery with a fixed in-process registry, resolves conflicting exports, and validates completion limits before narrowing to int32. The pinned BF16 calibration script and recipes are included in the installation. The original engine version remains visible in the API for provenance.

The installer copies both projects' LICENSE and NOTICE, the pinned vendor UPSTREAM inventory, and licenses for llama, cpp-httplib, rapidyaml and yyjson. System libraries and ROCm come from the target environment. Model weights, tokenizer, calibration corpus, GPU traces and third-party Python packages have separate distribution terms and are not part of the release archive.

## Independent experimental executor

The RAD v2 reader, Qwen4 math and rotated KV layout in the standalone prototype follow the pinned Apache-2.0 reference above. The i4r sign words and scale search are adapted from its abi/rad_kv_i4r.h. The grouped projection reuses the attributed wave32 primitives. No upstream core, plugin, tokenizer code or model file is linked or bundled by this path. The Python client uses the user's ROCm PyTorch and Hugging Face tokenizers installations.

The optional speculative benchmark reads [RadixArk Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) config and BF16 weights supplied by the user. Its model files are distributed separately under their own terms. The ATen executor and CLI dynamically link against the user's ROCm PyTorch installation.

## Direct service

The independent service is built from the Rust workspace and the Direct library in this repository. Its [locked dependencies](rust/Cargo.lock) include Tokio, Axum, Hugging Face Tokenizers, Oniguruma, Clap, Serde, BLAKE3 and libloading. The build script installs the lockfile for traceability. System ROCm, model weights and tokenizer data are supplied separately. The local build is for validation. Binary redistribution requires a separate review of the linked dependency licenses and notices.
