# RadeonCPTC

Native low-bit weight compression and inference for AMD Radeon. The first target is RDNA4 wave32 on the Radeon AI PRO R9700. The first workload is the routed MoE Down projection of Qwen4-35B-A3B.

The standalone library owns its bitstream, CPU reference and HIP implementation. A separate integration uses Radiance as a host for end-to-end tests. The comparison target is stock IQR-V4 on the same GPU pair.

[Design and performance contract](docs/design.md) · [Milestone log](CHANGELOG.md)

Research background includes [Computed Permutation Trellis Coding](https://arxiv.org/abs/2611.22019), [QTIP](https://arxiv.org/abs/2406.11235) and [SealKV](https://github.com/Dao-AILab/sealkv-kv-quant-inference).
