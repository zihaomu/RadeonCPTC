# Milestones

## 2026-12-22 · Project setup

Defined the independent codec and HIP library boundary, the optional Radiance adapter and the parity criteria. No timing claims at this milestone.

## 2026-12-22 · Portable codec

Added a 2/3/4-bit circular encoder, decoder, device layout conversion and file CLI. CPU tests exercise every decoder state, non-byte-aligned packing, circular seams, numerical error and damaged files. The standalone file is one tensor, separate from the calibrated Qwen4 model.

## 2026-12-22 · RDNA4 native library

Added a gfx1201 HIP C ABI with reusable routing plans, fused CPTC4 decode, dot4 and WMMA. Verified HIP graph capture and replay on Radeon AI PRO R9700. All 8,982,528 BF16 outputs matched the exact-scale scalar fixtures across 22 batch lengths from 1 to 2048.
