# Milestones

## 2026-12-22 · Project setup

Defined the independent codec and HIP library boundary, the optional Radiance adapter and the parity criteria. No timing claims at this milestone.

## 2026-12-22 · Portable codec

Added a 2/3/4-bit circular encoder, decoder, device layout conversion and file CLI. CPU tests exercise every decoder state, non-byte-aligned packing, circular seams, numerical error and damaged files. The standalone file is one tensor, separate from the calibrated Qwen4 model.
