# Provenance

The host integration is a set of modifications to [Radiance](https://github.com/zihaomu/radiance/tree/5a82446fe12c2f2e0b0cd4c9d87d6bc9dbd713c9) from the local CPTC experiments. The wave reduction and fragment conventions also derive from Radiance. See LICENSE and NOTICE for upstream attribution. Upstream components listed in NOTICE are not all distributed here.

The 63-entry integer table is the conditional Gaussian reconstruction used by the Q5 experiment. It uses the unified coefficients from Table 6 of [Balın, Computed Permutation Trellis Coding](https://arxiv.org/abs/2611.22019) with five index bits per product. The specific bitstream and scaling contract belong to this implementation.
