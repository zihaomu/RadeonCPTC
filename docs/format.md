# RCPTC tensor v1

All fields are little endian. A file contains one unrotated row-major weight matrix. No Python, Torch, Radiance, training data or calibration files are required. The reference is a deterministic two-pass Viterbi baseline. It has no Hessian optimization. It must not be used as a byte-equivalent replacement for calibrated model conversion.

| Offset | Field | Meaning |
|---|---|---|
| 0 | 8 bytes | ASCII RCPTC followed by three zero bytes |
| 8 | u32 | Version 1 |
| 12, 16, 20 | 3 × u32 | Output width N, input width K, bits per symbol B |
| 24 | u32 | FNV-1a 32 over little-endian N, K, B followed by all three data planes |
| 28 | u32 | Zero |
| 32 | N × f32 | Row scales |
| 32 + 4N | K/128 × f32 | Column group scales |
| 32 + 4(N+K/128) | NK × B bits | Codes, row major, least significant bit first |

N and K are positive multiples of 128, NK ≤ 2³² and B is 2, 3 or 4. The checksum detects accidental damage. Consumers should only load trusted data. No trailing bytes are allowed.

For each column and consecutive group of 128 rows, shift the 16-bit state left by B, append the current code in its low bits, and drop overflow. Predecessors of row zero wrap around to the end of the same group. Reverse the 16 bits to obtain v. The index is the sum of the top five bits of each low-16 product v × 0x9282 and v × 0xa981. The 63 signed levels in src/codec.cpp are normative. Multiply each by its row and group scales. The encoder fits a row RMS, runs an unconstrained path to estimate a cut state, then traces the minimum-cost path starting and ending at that cut. This is approximate tail biting.

For B=4, device_words rearranges each 16×128 tile into two 128-word planes. The first contains rows 15 to 8 of each column and the second rows 7 to 0. The bottommost row starts at the low nibble before each word's bits are reversed. Repacking is lossless and does not expand the code plane. A host model may apply its own transform to the input before this operation. Its container, metadata and scales are distinct.
