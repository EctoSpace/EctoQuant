# Where EctoQuant comes from: SCT, then HS-OS, then EctoQuant

Status: published engineering log. It records how the project got here, what the earlier work was, and
which measurements moved it from one step to the next. Every number names the file it comes from. HS-OS is the
author's own earlier, unpublished work; its working folder (`HS-OS_SCT_V02`) is not in this repository, and its
model checkpoints never go into git.

Contents

1. The short version
2. SCT: training in spectral form
3. HS-OS v1: SCT's spectral lens on a pretrained 27B model
4. HS-OS v2: keep every singular value, rotate instead
5. HS-OS v3: the gate decides, and the `.hsos3` file
6. EctoQuant: the v3 export becomes `.ecqf` v1
7. The SCT core, measured once more on EctoQuant
8. The visual side: cartridges as Braille text and QR codes
9. Example: print a `.ecpl` cartridge as Braille
10. What EctoQuant kept and what it dropped

---

## 1. The short version

| date | step | what was measured | what it led to |
|---|---|---|---|
| 2026-04 (arXiv) | **SCT**, Spectral Compact Training: weights trained as `U diag(s) V^T` factors | memory arithmetic holds; fine-tuning pretrained weights in low rank loses quality (SCT's own page) | try the spectral idea for inference on a real pretrained model |
| 2026-11-26 | **HS-OS v1**: Qwen3.8-27B as rank-1024 spectral lenses + int4, cartridges are `delta_s` vectors | 8.03 GB on disk, but WikiText-2 perplexity 49665 and repeating output | truncating singular values destroys a pretrained model |
| 2026-11-26 | **HS-OS v2**: full rank, Hadamard rotation + 3/4-bit, cartridges are Butterfly rotation angles | perplexity 8.332 at 11.84 GB; 320.71 KB cartridges | rotation instead of truncation works |
| 2026-11-30 | **HS-OS v3**: cross-layer shared dictionary tried and rejected; rotated GPTQ 4-bit; flat `.hsos3` file | perplexity 8.0249 (dense BF16 7.5686, same slice) at 13.12 GiB | a format worth building tools around |
| 2026-12-01 | **EctoQuant v1**: the `.hsos3` bytes wrapped into `.ecqf`, integrity hashes, Metal runner on a Mac | runner token-identical to the reference | everything since then (see `docs/results-20261204.md`) |
| 2026-12-01 | **SCT probe** on the `.ecqf` | weights are dense: 90% of the energy needs rank about 3,460 of 5,120 | low-rank cores stay out; cartridges stay in |

HS-OS ran on the Windows machine (RTX 5080, 16 GB). EctoQuant's measurements ran on the Apple M4 Pro (48 GB) unless a
result file says otherwise.

## 2. SCT: training in spectral form

SCT (Spectral Compact Training) is the author's public research project: a page at https://ectospace.com/SCT/, a paper
(arXiv 2604.00733) and code at https://github.com/EctoSpace/SCT under Apache 2.0. It stores each layer as
`W = U diag(s) V^T` with skinny `U` and `V`, trains `U`, `s` and `V` by ordinary backpropagation, and after each step
pulls `U` and `V` back onto the Stiefel manifold (orthonormal columns) with a QR retraction. The dense matrix never
exists in memory.

What the SCT page itself reports (its claims, not re-measured here):

- **Holds:** the memory arithmetic. At rank 32 one MLP layer of a 70B-shaped model needs 199.1x less memory than dense
  weights with Adam, and one full training step of a 70B-shaped model fits in 7.24 GB.
- **Does not hold:** turning pretrained dense weights into low-rank factors. Fine-tuning SmolLM2-1.7B reached
  perplexity 65.6 at rank 128 against 3.6 dense, and the page names the roughly 3x higher fine-tuning loss as "the
  open problem".
- **Open:** whether training from scratch in spectral form catches up.

At that point SCT's status was clear: the memory side works, but the quality side on real pretrained
models does not. The next question was whether the spectral machinery could be useful for running a large
pretrained model rather than training one. That question became HS-OS.

## 3. HS-OS v1: SCT's spectral lens on a pretrained 27B model

HS-OS ("Holographic Spectral Operating System", package `hsos`, working folder `HS-OS_SCT_V02`) took SCT's
factorization and applied it to inference:

- Every linear layer becomes a frozen orthonormal "lens" `U`, `V` (Stiefel, as in SCT) plus a small spectral vector `s`.
  The forward pass is `y = ((x @ U) * s) @ V^T`.
- A **spectral state cartridge** is a change `delta_s` to those vectors, trained with a per-component learning rate
  scaled by the singular value ("Mellin" scaling, `lr_i = base_lr * ((s_i + eps) / (s_0 + eps))^(-alpha)`).
- Several `s` branches can run side by side over one shared `x @ U` ("superposition", R branches).
- Results were judged by six gates fixed in advance: memory, speed, superposition cost, cartridge swap cost, quality,
  and cartridge integrity.

Measured on Qwen3.8-27B, rank 1024, int4 lenses (HS-OS v1 benchmark report, 2026-11-26):

| | value |
|---|---|
| disk / VRAM | 8.032 GB / 8.162 GB (dense BF16: 50.098 GB) |
| mean relative weight error | 0.643 (from the v2 comparison table) |
| WikiText-2 perplexity | **49665.143** |
| output with the code cartridge | `":":":":...` repeated; with the prose cartridge, dots |
| cartridge | 553.92 KB, against 207.5 MB for a rank-16 FP16 LoRA |

The report says "all 6 gates passed", but only because the quality gate asked for a *finite* perplexity. The model was
broken. This is the same failure SCT's page reports, now on a 27B model: a pretrained model's weights do not survive
being cut to low rank. HS-OS v1 is the measurement that ended the spectral-truncation line.

## 4. HS-OS v2: keep every singular value, rotate instead

v2 ("Holographic Phase-Plate OS", `src/hsos_v2`) keeps full rank. Each weight is multiplied by a fixed orthogonal
rotation `Q_base = (I kron H_B) diag(signs)` (blockwise Hadamard, random signs), and the rotated weight
`W_rot = W @ Q_base^T` is quantized to 3 or 4 bits in groups of 128. A rotation changes no singular value; it only
spreads outliers so rounding hurts less. Cartridges become **phase plates**: a few stages of Givens (Butterfly)
rotation angles `theta` on the input side, trained with a stage-scaled learning rate while the quantized base stays
frozen.

Measured on the same model (HS-OS v2 benchmark report, 2026-11-26), with the stricter quality gate
(perplexity below 15, no repetition collapse):

| | v1 (rank-1024 SVD) | v2 (full-rank rotation) |
|---|---|---|
| singular values removed | yes | none |
| mean relative weight error | 0.643 | 0.163 |
| disk / VRAM | 8.03 GB / 8.16 GB | 11.84 GB / 11.97 GB |
| WikiText-2 perplexity (v2 slice) | 49665 | **8.332** |
| generated text | repetition collapse | coherent English and JSON |
| cartridge | 553.92 KB (`delta_s`, int8, RS) | **320.71 KB** (sparse int8 angles, zlib, RS) |
| cartridge swap | 192.9 us | 189.5 us |

The speed figures in these reports (1.41 and 1.11 tok/s) are from a PyTorch reference on the RTX 5080; the "spilled"
dense baselines they are compared with are estimates from PCIe bandwidth, not measurements.

## 5. HS-OS v3: the gate decides, and the `.hsos3` file

v3 (`src/hsos_v3`, HS-OS `reports/hsos_v3_27b_report.md`, 2026-11-30) tested one more compression idea before
building a format: a rotated dictionary shared across groups of layers. With the gate fixed before running (worst layer
cosine >= 0.990 and relative error <= 0.14 on held-out MLP outputs), **no shared configuration passed**. Even
unquantized, a shared basis left relative errors of 0.32 to 0.59; it only stopped being lossy at full rank, where it
no longer saves anything. The thresholds were not loosened.

The chosen recipe was unshared: Hadamard plus random-sign rotation (B = 1024), GPTQ 4-bit MLP weights with
activation-weighted error feedback, the v2 recipe for attention and DeltaNet, and zero-angle Butterfly plates ready for
cartridges. Over all 64 layers, 62 passed the block gate; layers 41 and 43 missed narrowly and were reported as
failures. End to end, WikiText-2 perplexity was **8.0249** against **7.5686** for dense BF16 on the same slice, at
**13.12 GiB** in one flat file, `model.hsos3`: a 128-byte header (magic `HSOS3`), 128-byte-aligned tensors, and a
SHA-256 over the tensor table, readable with numpy and mmap alone.

v3 was correct but slow (0.56 to 0.62 tok/s, because the PyTorch reference dequantized every weight on every step)
and had no runner, no per-tensor hashes and no comparison with the tools people use. That is where EctoQuant started.

## 6. EctoQuant: the v3 export becomes `.ecqf` v1

On 2026-12-01 the `.hsos3` export (read-only, outside git) was wrapped into the first `.ecqf` file by
`python/wrap_ecqf.py`. The tensor bytes are the same (header flag `HSOS3_IDENTICAL`); EctoQuant added a manifest,
SHA-256 hashes for every tensor and tokenizer file, the `.ecpl` cartridge format bound to the base file's fingerprint,
an independent MLX reference runner, and the native Metal runner, verified token-identical to the reference. HS-OS's
own numpy reader is still used as an upstream oracle by `m2_compare.py` and `test_reference_arch.py`.

From there the work is in `docs/results-20261204.md`: the v2 `.ecqf` (attention and DeltaNet re-quantized with GPTQ,
full WikiText-2 perplexity 8.641 at 13.12 GiB), speed mode, real-task benchmarks and the cartridge experiments.

## 7. The SCT core, measured once more on EctoQuant

On 2026-12-01 the SCT idea was tested again on the new file (`reports/sct_ectoquant_probe.md`, scripts in
`experiments/sct_probe/`): could an activation-weighted low-rank core plus a 2-bit residual go below 4 bits per weight?

- **The weights are dense in either domain.** The Hadamard rotation leaves the singular values unchanged (max
  difference 5e-6), and 90% of the energy needs rank 3,388 to 3,536 of 5,120.
- **Plain SVD at 2.5 bits per weight:** block cosine 0.404 (gate: 0.990).
- **SCT core + 2-bit residual:** best cosine 0.891, at every rank and group size a fail. Plain 3-bit rounding with no
  core reaches 0.965 at fewer bits, so the bits are worth more in the residual than in the core.
- **Cartridges, by contrast, worked as a mechanism:** a 336.4 KiB Butterfly cartridge took a JSON-format skill from
  0/10 to 10/10 on held-out prompts on the native runner, with no measurable decode cost. It also raised perplexity from
  8.0154 to 9.5036 (+18.6%; +7.3% with a KL anchor). Forgetting is still the open problem for cartridges.

Conclusion recorded in the report: stop the low-rank core, keep cartridges.

## 8. The visual side: cartridges as Braille text and QR codes

HS-OS treated a cartridge as something that should survive being copied as text or shown as an image, not only as a
binary file. Its codec (`src/hsos/cartridge.py`, `src/hsos_v2/cartridge_v2.py`) has four layers:

1. **Pack:** the int8 values (v1: `delta_s`; v2: sparse Butterfly angles, then zlib) plus a short SHA-256 tag.
2. **Protect:** Reed-Solomon over GF(2^8) with 64 parity bytes per 255-byte block (corrects up to 32 bad bytes per
   block), using the `reedsolo` package.
3. **Show as text:** every byte becomes one Unicode Braille cell, `chr(0x2800 + byte)`, 64 cells per row. All 256
   eight-dot patterns exist, so the mapping is exact in both directions. It is a rendering, not a compression: one
   glyph per byte. The file's magic bytes can be read in the first cells, for example `⡈⡓⡖⠲` is `HSV2`.
4. **Show as an image:** the protected bytes split into QR codes of 1,800 bytes each, error-correction level L, each
   tagged `HSOS:i/n:`.

The HS-OS integrity gate flipped every 10th Braille glyph of the whole packet (10%, spread evenly, so about 26 bad
bytes in each 255-byte block against a capacity of 32) and recovered the payload bit-exact, in both v1 (567,218 glyphs)
and v2 (328,411 glyphs). Burst damage larger than 32 bytes in one block was not tested, and the QR images were never
scanned back in: the recovery test ran on the Braille text.

The first three rows of the v2 code cartridge as HS-OS printed them:

```text
⡈⡓⡖⠲⠂⡀⠁⡸⢜⣬⢽⡙⢓⡥⡇⢒⠞⢖⡀⠭⢹⣝⡽⣋⠚⠎⡩⡆⡫⣶⡰⣞⡠⠜⡱⢑⠞⡤⣔⢋⠴⢤⡉⠏⣃⡵⠨⡊⡆⣁⡊⣖⡠⠛⣔⢘⡂⡷⡏⢡⣛⣔⡏⣧
⠧⣨⡟⠎⠲⣯⢾⣤⡒⠛⢠⠛⢻⢻⢇⡻⡄⢜⠬⢼⢰⠫⢾⡮⡔⣞⡻⣮⠹⢱⣸⠖⣡⡾⠼⠢⣾⢿⣏⣾⣱⣉⣟⡼⣻⢋⢯⢾⣹⣢⢛⢗⣿⣯⡗⢿⣽⣛⠯⣾⣉⠗⣟⡼
⣽⣪⢫⢗⢿⣽⣲⣥⣫⣗⢯⢾⣸⣺⣕⢗⢿⣾⣭⢷⣿⣏⢗⢿⣹⣕⣯⠾⠿⢹⠸⠹⣹⠏⡧⡍⡅⡅⡅⡅⡅⡅⡅⡅⣅⠧⢌⡵⡳⢣⣾⡌⣵⢗⣭⣱⢿⠎⢽⣃⣼⣔⣌⡋
```

And its QR export. The whole 320.71 KB cartridge needs 183 codes; the PNG shows only the first 9, so it is a preview
of about 5% of the cartridge, not the cartridge:

![HS-OS v2 code cartridge, first 9 of 183 QR frames](img/hsos_v2_cartridge_qr_preview.png)

EctoQuant did not carry the Braille and QR rendering into the format. What it kept is underneath: `.ecpl` stores the
same kind of int8 Butterfly angles, zlib-compressed, with detached RS(255, 191) parity, plus a CRC-32, a SHA-256 and
the base file's fingerprint. `python/ecqformat.py` uses the parity to **detect and locate** damaged blocks; it does not
correct them (HS-OS did, through `reedsolo`). Because the bytes are the same kind, the visual codec still applies, as
the next section shows.

## 9. Example: print a `.ecpl` cartridge as Braille

`experiments/origins/braille_cartridge.py` (standard library only) builds a toy cartridge with the real `.ecpl`
writer, prints it as Braille, reads it back, and damages it on purpose:

```text
python -B experiments/origins/braille_cartridge.py
```

Output (unchanged, from this repository on 2026-12-12):

```text
toy .ecpl: 449 bytes = 128 header + 193 zlib payload + 128 RS parity
as Braille: 449 glyphs in 8 rows of up to 64

⡅⡃⡐⡌⠁⠀⠀⠀⠃⠀⠀⠀⠁⠀⠀⠀⣁⠀⠀⠀⠀⠀⠀⠀⣝⠀⠀⠀⠀⠀⠀⠀⠧⢛⠬⡓⠦⣜⠥⣰⣲⢗⠭⣮⡸⠘⢏⢾⡬⡇⡧⢆⠜⠆⣲⣡⣉⢄⣙⡓⢕⠡⢷⣷
⡽⢽⡵⡴⡀⠀⣿⠀⢀⠀⠀⠀⠀⠀⠀⠀⡜⠋⢕⠷⢥⡬⢨⢝⢽⢍⠍⢂⣺⣆⡕⢓⡫⡗⡤⣇⡖⢢⠩⢰⣩⣥⢑⢰⡛⡁⠔⣹⡁⢣⢮⡋⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⡸⣚⡣⡤⡠⡠⢐⡥⣈⣍⡏⡉⣍⣑⣋⡉⢬⡌⠭⠪⣖⠳⠳⣖⣋⣍⠩⣐⡋⣉⠯⣏⢋⠯⠨⣊⣏⡢⡢⠄⢪⡡⠂⡢⠃⠠⣎⠗⡪⢶⡢⡐⢴⠍⢌⠊⣷⣐⠗⡸⡿⡡⣇⣊
⡥⠛⢎⠼⡠⠄⠉⢄⢹⣃⠅⠞⠲⠪⣙⢁⠄⣴⣸⣟⢝⣟⢾⡲⡹⠀⡐⢱⢁⣠⢇⢋⠻⡖⠭⡛⡿⣸⠾⢃⢂⠍⡈⡀⡟⣰⣽⡅⢈⡮⠆⠴⣝⠏⡜⢁⣶⡔⠫⣥⠥⣦⢦⠪
⡙⠩⢕⣤⡗⣪⠦⠕⠥⡦⣦⣤⢤⣪⢦⢤⣦⣦⠫⣩⠨⠕⡧⠃⡹⡀⢩⢼⣼⢼⡔⠝⢅⣄⢼⣴⢜⣔⡢⢅⣄⢢⡔⢅⡄⢅⣢⣌⢼⡔⢅⢂⣄⢒⢒⣔⢢⠼⢥⡚⠀⣳⢥⡑
⣝⠀⡞⢮⠕⠅⢱⠠⢀⡓⢇⡨⢪⢾⡕⣿⡒⣿⡣⢱⣑⢫⡆⣧⢋⣷⣥⡫⣰⣹⡆⣛⡛⣑⣉⡨⣢⣧⢎⡪⠛⣜⠥⢺⢽⡝⢀⢇⣆⠼⠅⣾⢭⢩⡎⡃⠮⣧⣬⡨⡥⡾⢎⠽
⢣⡑⠈⣺⢝⡜⠍⠁⠑⢜⢵⠕⠽⡌⡦⣞⣟⡣⡣⣙⠏⢏⢆⡭⠑⢕⡟⡎⠃⠈⢔⢘⣲⠎⡧⠂⡨⢰⢆⢊⢇⢉⡋⢯⢒⣣⣉⠨⠬⡛⢶⢆⠸⠄⠒⡻⠎⢴⢉⣧⠍⡭⠜⢘
⣬

1. Braille back to bytes: bit-exact True; accepted: 1 plate(s), RS bad blocks 0
2. one glyph changed (⡏ -> ⡎, payload byte 10): rejected: ecpl payload CRC-32 mismatch; RS blocks with nonzero syndromes 1 of 2
3. every 10th payload glyph changed (20 glyphs): rejected: ecpl payload CRC-32 mismatch; RS blocks with nonzero syndromes 1 of 2
```

How to read it:

- **Row 1 starts with the header.** `⡅⡃⡐⡌` is `ECPL`, the magic; the runs of `⠀` are zero bytes (version, counts).
  The base fingerprint and the hashes follow, then the zlib payload from glyph 129 on, then the parity.
- **Line 1:** the text is a lossless carrier. The bytes read back from the Braille pass every `.ecpl` check.
- **Line 2:** one changed dot in one glyph is enough to reject the file, and the RS syndromes point at the block.
- **Line 3:** the toy payload is 193 bytes, so it fills one 191-byte RS block plus 2 bytes in a second. All 20
  damaged glyphs land in the first block, and the check names that block only.

Write the Braille to a file with `--out toy_cartridge.braille.txt`; it pastes into a chat or an issue and reads back
bit-exact.

## 10. What EctoQuant kept and what it dropped

| from | idea | in EctoQuant | why |
|---|---|---|---|
| SCT | low-rank spectral factors (`U diag(s) V^T`) | dropped | pretrained weights are dense; HS-OS v1 (perplexity 49665) and the SCT probe (cosine 0.891 at best) both measured it |
| SCT, HS-OS v1 | orthonormal (Stiefel) structure | kept, as full-rank rotations | rotations keep every singular value, so they can be used without losing the model |
| HS-OS v1 | `delta_s` spectral cartridges, Mellin-scaled learning rate, superposition branches | not carried over | they belong to the low-rank lens that was dropped |
| HS-OS v2 | Hadamard + random-sign rotation before 3/4-bit quantization | kept (it is how the `.ecqf` weights are stored) | perplexity 8.332, then 8.0249 with GPTQ |
| HS-OS v2 | Butterfly phase plates as cartridges | kept, as `.ecpl` | 0/10 to 10/10 on a held-out skill; forgetting still open |
| HS-OS v2 | Reed-Solomon parity on cartridges | kept for detection; correction not implemented | `ecqformat.py` checks syndromes only |
| HS-OS v1, v2 | Braille text and QR images | not in the format; works on `.ecpl` bytes (section 9) | a carrier and a way to look at a file, not something the runner needs |
| HS-OS v3 | cross-layer shared dictionary | dropped | failed its gate at every compressing setting |
| HS-OS v3 | flat, aligned, hashed single file | kept and extended (`.hsos3` to `.ecqf`) | the bytes of `.ecqf` v1 are the `.hsos3` bytes |
| HS-OS v1 to v3 | gates fixed before running, failures reported as failures | kept | the same rule runs through `docs/results-20261204.md` |
| HS-OS v1 to v3 | PyTorch on CUDA as the runtime | replaced | MLX reference runner and native Metal runner on Apple silicon |
