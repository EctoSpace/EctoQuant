# EctoQuant v1 Format Specification

Status: draft 1 (2026-12-01). Covers two file types:

* `.ecqf`: EctoQuant base model (quantized weights, tensor table, module descriptors, provenance).
* `.ecpl`: EctoQuant Butterfly Phase Cartridge (a small, checksummed set of phase-plate angles applied on top of one specific `.ecqf` base).

Conventions: all integers and floats are little-endian. All offsets are absolute byte offsets from the start of the file. "SHA-256" is FIPS 180-4. "CRC-32" is the ISO-HDLC / zlib polynomial (`zlib.crc32`). Row-major (C order) tensors. Words "MUST", "SHOULD", "MAY" are as in RFC 2119.

## 0. Design goals

1. **Zero-reconversion wrap of HS-OS v3.** An `.ecqf` keeps every tensor at exactly the same absolute offset as the source `model.hsos3`. Wrapping only rewrites the 128-byte header and appends a manifest trailer, so on APFS the wrap can be an O(1) copy-on-write clone (one patched page plus the trailer), and every byte of tensor data is provably identical to the source.
2. **mmap first.** Tensors are 128-byte aligned. Native runners mmap the whole file and bind the tensor region to GPU buffers without copies (see section 7).
3. **Self-describing and verifiable with the Python standard library alone** (`struct`, `json`, `hashlib`, `zlib`).

## 1. `.ecqf` file layout

```
[0, 128)                     ECQF header (section 2)
[128, data_end)              tensor region, byte-identical to model.hsos3[128:]
[manifest_offset, +nbytes)   manifest trailer, UTF-8 JSON (section 4)
[.., file_size)              zero padding to a multiple of 128
```

`data_end` and `manifest_offset` are multiples of 128. `manifest_offset == data_end`.

## 2. `.ecqf` header (128 bytes, struct `<4sHHIIQQQQQQ32s32s`)

| off | type | field |
|---|---|---|
| 0 | char[4] | magic `ECQF` |
| 4 | u16 | version major = 1 |
| 6 | u16 | version minor = 0 |
| 8 | u32 | alignment = 128 |
| 12 | u32 | flags (bit 0: tensor region is byte-identical to an HS-OS v3 source; others 0) |
| 16 | u64 | tensor count (MUST equal `len(manifest["tensors"])`) |
| 24 | u64 | data offset = 128 (offset of the first tensor) |
| 32 | u64 | data end (end of tensor region, 128-aligned) |
| 40 | u64 | manifest offset (= data end) |
| 48 | u64 | manifest byte length (exact JSON length, no padding) |
| 56 | u64 | total file size in bytes |
| 64 | u8[32] | SHA-256 of the canonical tensor table (section 3.1) |
| 96 | u8[32] | SHA-256 of the manifest trailer bytes exactly as stored |

The canonical tensor table hash is identical to the one stored at header offset 40 of the source `model.hsos3`, so an `.ecqf` and its HS-OS v3 source share a single model fingerprint, called the **base fingerprint** below.

## 3. Tensor table

`manifest["tensors"][name] = {"dtype", "shape", "offset", "nbytes"}`.

| dtype | bytes | meaning |
|---|---|---|
| `u32` | 4 | packed quantized words |
| `i32` | 4 | signed int |
| `f16` | 2 | IEEE 754 half |
| `bf16` | 2 | raw u16; float32 bits = `u16 << 16` |
| `f32` | 4 | IEEE 754 single |
| `i8` | 1 | signed int |
| `u8` | 1 | bytes / bitmasks |

Validity rules (an inspector MUST check all of them):

* `offset % 128 == 0` and `offset >= 128`.
* `nbytes == prod(shape) * itemsize(dtype)`.
* `offset + nbytes <= data_end`.
* Sorted by offset, tensors do not overlap; the gap between consecutive tensors is `< 128` bytes and every gap byte is zero.
* Bytes from the end of the last tensor to `data_end` are zero.

### 3.1 Canonical tensor table hash

`SHA-256( json.dumps(manifest["tensors"], sort_keys=True, separators=(",", ":")).encode("utf-8") )`.

### 3.2 Content-bound fingerprint (proposed for v1.1)

In v1 a table entry holds layout only (`dtype`, `shape`, `offset`, `nbytes`), so two files with the same layout and
different weights share a base fingerprint, and a cartridge trained on one would load into the other. This happened in
practice: a same-shape requantization (`experiments/requant/build_v2.py`) kept v1's fingerprint.

v1.1 adds `"sha256"`, the lowercase hex SHA-256 of the tensor's `nbytes` bytes, to every table entry. Because the
canonical hash in 3.1 covers the whole table, the base fingerprint then binds to the weights. Compatibility: v1
readers already ignore unknown keys and compute 3.1 over the table as stored, so they load v1.1 files unchanged, and a
v1.1 file refuses every v1 cartridge. A v1.1 inspector MUST verify each per-tensor hash when it is present. Files
written by `build_v2.py` already carry these hashes; the shipped v1 file does not, and keeps its fingerprint (and its
cartridges) as long as it is not rewritten.

## 4. Manifest trailer

A UTF-8 JSON object. It is the HS-OS v3 `manifest.json` (keys `format`, `version`, `architecture`, `model_id`, `hf_architecture`, `text_config`, `group_map`, `shared_groups`, `rademacher`, `modules`, `tensors`) with one added key, `ecqf`:

```json
"ecqf": {
  "spec": "EctoQuant v1.0",
  "wrapped_by": "ectoquant-py wrap_ecqf.py <version>",
  "created_utc": "2026-12-01T00:00:00Z",
  "source": {
    "format": "hsos3",
    "version": 1,
    "file_bytes": 14085117056,
    "header_sha256": "<hex SHA-256 of the 128-byte hsos3 header>",
    "tensor_region_sha256": "<hex SHA-256 of bytes [128, data_end), or null if not computed>"
  },
  "provenance": {
    "model_id": "Qwen/Qwen3.8-27B",
    "hf_revision": null,
    "hf_revision_note": "not recorded by the HS-OS v3 converter",
    "base_fingerprint": "<hex canonical tensor table SHA-256>",
    "quantization": { "...": "copied from hsos_v3_metadata.json (mlp, attention, lm_head, embed_tokens, gate)" },
    "sidecar_sha256": { "config.json": "<hex>", "tokenizer.json": "<hex>", "tokenizer_config.json": "<hex>" }
  }
}
```

`hf_revision` MUST be `null` unless the commit hash of the source Hugging Face snapshot is actually known. Writers MUST NOT synthesize it.

Readers MUST ignore unknown keys. The manifest trailer is covered by the header SHA-256 at offset 96; the tensor table inside it is additionally covered by the base fingerprint at offset 64.

Tokenizer and chat-template files are not embedded in v1. They travel as sidecars and are pinned by `provenance.sidecar_sha256`. A sidecar folder is any directory that holds them. It defaults to the `.ecqf`'s own directory, or the caller names it, for example `sidecars/qwen3.8-27b/` in the reference repository. Readers MUST verify the pinned hashes at load time and MUST refuse to load when either of the following holds:
* a sidecar the reader consumes is missing, not pinned, or does not match its pin;
* any other pinned sidecar present in the folder does not match.

A model without `sidecar_sha256` cannot be used with sidecars until it is re-wrapped.

## 5. Module descriptors (`manifest["modules"][name]`)

Names are Hugging Face `Qwen3_5ForCausalLM` keys. Every descriptor has a `type`.

* `dense`: `{tensor}`. The parameter as stored (bf16 norms, `conv1d`, `A_log`, `dt_bias`, `in_proj_a`, `in_proj_b`, `q_norm`, `k_norm`).
* `int8_embedding`: `{num_embeddings, embedding_dim, weight_q (i8 [V, d]), weight_scale (f16 [V, 1])}`. Row `t` is `weight_q[t] * weight_scale[t]`.
* `qlinear`: `{out, in, bits (3 | 4), group_size (128), block_size, rademacher_seed, qweight, scales, zeros, phase_theta (tensor name or null), phase_strides, layer, group}`. Computes `y = x @ W^T`, no bias:
  1. `s = signs(in, rademacher_seed)` (section 5.2); `x1 = x * s`.
  2. Split `x1` into `in / B` blocks, `B = block_size`; each block `v` becomes `v @ H_B`, Sylvester `H_B[i][j] = (-1)^popcount(i & j) / sqrt(B)` (symmetric, orthonormal).
  3. Butterfly phase plate `x3 = Bp(theta)(x2)` (section 6). Identity when theta is all zero.
  4. `y = x3 @ deq(W_rot)^T` (section 5.1).
* `shared_mlp`: reserved for cross-layer shared dictionaries (G > 1). Unused when `group_map.G == 1`.

Decoder MLP is SwiGLU: `down(silu(gate(x)) * up(x))`.

### 5.1 Packing and dequantization

`qweight` is u32 `[out, words]`; `scales`, `zeros` are f16 `[out, in / group_size]`.

* 4-bit: `words = in / 8`. Column `c` is `(qweight[r][c / 8] >> (4 * (c % 8))) & 0xF`.
* 3-bit: `words = 3 * in / 32`. Columns `32k .. 32k+31` live in words `3k, 3k+1, 3k+2`; with `X = w0 | w1 << 32 | w2 << 64`, column `32k + j` is `(X >> 3j) & 7`. Columns j = 10 and j = 21 straddle words.
* `deq[r][c] = q[r][c] * scales[r][c / gs] + zeros[r][c / gs]`, in float32 (asymmetric; `zeros` is the dequantized value of code 0).

### 5.2 Rademacher signs

`manifest["rademacher"]` lists `{dim, seed, tensor}`. Tensor `rademacher.{dim}.{seed}` is u8 `[ceil(dim / 8)]`, LSB first: bit `i = (byte[i >> 3] >> (i & 7)) & 1`; bit 1 means `s[i] = -1`, bit 0 means `s[i] = +1`. Stored masks are authoritative and are never regenerated from the seed.

## 6. Butterfly phase plate `Bp(theta)`

`theta` is f32 `[S, in / 2]`, `S = len(phase_strides)`. For stage `k` with stride `t`, view the vector as `[in / (2t), 2, t]` with halves `a = [:, 0, :]`, `b = [:, 1, :]`. Pair index `p = g * t + u`; `c = cos(theta[k][p])`, `s = sin(theta[k][p])`; `a' = c*a - s*b`, `b' = s*a + c*b`. Stages run in order. `lm_head` has no plate. `cos` and `sin` are evaluated in float32. (Checked against the upstream torch implementation `apply_givens_butterfly` in `hsos_v2/butterfly_layer.py`; the HS-OS v3 numpy reader only covers theta = 0.)

Effective theta at runtime = base theta (from `.ecqf`, `phase_theta` tensor) + cartridge delta (from `.ecpl`, section 8), or base theta alone when no cartridge is loaded.

## 7. Native loading (informative)

On Apple Silicon (16 KiB VM pages) a runner `mmap`s the file read-only, page-aligns each GPU binding window down to 16 KiB, and wraps it with `newBufferWithBytesNoCopy:length:options:MTLResourceStorageModeShared deallocator:nil`, passing the tensor's offset within the window as the kernel buffer offset. Tensor alignment of 128 bytes satisfies Metal's buffer-offset requirements for all dtypes used here.

## 8. `.ecpl` Butterfly Phase Cartridge

### 8.1 Layout

```
[0, 128)                       ECPL header (8.2)
[128, 128 + payload_nbytes)    stored payload (zlib-compressed if flag bit 0)
[.., + rs_parity_nbytes)       detached Reed-Solomon parity (if flag bit 1)
```

### 8.2 Header (128 bytes, struct `<4sHHIIQQ32sIHHQ32sI12s`)

| off | type | field |
|---|---|---|
| 0 | char[4] | magic `ECPL` |
| 4 | u16 | version major = 1 |
| 6 | u16 | version minor = 0 |
| 8 | u32 | flags: bit 0 payload is zlib-compressed; bit 1 RS parity present |
| 12 | u32 | plate count |
| 16 | u64 | stored payload byte length |
| 24 | u64 | raw (uncompressed) payload byte length |
| 32 | u8[32] | base fingerprint of the `.ecqf` this cartridge binds to (section 3.1) |
| 64 | u32 | CRC-32 of the stored payload |
| 68 | u16 | RS parity symbols per block `nsym` (0 if none; v1 writers use 64) |
| 70 | u16 | RS block length `n` (255) |
| 72 | u64 | RS parity byte length |
| 80 | u8[32] | SHA-256 of the raw (uncompressed) payload |
| 112 | u32 | CRC-32 of header bytes `[0, 112)` |
| 116 | u8[12] | reserved, zero |

A loader MUST refuse a cartridge whose base fingerprint differs from the loaded `.ecqf` / `.hsos3`.

### 8.3 Raw payload

```
u32 plate_count
repeat plate_count times, sorted by module name (UTF-8 byte order):
  u16 name_len, u8[name_len] module name (a qlinear key, e.g. "model.layers.3.self_attn.q_proj")
  u8  num_stages S
  u32 stride[S]                 MUST equal the module's phase_strides
  u32 half_dim                  MUST equal in / 2
  f32 scale                     delta_theta = q * scale
  i8  q[S * half_dim]           row-major [S, half_dim]
u32 meta_len, u8[meta_len] UTF-8 JSON metadata (name, created_utc, training notes; MAY be "{}")
```

A module absent from the cartridge keeps its base theta. Unknown module names MUST be rejected.

### 8.4 Integrity

* CRC-32 (stored payload) and SHA-256 (raw payload) are mandatory and MUST be verified before use.
* Detached RS parity (optional, flag bit 1): the stored payload is split into consecutive chunks of `k = n - nsym` bytes (191 for nsym 64; the last chunk may be shorter). Each chunk is encoded as a systematic RS(n, k) codeword over GF(2^8) with primitive polynomial `0x11d`, generator `2`, first consecutive root `fcr = 0` (the `reedsolo` defaults); only the `nsym` parity bytes are stored, chunk after chunk. A short last chunk is encoded as a shortened code (zero-padded at the front). Each block corrects up to `nsym / 2` byte errors. Decoders without RS support still detect corruption through CRC-32 and SHA-256.

### 8.5 Size budget (informative)

Qwen3.8-27B has 400 plated `qlinear` modules with strides `(64, 1)`, a total of 2,899,968 angles. A dense int8 cartridge is therefore about 2.9 MB raw. The EctoQuant v1 target is **320 KiB (327,680 bytes) per full-model cartridge**, a compression budget reached with top-k sparsified deltas + int8 + zlib (the HS-OS v2 cartridge codec states a target of about 150 to 350 KB for 27B; that figure is not a measurement).

Sizes measured with `ecqformat.build_ecpl` on the real 400-plate geometry, uniformly random kept positions and random nonzero int8 values (a worst case for zlib; trained top-k deltas that cluster compress better):

| angles kept | with RS(255,191) parity | without RS |
|---|---|---|
| 1 % | 133.0 KiB | 99.6 KiB |
| 2 % | 227.3 KiB | 170.2 KiB |
| 3 % | 311.4 KiB | 233.3 KiB |
| 5 % | 461.4 KiB | 345.6 KiB |

So the 320 KiB budget holds up to about 3 percent kept angles with RS parity, or about 4.5 percent without. RS parity adds 64 bytes per 191 (+33.5 percent). The format itself has no size limit; decoders MUST accept any size. The identity cartridge (all deltas zero, with RS) is 10,830 bytes.

## 9. Compatibility with HS-OS v3 `.hsos3`

Readers SHOULD accept a raw `model.hsos3` + sibling `manifest.json` as an `.ecqf` equivalent:

| | `.hsos3` | `.ecqf` |
|---|---|---|
| magic | `HSOS3\0\0\0` (8 bytes) | `ECQF` (4 bytes) |
| header struct | `<8sIIQQQ32s56s` | `<4sHHIIQQQQQQ32s32s` |
| tensor region | `[128, file_size)` | `[128, data_end)`, byte-identical |
| manifest | sidecar `manifest.json` | embedded trailer |
| base fingerprint | header offset 40 | header offset 64 (same value) |
