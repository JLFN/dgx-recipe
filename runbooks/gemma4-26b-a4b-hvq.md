# Gemma-4 26B A4B hVQ — operator runbook (DGX Spark)

The contract is [recipes/gemma4-26b-a4b-hvq.yaml](../recipes/gemma4-26b-a4b-hvq.yaml);
this is the operator's account: the four context/row choices, the disk-KV
default, what a start looks like, and the edges.

## What the box serves

A text-only Gemma-4 26B A4B in the 13-bit hVQ payload, served by the `gemma4_vq`
family of `ds4-server`. The hVQ refit keeps the VQ release's container, tensor
inventory and kernels; it selects each routed expert's code indices and row
gains from that expert's input second moment, so only
`gemma4_vq.recipe_id` distinguishes the artifact. 30 layers, 25
sliding-window-1024 and 5 full-attention; 128 experts top-8; 25.2B parameters
total, 3.8B active, 7.29 GiB on disk. The release ships the assistant drafter
(0.58 GiB) and no vision tower.

`-m` points at the release **directory**, never at one part:

    /mnt/models/gemma-4-26b-a4b-hvq-gguf/
      release.json, files.json, config.json
      gemma4-hvq8-trunk.gguf          5.73 GB   12,176 tensors, resident
      gemma4-hvq8-embedding.gguf      1.48 GB        1 tensor,  ssd-rows
      gemma4-hvq8-mtp.gguf            0.62 GB       48 tensors, resident when enabled

## The four choices

The launcher's two axes are the window and the full-layer rows. The engine's
`--check-config` quote below was read on the reference Spark on 2026-11-30 with
engine ca18420d, MTP draft 2 and disk KV on.

| Shape | Context | Rows | KV per session | Engine plan | The record |
|---|---:|---|---:|---|---|
| `--ctx 256k --kv bf16` (default) | 262,144 | BF16 | 5.59 GiB | 17.70 GiB planned, 101.21 GiB left | 2K-128K 1,540.02 / 44.30; 128K 1,236.9 / 22.9; native prefill 929.37 |
| `--ctx 256k --kv fp8` | 262,144 | E4M3 | 3.10 GiB | 14.63 GiB planned, 104.01 GiB left | the 128K FP8 record is 1,354.26 / 44.06; 262K FP8 was not measured |
| `--ctx 128k --kv bf16` | 131,072 | BF16 | 3.09 GiB | 14.62 GiB planned, 104.18 GiB left | 128K frontier 1,236.9 / 22.9 |
| `--ctx 128k --kv fp8` | 131,072 | E4M3 | 1.84 GiB | 13.37 GiB planned, 105.49 GiB left | 128K frontier 799.2 / 21.5; 2K-16K 1,554.92 / 52.80 |

BF16 is the default because it prefills faster and 256K fits comfortably (a
6.41 GiB session beside the 7.29 GiB release). E4M3 halves the five full
layers' cache and costs prefill; it is the memory lever, not a speed win. The
128K FP8 lane loaded in 40 s and left 113,105 MB; the 256K BF16 lane loaded in
50 s and left 112,925 MB.

## Actions

    bash scripts/start-gemma4-26b-a4b-hvq.sh preflight
    bash scripts/start-gemma4-26b-a4b-hvq.sh verify       # all 3 part digests + tables
    bash scripts/start-gemma4-26b-a4b-hvq.sh --ctx 256k --kv bf16 check
    bash scripts/start-gemma4-26b-a4b-hvq.sh --ctx 256k --kv bf16 start
    bash scripts/start-gemma4-26b-a4b-hvq.sh --ctx 128k --kv fp8 start
    bash scripts/start-gemma4-26b-a4b-hvq.sh stop | status | logs | test | plan

`verify` is required before the first `start`: the launcher refuses to run
without a record matching the bytes. `check` opens the release and prices the
plan, no weights loaded; every action reads the same `release.json`, so the
same three parts serve all four choices. The default port is 8015 (8013 is the
VQ release, 8014 the DeepSeek 1017 hVQ).

The hVQ lane's qualified knobs are in the launcher: `DS4_GEMMA4_Q8_DOWN_TOK=32`
and `DS4_GEMMA4_DRAFTER_DEVICE=1`, with the VQ launcher's fast set and
`DS4_GEMMA4_PREFILL_CHUNK=2048`. MTP is draft 2 and needs the serial lane; the
launcher passes `--cont-width 0`. A banked start with the drafter is refused
rather than silently dropping drafts — the engine answered
`gemma4_vq MTP runs only on the serial lane` when only `--max-seqs 1` was
passed.

## Disk KV

On by default at `$HOME/models/gemma4-hvq/kv`, budget 32G:

    --kv-disk-dir $HOME/models/gemma4-hvq/kv --kv-disk-space 32G

The engine writes `K_pre` after the prefill and `K_turn` when the turn ends; a
restore tries `K_turn` first and falls through to `K_pre`, so the next turn
reuses the block the model just produced. The store logs a
`local-file-stat-v1` identity for the release directory, so another artifact's
state is not silently imported. The 11-item serving check covers the disk item
on this release (works 11, FAIL 0). `--no-kv-disk` keeps the KV in memory only;
the directory and budget are printed by `status` and `plan`.

A first smoke request of 28 prompt tokens is below the store's
`--kv-cache-min-tokens 512` default, so the directory legitimately stays empty
until a longer turn. The flag and the identity line are the proof that the lane
is wired; the serving check is the proof that the restore works.

## Evidence

The engine tree carries the records under `docs/benchmarks/` and `speed-bench/`:

- `gemma4-hvq-spark-128k-2026-11-29` — 2K-128K, BF16 rows, 1,540.02 / 44.30
  median of run means, 128K 1,236.9 / 22.9.
- `gemma4-hvq-spark-fp8-128k-2026-11-29` — 2K-128K, E4M3 rows, 1,354.26 /
  44.06, 128K 799.2 / 21.5.
- `gemma4-hvq-spark-fp8-16k-2026-11-30` — dedicated 2K-16K E4M3 campaign,
  1,554.92 / 52.80, peaks 1,647.5 at 8K and 60.6 at 4K.
- `gemma4-hvq-spark-native-262k-2026-11-30` — one process prefills the whole
  262,144-token window at 929.37 tok/s, writes the last row's 262,144-way
  distribution (argmax 21793 at -1.59375), a 6.41 GiB session beside the
  7.29 GiB release.

Every campaign is one fresh process per frontier, full prompt, zero reuse, 128
greedy tokens, MTP draft 2. The GB10 records sit inside the 300-2,200 MHz
policy; the 2K-16K FP8 campaign did not run its own clock sampler and says so.

## Limits

- The release repository carries two self-contained deploy lanes. The 12 GiB
  GeForce one is `deploy-linux-x86_64-sm89/`: an sm_89-only Linux x86-64
  `ds4-server` built against CUDA 13.3, `start.sh` with 128K FP8 and draft 2 as
  defaults, and its own requirements README. The Spark one is
  `deploy-linux-aarch64-sm121/`: the same tree with an aarch64 sm_121a binary,
  defaulting to the native 256K window with BF16 rows, draft 2 and disk KV. The
  x86-64 lane was verified on the RTX 4070 SUPER (14-second boot, 7,727 MiB of
  VRAM at 128K, correct answer); the aarch64 lane was verified on this Spark
  (18-second boot, ctx 262144, "Ready."). Neither binary is generic: each
  launcher prints the host architecture and the card's capability, and `start`
  refuses a mismatch.
- The native 262,144 frontier is prefill-only: a generated token would need
  position 262,145, outside `max_position_embeddings`. Decode at 262,144 total
  positions is impossible; the 128K records and the 78,412-token server run
  (30.9 tok/s with draft 2) cover generation below the window.
- E4M3 full-layer rows have no NLL or top-1 gate yet. The format moves logits;
  the records carry acceptance and generated text, not a quality verdict.
- The 4070 SUPER's FP8 lane stays the max 128K record; it is not a 2K-16K
  rerun. The 2K-16K E4M3 record is the Spark's.
- One ds4 model at a time: the engine takes a single global lock.
- The drafter is declared `present`, not qualified. The runtime check passes
  on GB10 (11 works, FAIL 0); the declaration stays the author's.
