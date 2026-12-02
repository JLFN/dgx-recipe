# Recipe: ERNIE 5.5 Flash Preview VQ on the DS4 CUDA engine

Baidu's 280B-A14B ERNIE 5.5 Flash Preview, post-trained for chat, thinking and
tool calls, through Baekpica's hVQ R13+8 conversion: 107.0 GB in 48 GGUF parts in
one release directory, the three DSpark draft blocks included, at the native
1,048,576-token context. Served by `ds4-dfm-rs` on port 8016.

- Contract: [`recipes/ernie55-flash-preview-vq.yaml`](../recipes/ernie55-flash-preview-vq.yaml)
- Launcher: [`scripts/install-ernie55-flash-preview-vq.sh`](../scripts/install-ernie55-flash-preview-vq.sh)
- Artifact: [`Baekpica/ERNIE-5.5-Flash-Preview-VQ-GGUF`](https://huggingface.co/Baekpica/ERNIE-5.5-Flash-Preview-VQ-GGUF) at `ea01bb25`
- Source checkpoint: `baidu/ERNIE-5.5-Flash-Preview-FP8` at `be26a1d0`
- Engine guide: [`docs/ernie55-vq.md`](https://github.com/Baekpica/ds4-dfm-rs/blob/c41caeec6f0ccc5e2441e557c12fa2d0a9056c0c/docs/ernie55-vq.md)
- Engine guide after PR 168: [`docs/models/ernie55-vq.md`](https://github.com/Baekpica/ds4-dfm-rs/blob/5a5eca535fa2079d129ba13c82694baadb009a00/docs/models/ernie55-vq.md)

## What this is, and what it is not

It is the operational half of the artifact: the exact 48-file set, the three
sizes that repeat across layers, the digest chain that separates this release
from any other ERNIE conversion, the launch shape that fits one GB10, and the
measured flags behind the author's numbers.

It is not a measurement of the author's sweep by this repository. The operational
record now includes the first Spark run on 2026-12-02: the 60-file fetch, a
48/48 digest verify, the engine build at `0b44e7d8`, `--check-config`, start and
one wire test. Those facts are under "First run on the reference Spark" below.
Every speed, memory and fidelity figure in the rest of this runbook is the
release author's, printed with the engine commit used.

The mechanism is worth one paragraph, because it explains why a 282 GB FP8
checkpoint fits a 128 GB box. Every routed expert matrix is cut into 8-weight
vectors along each row. A per-layer E4M3 codebook is shared by all 512 experts
and by gate, up and down, with one F16 gain per row. The first stage stores a
13-bit index; the second stores an 8-bit residual index, and the decode rule is
`w = g * (C1[i1] + C2[i2])`. hVQ fits both stages under the expert's input
second moment `H = D^(1/2) R D^(1/2)`: the 8-column blocks are assigned in order
and each block's error is fed forward into the columns not yet quantized, so
errors on correlated channels cancel in the expert's output instead of adding
up. The body stays at Q8_0; the token embedding stays BF16 in its own part.

## Artifacts

| Item | Value |
|---|---|
| Repository | `Baekpica/ERNIE-5.5-Flash-Preview-VQ-GGUF`, revision `ea01bb256530b6f78395cbc9cf825d1a1b5a18ac` |
| Payload | 106,970,491,648 bytes in 48 GGUF files (107.0 GB / 99.6 GiB) |
| Trunk experts | `layer-01`..`layer-42`: 9 x 2,121,171,328 (01-09) + 33 x 2,121,177,472 (10-42) = 89,089,398,528 bytes |
| DSpark experts | `layer-43`..`layer-45`: 3 x 2,121,153,152 = 6,363,459,456 bytes |
| Body | `body-nonexpert.gguf`, 9,121,691,008 bytes, Q8_0 |
| DSpark head | `dspark-q8_0.gguf`, 747,580,416 bytes |
| Embedding | `embed-tokens-bf16.gguf`, 1,648,362,240 bytes, BF16, read in 8 KiB rows |
| Manifest root | `release.json`, SHA-256 `fdd06779…` |
| Runtime | `ds4-dfm-rs`, `make cuda-spark`; speed table at `0b44e7d8` |
| Context | 1,048,576 native, from `config.json`; `-c` is never passed |
| Port | 8016 |

The pin is the card's "Final card" commit. Later commits to `main` edit the card
and its throughput chart only: the 48 payload digests at HEAD `5457b516` are the
pinned ones, checked against the Hub's file listing on 2026-12-02, and
`release.json` is byte-identical.

## Where the pieces go, and why

`--dir` (default `/mnt/models/ernie55-flash-preview-vq-gguf`) holds all 48
parts. `release.json` pins the allowed names and layout; the engine resolves
only the declared parts, and the launcher refuses an undeclared `.gguf` before
the engine sees it.

On the reference Spark the release now lives on `/mnt/models`, not the NVMe
root. The 107 GB copy sustained 150-190 MB/s, verify read it there in 226 s, and
a cold start took 260 s against 55-70 s on the NVMe root. The earlier 63.7 MB/s
figure from 2026-10-31 was a fetch-time measurement and did not hold for this
copy. The engine copies the 1.65 GB embedding to host memory after the weights
bind (`DS4_ERNIE55_EMBED_RESIDENT=1`, the default on this build), and the DSA
indexer keys, HCA entries and MLA latent stay resident, so after the load
nothing reads the directory while serving; the volume only changes cold-start
time.

`--state-dir` (default `$HOME/models/ernie55-flash-preview-vq`) holds the
verification record, the log, the pid file, the watchdog log and the disk-KV
store. The KV store is on by default at `<state-dir>/kv`; the engine's own
budget is 4,096 MB unless `--kv-disk-space-mb` is given.

## Quick start on the Spark

```bash
bash scripts/install-ernie55-flash-preview-vq.sh selftest    # no payload, no network
bash scripts/install-ernie55-flash-preview-vq.sh preflight
bash scripts/install-ernie55-flash-preview-vq.sh download    # 106.97 GB, resumable
bash scripts/install-ernie55-flash-preview-vq.sh verify      # 48 sizes + digests; writes the record
bash scripts/install-ernie55-flash-preview-vq.sh build       # clone/check out 0b44e7d8, make cuda-spark
bash scripts/install-ernie55-flash-preview-vq.sh check       # the engine's --check-config quote
bash scripts/install-ernie55-flash-preview-vq.sh start       # 0.0.0.0:8016
bash scripts/install-ernie55-flash-preview-vq.sh test
```

`install` runs the whole sequence and then starts. `plan`, `stop`, `status`,
`logs`, `test` and `selftest` round it out, and every path, port and knob is a
flag or an environment variable in the script header.

On the reference Spark, `~/start-ernie55.sh` and `~/stop-ernie55.sh` wrap these
two actions with the ERNIE engine tree and the NVMe KV path, in the same shape
as `~/start-deepseek41.sh` and `~/stop-deepseek41.sh`.

The download uses `hf` (or `huggingface-cli`) when one is installed and falls
back to resumable `curl` when it is not. The repository is public; no token is
required, and `HF_TOKEN` only raises the CDN rate limit.

## First run on the reference Spark, 2026-12-02

The box was `gx10-e1d2` (GB10, 121.6 GiB unified). The DeepSeek-V4.1-Flash-1017
hVQ on 8014 was stopped first, which took MemAvailable from 9,623 MB to 122,059
MB. The ERNIE release went to `$HOME/models/ernie55-flash-preview-vq-gguf`, and
the engine to `$HOME/ds4-dfm-rs-ernie`.

| Step | Result |
|---|---|
| Fetch | 60 files in 3m32s (48 payload parts plus 9 metadata files) |
| Verify | 48/48 payload digests and the seven metadata digests, 53s on NVMe and 226s after the move to `/mnt/models`; record written |
| Build | `make -j8 cuda-spark` at `0b44e7d8`, 306s, CUDA 13.0.88, Rust 1.100.0; `target/` removed |
| `--check-config` | passed in 24s; 116,961,919,744 bytes (108.929 GiB), `per_bank` 5,685,076,992, `mtp_state` 12,315,648, `scratch` 2,146,551,808 |
| Start | `/v1/models` answered in 55s from the NVMe root and 260s from `/mnt/models` |
| `/v1/models` | id `ernie`, `context_length` 1,048,576, `max_completion_tokens` 393,216, tools supported |
| Wire test | 32 prompt tokens, 12 completion tokens, content `OK`; first NVMe run 25.7 decode tok/s, after the move 17.2; `tok_per_step` 2.00 |
| Memory after load | 9,711 MB MemAvailable (121,957 MB before) |
| Disk | 100 GiB release on `/mnt/models`; 479 GB free there and 486 GB on the NVMe root after the NVMe copy was removed |

Two warnings are expected on this build. `ctx_unqualified` and `prompt_bound`
come from the engine's qualification table, which records only the 4K checklist;
`config.json` and `/v1/models` still report the native 1,048,576, and the server
allocates the 1M graph lazily. The author's 1M retrieval ran on his build; this
box has not repeated a 1M request. The wire test proves the API and the DSpark
path, not a throughput or long-context figure.

The old DeepSeek model can be brought back with
`bash ~/dgx-recipe/scripts/install-ds41-1017-hvq.sh start` after stopping ERNIE;
the engine takes one global lock.

## What the launcher proves

`verify` is the only action that reads the payload, and it is the gate `start`
enforces:

1. It asserts 48 exact sizes before hashing, so a truncated part is named
   without a 107 GB read.
2. It rejects an undeclared `.gguf` in the directory, the same condition the
   engine refuses at load.
3. It checks `release.json` against `fdd06779…`, the value the engine's own
   ERNIE campaign record calls the release manifest SHA-256.
4. It checks `config.json`, `tokenizer.json`, `tokenizer_config.json`,
   `generation_config.json` and the three chat-protocol Python files.
5. It runs `sha256sum -c` over all 48 payload lines, then writes a record keyed
   on the size and mtime of all 57 files.

`start` refuses to run without a record that still matches the directory. A
swapped part of the same size is caught by its mtime; a changed part is caught
by the next `verify`. The record lives in the state directory, so a first
`verify` against a hand-placed payload works even when `download` never ran.

`selftest` needs nothing on disk: it builds the 48 names, checks that the three
layer-size groups add to 106,970,491,648 bytes, checks the manifest's count,
uniqueness and 64-hex digests, and exercises the record's staleness rule on
zero-byte placeholders. It passed on 2026-12-02. On the Spark the same day,
`verify` hashed all 48 parts in 53 s and matched every published digest.

## Memory: the engine's quote, not the conversion budget

Two accountings exist, and they price different things.

| Plan | GiB | Shape |
|---|---:|---|
| Engine quote, 1M, DSpark, embedding resident | 108.929 | 99.624 shared + 5.295 bank + 0.011 draft + 1.999 scratch + 2.0 floor |
| The same without the resident embedding | 107.394 | 1.535 GiB less |
| Card's conversion budget | 110.16 | 4,096-row scratch and a 4 GiB floor |

The engine sees 117.2 GiB on a GB10, so the measured plan leaves 8.27 GiB. The
launcher defaults to `--mem-floor-gb 2` and `DS4_ERNIE55_PREFILL_CHUNK=2048`,
the row capacity both the 108.929 quote and the 2K-64K sweep use. It refuses to
start below 114,000 MB of MemAvailable and keeps a watchdog that stops the
server if availability stays below 2,500 MB.

The 5.295 GiB bank is the 1M cache contract: 37 HCA layers of BF16 compressed
rows plus a 128-token window and compressor state, six DSA layers of FP8 indexer
keys (132 B per token) and `fp8_ds_mla` latent (656 B per token). Disk KV holds
restorable session snapshots, not the live cache.

## The author's GB10 numbers

These are the card's, on one DGX Spark, with the engine commits named. They are
not this repository's measurements.

**2K-64K, two DSpark proposals, 64 greedy tokens per frontier, 2,048-row
chunks.** Mean prefill 1,169.98 tok/s and decode 22.96 tok/s at `0b44e7d8` (PR
168), from 1,027.36 / 20.48 at PR 165 and 1,166.07 / 22.70 at PR 167.

| Frontier | Prefill tok/s | Decode tok/s |
|---:|---:|---:|
| 2,048 | 1,042.64 | 25.77 |
| 4,096 | 1,218.94 | 21.24 |
| 8,192 | 1,212.79 | 23.75 |
| 16,384 | 1,202.81 | 19.59 |
| 32,768 | 1,181.88 | 24.01 |
| 65,536 | 1,160.81 | 23.40 |

Decode follows how many proposals each continuation accepts, so the frontiers
spread more than the builds. Plain decode averaged 19.92 tok/s and did not move
with the prefill work. A cold 2K story with 128 greedy outputs measured 20.18
plain and 23.67 with two proposals; the previous build's three-proposal lane
reached 21.35. On four short chats, plain / two / three proposals averaged
16.83 / 22.13 / 20.03, and at temperature 0.8 with top-p 0.95 the same four
averaged 16.30 plain and 21.55 with automatic DSpark.

A cold 1,048,512-token HTTP prompt returned the planted six-digit code near
token 349,493. The automatic two-proposal server prefilled at 284.9 tok/s and
delivered the first token after 3,681.2 s, keeping host memory available above
13.15 GiB. Two fresh target-only servers returned the code from 65,536-token
prompts at 584.4 and 584.9 tok/s. All three used zero cached tokens. A later
round measured 566.6 prefill tok/s on a fresh serial server at the native
allocation, so 284.9 is the DSpark automatic-mode figure and 566.6 is a later
run's, not the same measurement.

The HTTP checks passed 18 common chat and tool cases across Chat Completions,
Messages and Responses, buffered and streamed, including the client's result
turn; a separate streamed reasoning request also passed. On 320 teacher-forced
positions the original FP8 teacher measured mean next-token NLL 2.9685 and the
runtime 2.9313. Draft acceptance on fixed text measured 2.23, 2.59, 3.17 and
3.45 target tokens per verify at depths two, three, five and seven, the anchor
included.

## Fidelity: what the conversion costs

Teacher-forced against the original checkpoint's reference forward (BF16 math on
the exactly dequantized FP8 weights, FP32 routers and logits, written from the
official vLLM-ERNIE plugin), on a held-out set of 24 cases and 115,712 tokens.

| Configuration | Generated (15,585) | All positions (115,688) |
|---|---|---|
| VQ R13+8, no calibration data | KL 0.0261 / 94.6% | KL 0.3029 / 88.4% |
| **This release: hVQ R13+8 + Q8_0 body** | **KL 0.0195 / 95.0%** | **KL 0.2630 / 88.8%** |
| The same with the FP8 caches | KL 0.0199 / 95.1% | KL 0.2645 / 88.6% |

By region, this release reads WikiText-2 0.421 / 77.8%, web 0.116 / 86.6%,
math 0.134 / 88.4%, code 0.047 / 96.3%, chats 0.058 / 93.7%, tool calls and SWE
0.968 / 76.8%, and long documents 0.240 / 90.9%. Under `H`, gate/up error is
0.0238 and down 0.0322 with both stages, against 0.0576 and 0.0906 with the
13-bit stage alone. On the 21 layers scored both ways, feedback moved gate/up
from 0.1282 to 0.0597 and down from 0.1147 to 0.0926. Plain weight error rises
under hVQ because it is traded for output error.

The calibration set is 3,833,305 tokens in 883 rows, two thirds chat and
agentic text, with 68% of tokens in rows of 4,096 or more and 31% in 16K-56K
rows. The held-out set was reserved first. Of 21,504 backbone experts, one
received no calibration token and 42 fewer than 1,000; rare experts are shrunk
toward the layer statistics with a 4,096-token prior.

## The release directory is the trap

This artifact is not a split GGUF and not a single file. It is 48 independent
parts whose names the engine resolves from `release.json`. Three things follow:

- Do not rename or merge parts. `layer-07-experts.gguf` is a GVQ1 container for
  one layer, not shard 7 of a split.
- Do not leave another release's `.gguf` in the directory. The engine refuses
  an undeclared GGUF; `verify` refuses it earlier.
- Do not judge a part by its size alone. Layers 10-42 share one size, layers
  01-09 share another, and another ERNIE conversion can produce the same names
  at the same sizes. Only the digest identifies it.

The digest chain is `release.json` (`fdd06779…`) -> the 48 payload lines the
launcher carries -> each file. `verify` checks the root first, then every file,
then records the result.

## Client wiring

The served model id is `ernie` (the card's `--model-id`), not the repository
name. An open-grok entry must set `model = "ernie"`; the section name is free.
Replace `<spark-ip>` with the Spark's LAN address.

```toml
[model."ernie-5.5-flash-preview-vq"]
model = "ernie"
name = "ERNIE 5.5 Flash Preview VQ (DS4 Spark)"
base_url = "http://<spark-ip>:8016/v1"
api_backend = "chat_completions"
api_key = "dummy"
context_window = 1048576
max_completion_tokens = 32768
supports_images = false
supports_reasoning_effort = true
reasoning_effort = "high"
```

The model has no vision tower. Thinking is on by default in the chat protocol;
`reasoning_effort` is low, medium or high. The server returns reasoning in
`reasoning_content` and a parsed function request in `tool_calls`; a tool result
goes back as a `tool` message under the same call ID. `generation_config.json`
ships temperature 1.0, top_p 0.95 and `do_sample: true`; send sampling
explicitly when a client would otherwise impose its own.

## Troubleshooting

**The build fails on the sm_121a target.** The author's GB10 numbers used CUDA
13.5.37. `preflight` reports the `nvcc` it finds and warns when it is older than
13.5; an older toolkit may not emit the `sm_121a` SASS the ERNIE kernels need.
Upgrade the toolkit or use a build the author already produced.

**The load looks hung.** The first start reads and hashes 107 GB before it binds
the device weights, then copies 107 GB to the GPU and the 1.65 GB embedding to
host memory. On the NVMe root the author reports a resident server, not a
per-request wait; on a slow USB volume the same read is tens of minutes. The
launcher waits up to 1,800 s for `/v1/models` and prints the last 40 log lines
when it gives up; the log is `<state-dir>/ernie55.log`.

**`start` refuses over the record.** Run `verify`. It is the only action that
proves the bytes; `download` cannot write the record because it does not hash.

**`--check-config` quotes more than 108.929 GiB.** Check
`DS4_ERNIE55_PREFILL_CHUNK`. The launcher exports 2048, the value the quote
uses; a larger-than-expected number usually means the engine kept the embedding
resident in a different place in its accounting, or the chunk is not what was
asked for.

**A second model will not start.** The engine takes one global lock. Stop the
other `ds4-server` first; `--allow-shared` only overrules the launcher's probe,
not the engine's lock.

**The server answers but decode is slow.** Confirm the drafter is on:
`--mtp-mode auto` is the default, and two banks (`--max-seqs 2`) use the target
alone. Read the start line the launcher prints; it names the mode and the chunk.

## Limits

- 2.6 bits per routed-expert weight is lossy. Long free generation, agentic runs
  and 1M-token retrieval are outside the teacher-forced comparison.
- The teacher is the vLLM-ERNIE plugin's reference forward, not a matched
  per-layer comparison with the original vLLM kernels.
- The source was trained with W4A8 experts and served by Baidu with MXFP4; this
  conversion starts from the FP8 edition and runs BF16 activations.
- hVQ is fitted to a two-thirds chat and agentic mix. It is ahead of plain VQ at
  generated positions and behind on raw documents.
- `t`, damping and the shrink come from the DeepSeek-V4.1 pilot, not a sweep on
  this model; the second moments use half the calibration set per layer.
- No Q4_K speed body and no MXFP4 indexer keys were built.
- The custom GVQ1 format needs `ds4-dfm-rs`. llama.cpp, Ollama and Transformers
  cannot read it.
- The native 1,048,576-token prompt is a batch job, not an interactive one: the
  author's cold retrieval took 3,681.2 s to the first token.
- The `0b44e7d8` build's qualification table records only a 4,096-token
  context, so `--check-config` and `start` print `ctx_unqualified` and
  `prompt_bound` even though `config.json` and `/v1/models` report 1,048,576.
  The native 1M is configured but has not been re-proven on this box.
- The first on-box wire test is 32 prompt tokens and 12 completion tokens. It
  proves the API and the drafter path, not a throughput or long-context figure.
- The card's quick start pins `c41caeec` while its speed table pins `0b44e7d8`.
  This launcher pins the latter; the artifact serves on either, at the older
  rates on the older build.

## Sources

- Model card and throughput section: `Baekpica/ERNIE-5.5-Flash-Preview-VQ-GGUF`
  at `ea01bb25`, fetched 2026-12-02.
- Release metadata: `release.json`, `memory-budget.json`, `config.json`,
  `generation_config.json` and `SHA256SUMS` at the same revision.
- Engine guide and memory quote: `docs/ernie55-vq.md` at `c41caeec`; the
  resident-embedding and 108.929 GiB quote from the r4 evidence commit
  `5a5eca53`, whose meta file also names `release.json`'s digest.
- Speed CSV and run conditions:
  `speed-bench/gb10_spark_ernie55_hvq_0b44e7d8_dspark2.csv` and `.meta.txt` at
  `5a5eca53`; the commit's parent is `0b44e7d8`.
