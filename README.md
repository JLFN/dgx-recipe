# dgx-recipe

Custom inference recipes for the NVIDIA DGX Spark (GB10, SM121, aarch64, 121.6 GiB
unified memory). One recipe per directory entry, each one carrying the exact
artifact list, the launcher, and the measured evidence behind its settings.

Fifteen artifacts are covered, each with a contract, a runbook and a launcher:

| Artifact | Size | Context | Port | State |
|---|---|---:|---:|---|
| Qwen3.8-Flash-Next Uncensored Q5 SSD-PLE + FP8 sidecar | 134.48 GB | 196,608 (two banks) | 8003 | Verified here 2026-09-26 |
| Prism Ternary Bonsai 2 27B (`qwen35`) | 6.71 GiB | 262,144 (one serial lane) | 8005 | Verified here 2026-10-01 |
| YoungAi DeepSeek-V4.1-Flash | 113.6 GB + 203 GB tables | 1,048,576 | 8006 | Third-party artifact; committed here with its numbers unmeasured, and its recipe predates the 2026-10-17 volume split |
| GLM-5.3-Flash VQ, Q4_K nonexpert v3 | 71.96 GiB | 1,048,576 (two banks) | 8007 | Verified here 2026-10-17 |
| YoungAi DeepSeek-V4.1-Flash-1017 (VQ, five sidecars) | 317.8 GB | 1,048,576 | 8008 | Fetched and assembled on the box 2026-10-18; never loaded, nothing measured |
| GLM-5.3-Flash Uncensored VQ, R13+8 (Q4_K nonexpert v3) | 94.49 GB | 1,048,576 (one bank) | 8009 | The all-R13 revision was loaded and served here on 2026-10-17; the 19-layer revision needs a 17.2 GB refetch over it and nothing about it has been loaded |
| DeepSeek-V4.1-Flash-1017 UNCENSORED VQ | 317.6 GB | 1,048,576 | 8010 | Fetched and assembled on the Spark 2026-10-18; never loaded, nothing measured |
| MiniMax-M3.1-Flash VQ (428B MoE, R13+8 on 20 layers) | 115.53 GB | 524,288 (native 1,048,576 available) | 8011 | Fetched on the Spark 2026-10-26 and the payload's digests check out; not yet loaded. Every speed and quality figure is its author's |
| MiniMax-H3 video (diffusion transformer, soundtrack included) | 288.10 GB | not applicable (no context) | 8090 | Checkpoint complete on the Spark 2026-10-24, host built and started there 2026-10-27, wire proven; no clip rendered yet and no number of its own |
| MiMo-V2.6-Flash UNCENSORED VQ (309B MoE, 15B active, 53 parts) | 98.52 GB | 1,048,576 (one serial lane) | 8012 | Fetched on the Spark 2026-10-31 into a loose directory; not yet laid out, verified, loaded or timed |
| Gemma-4 26B A4B VQ (R13+8, `gemma4_vq`) | 9.95 GiB | 262,144 (two banks) | 8013 | Loaded and serving here 2026-11-07 on the two-bank lane; its speed figures are the artifact card's, measured outside this box's clock policy |
| Gemma-4 26B A4B hVQ (13-bit, `gemma4_vq`) | 7.29 GiB | 262,144 (one serial lane) | 8015 | The hVQ refit of the VQ release; the launcher chooses 128K or 256K, BF16 or FP8 full-layer rows, keeps disk KV, and runs MTP draft 2 on the serial lane. Records on this Spark: 2K-128K BF16/FP8, 2K-16K FP8 and the native-262K prefill |
| DeepSeek-V4.1-Flash-1017 hVQ (VQ experts refit with error feedback) | 317.6 GB | 1,048,576 | 8014 | Fetched and verified on the Spark 2026-11-13 (verification record and KV checkpoints present); the model artifacts were removed 2026-12-14 to make room for 1214. The author measured this artifact on his own GB10: KL 0.247 against 0.302 for VQ, prefill 1,662 tok/s median after PR #147/#149, decode 32.5 |
| ERNIE 5.5 Flash Preview VQ (280B-A14B, R13+8 hVQ, DSpark drafter) | 107.0 GB | 1,048,576 | 8016 | Fetched, verified, built and serving here 2026-12-02, release on `/mnt/models`; verify 226s and cold start 260s, decode unchanged. First wire test 17.2-25.7 decode tok/s with two DSpark proposals. The engine warns its 4K qualification table does not cover the native 1M; a 1M request has not been repeated |
| DeepSeek-V4.1-Flash-1214 VQ (hVQ recipe, 40-part base, 1214 Engram) | 317.6 GB | 1,048,576 | 8017 | Payload published on the Hub 2026-12-15 at `bf762e52`; fetched on the Spark 2026-12-15 (40 parts, vision sidecar, both Engram tables), not yet assembled, verified or loaded |

The path each launcher uses follows one rule, measured rather than assumed: the
base GGUF is read once at load and then stays resident, so it can sit on the roomy
953 GB volume, while everything read while the server runs — n-gram tables and PLE
sidecars on every token that needs them, the vision tower on the first image after
a cold start or an eviction — stays on the fastest device. On the reference Spark
that is `/mnt/models` for the base and NVMe for the rest, which is why
`ds41_install.sh` carries `--gguf-dir` and the Qwen launcher carries
`PLE_FP8_DIR`.

ERNIE 5.5 is the case that moved back. Its 107 GB is read once at load, and after
the engine copies the 1.65 GB embedding resident nothing reads the directory
while serving. On the reference Spark the copy sustained 150-190 MB/s, verify
read it from `/mnt/models` in 226 s, and a cold start took 260 s against 55-70 s
from the NVMe root. The 63.7 MB/s figure measured on 2026-10-31 was a fetch-time
measurement and did not hold for this copy, so the release now lives on
`/mnt/models`; only the cold-start time changes.

The MiniMax-M3.1-Flash VQ recipe is the case where the engine will not let that rule
be followed completely, and it is worth naming rather than hiding: this artifact is
one directory of 61 independent GGUF parts, the engine reads every part as a filename
inside that directory, and it refuses a directory holding a GGUF the release does not
declare. So the 103.69 GiB that is copied to the device once at load and the 3.90 GiB
the server reads while it runs — the token table one row per token, the vision tower
whole per image — live in the same directory on the roomy volume, and only the K/V
tier, an unlinked `O_DIRECT` file the model's own MSA indexer addresses block by block,
is steered to the NVMe with `DS4_KV_OFFLOAD_DIR`. Its size follows the served context,
which is why the launcher serves 524,288 tokens, the author's own configuration for a
128 GB host — his guide names the 512K DSpark and 1M shapes as the two that fit such a box
and calls the second's 114.75 GiB peak not safe there. `--ctx 131072` (no tier file at all)
and the native 1,048,576 (33.75 GiB) are the alternatives.

The GLM-5.3 VQ releases are the edge case worth naming, because they look like
they contradict it: decode touches all 72 GiB of weights on every token, and they
still belong on the roomy volume. The load stages the whole payload into the device
cache once — 71.96 GiB of tensor spans in 9.862 s on the box — and nothing reads
the file again, so the volume's speed stops mattering after the first minute. The
same reasoning does not extend to the n-gram tables and PLE sidecars above, which
are read in rows for the life of the server. Nothing in this repository uses the
engine's `--ssd-streaming` expert cache, and the GLM-5.3 VQ family cannot: that
path requires a single-shard, non-VQ artifact.

## What is in this repository

- `recipes/` - one contract per artifact: the artifact list with sizes and digests, the launch shape, the engine's memory quote, the client wiring, and an explicit list of what is and is not measured.
- `runbooks/` - the operator's account: why the non-obvious flags are on the command line, what a start actually looks like in the log, the limits, and troubleshooting.
- `scripts/` - one launcher or installer per artifact, plus `bank-budget.sh` for sizing banks and context from the engine's own quote and `selfcheck.sh` for the launch-path checks.
- `docs/` - the long-form usage guide for the largest recipe.
- `qa-evidence/` - the QA report for the unit that introduced the budget tool.

Ports are assigned one per artifact so no two launchers argue: 8000 the V4.1 port
deployment, 8003 Qwen3.8, 8005 Bonsai, 8006 YoungAi V4.1, 8007 GLM-5.3 VQ, 8008
YoungAi DeepSeek V4.1 Flash 1017, 8009 GLM-5.3 Uncensored VQ, 8010 DeepSeek
V4.1-Flash-1017 Uncensored VQ, 8011 MiniMax-M3.1-Flash VQ, 8012 MiMo-V2.6-Flash UNCENSORED VQ,
8013 Gemma-4 26B A4B VQ, 8014 DeepSeek-V4.1-Flash-1017 hVQ,
8015 Gemma-4 26B A4B hVQ, 8016 ERNIE 5.5 Flash Preview VQ,
8017 DeepSeek-V4.1-Flash-1214 VQ
and 8090 MiniMax-H3 video. Only one ds4 model can be resident at a time whatever the port says,
because the engine takes a single global lock; MiniMax-H3 is a separate process
tree over the same GPU, so it is one job at a time by the same reasoning, not by
the same lock.

The first two, verified end to end on a single Spark. Starting with the first,
verified on 2026-09-26:

**Qwen3.8-Flash-Next Uncensored (Q5 SSD-PLE) with the FP8 E4M3FN PLE sidecar**,
served by the `ds4-server` Rust host from the `Baekpica/ds4-dfm-rs` fork, at
196,608 tokens of context in the model card's two-bank shape, with a one-bank
262,144 mode, on port 8003.

- Recipe contract: [`recipes/qwen-38-uncensored-fp8-ple-ds4.yaml`](recipes/qwen-38-uncensored-fp8-ple-ds4.yaml)
- Full usage guide: [`docs/USAGE.md`](docs/USAGE.md) - install, shapes, log levels, the HTTP API, vision, benchmarking, memory, troubleshooting, and an honest list of what is verified and what is not
- Runbook: [`runbooks/qwen-38-uncensored-fp8-ple-ds4.md`](runbooks/qwen-38-uncensored-fp8-ple-ds4.md)
- Launcher: [`scripts/start-qwen38-uncensored-fp8.sh`](scripts/start-qwen38-uncensored-fp8.sh)

The second is **Prism Ternary Bonsai 2 27B (family `qwen35`)**, on the same
engine, native (no Docker), at the artifact's declared 262,144 context in the one
lane this family serves, on port 8005. It is the reason this repo now carries a
memory-budget tool: the model is 6.71 GiB against the Spark's 121.6 GiB, so the
question worth answering is what that memory actually buys.

- Recipe contract: [`recipes/prism-bonsai-2-27b-qwen35.yaml`](recipes/prism-bonsai-2-27b-qwen35.yaml)
- Runbook: [`runbooks/prism-bonsai-2-27b-qwen35.md`](runbooks/prism-bonsai-2-27b-qwen35.md)
- Launcher: [`scripts/start-bonsai-spark.sh`](scripts/start-bonsai-spark.sh)
- Budget report: [`scripts/bank-budget.sh`](scripts/bank-budget.sh) - how much room there is for banks, and how much context each bank can hold, read from the engine's own plan quote rather than estimated

## Verified configuration

| Item | Value |
|---|---|
| Model | `Baekpica/Qwen3.8-Flash-Next-Uncensored-Mixed-Quant-SSD-PLE-GGUF` |
| Main weights | `MQ-Q5-SSD-PLE-BF16/` three shards, 32.07 + 31.81 + 19.40 GB |
| PLE sidecar | `PLE-FP8/` four `ple-fp8-*.bin` of 12.80 GB, `ple-manifest.json`, 2-byte weight scale |
| Download total | 134,475,461,654 bytes (134.48 GB / 125.24 GiB) |
| Engine | [`Baekpica/ds4-dfm-rs`](https://github.com/Baekpica/ds4-dfm-rs) `main` @ `7a78fcd`, FP8 PLE support from PR #22 |
| Build | `make cuda-spark` (SM121; also links `ds4_weight_server`) |
| Runtime split | `ds4_weight_server` weight owner + `ds4-server` Rust worker (IPC weight manifest) |
| Context | 196,608 with two banks (default, the card's production shape); 262,144 with one bank |
| Banks | 2 by default; 1 in the 262k and 512k shapes |
| Port | 8003 |
| Sidecar logging | `dtype=FP8_E4M3FN` in the worker log |
| Disk KV | separate directory per sidecar format, 32,768 MB cap |

Measured on the Spark: `/v1/models` reports `context_length` 262144 with a
32,768 completion cap; a 47-token prompt returned its first token in 234.3 ms at
222.4 tok/s prefill.

## Shapes

The launcher ships three named shapes, chosen as the first argument to `start`,
so a change of context and bank count is one word:

| Shape | Context | Banks | MTP | Notes |
|---|---:|---:|---|---|
| `196k` | 196,608 | 2 | on | Default. The model card's canonical command and the shape behind every throughput figure it publishes. Two sequences can be in flight. |
| `262k` | 262,144 | 1 | on | The artifact's declared `qwen4exp.context_length`, verified working on this setup. Deeper prompts, but concurrent requests serialize. |
| `512k` | 524,288 | 1 | off | The card's reduced YaRN shape. Output capped at 256 tokens and reuse disabled. The card claims execution, not long-context quality. |

Individual knobs win over the shape, so `MAXTOK=8192 bash scripts/start-qwen38-uncensored-fp8.sh start 196k`
keeps two banks at 196,608 with an 8192-token cap. `bash scripts/start-qwen38-uncensored-fp8.sh shapes`
prints this table resolved from the launcher's own profile code.

## Why the default is two banks at 196,608

The card gives one canonical serving command and calls it the production server
shape: two banks, 196,608 context, `--mtp-draft 2`, 8,192-token prefill chunks and
a 512 MiB PLE cache with 16 workers. Everything it measures uses that shape, so it
is the default here.

Depth beyond it is possible but has to trade concurrency, and the ceiling the
artifact declares is not the ceiling this box will serve with two banks. The
engine repository's FP8 document reports that both FP8 Q5 servers passed short
HTTP checks at 262,144 with two banks, but on the reference Spark that same
two-bank request was refused with `banks_not_quoted`, with the weight owner
holding about 81 GiB resident and each bank's graph plan measuring 23.35 GiB at
262,144. Whether that is the commit, the owner reserve or the free-memory baseline
at the time is unresolved here, so this repo treats 262,144 as a one-bank shape
rather than claiming one bank is inherent to that context. The launcher retries
once at one bank if the quote refuses a plan, and says so when it does.

## Quick start

Run on the Spark, as the user that owns the model directory:

```bash
bash scripts/start-qwen38-uncensored-fp8.sh download   # 134.5 GB, resumable
bash scripts/start-qwen38-uncensored-fp8.sh verify     # published SHA256SUMS
bash scripts/start-qwen38-uncensored-fp8.sh build      # make cuda-spark
bash scripts/start-qwen38-uncensored-fp8.sh start      # two banks, 196,608, port 8003
```

Add the shape when you want something else: `start 262k` for 262,144 in one bank,
`start 512k` for the reduced 524,288 shape. `stop`, `status`, `logs`, `shapes`,
`test` and `plan` round it out, and every path, port, context and memory knob is an
environment override documented in the script header.

## What the memory buys, and what the engine refuses

`scripts/bank-budget.sh` answers the sizing question with the engine's own
numbers. It asks `ds4-server --check-config` for the resolved plan at several
contexts - a check that prints the plan as JSON and **opens no weights** - and
derives the per-bank line from two of those quotes, checking a third against it.
It reports the per-bank size, the plan total, the headroom against the live free
memory (or a ceiling you set), the largest context that fits, the largest number
of banks that fits, and which of those the family will actually admit:

```sh
SERVER=~/ds4-dfm-rs/ds4-server MODEL=~/models/Ternary-Bonsai-2-27B-PQ2_0.gguf \
  CTX_CEILING=262144 bash scripts/bank-budget.sh
```

For Bonsai the answer has two halves. The line, measured on the reference box on
2026-10-01, is exact:

    per_bank(ctx) = 422,566,912 + 65,552 x ctx   bytes
    total(ctx)    = weights + banks x per_bank + floor

so the artifact's declared 262,144 ceiling costs a 16.397 GiB bank and a 24.109
GiB plan - about a fifth of the Spark. The other half is that the family serves
**one request at a time**: its caps declare `BankLane::Serial` with
`bank_support: Support::None`, and `--max-seqs 2` is refused with code
`banks_unsupported`. The Spark's memory is therefore not what limits this model,
and extra banks are not something the Spark can be talked into.

The tool is not Bonsai-specific: point `MODEL` at any artifact in the engine's
tree and it sizes that family instead. For the Qwen3.8 recipe above, whose caps
do admit banks, the same command reports how many fit at what context on this
box.

## YoungAi DeepSeek-V4.1-Flash, a third-party artifact

One 113.6 GB base assembled from 40 byte-range parts, a domain sidecar of about
40 MB, and the 203 GB of n-gram tables the engine reads off the device at run
time. Port 8006. Its launcher fetches the base parts, the sidecars and the
binaries the artifact ships, merges the base with each part checked as it lands,
and serves it under a memory watchdog.

- Recipe contract: [`recipes/youngai-deepseek-v4.1-flash-ds4.yaml`](recipes/youngai-deepseek-v4.1-flash-ds4.yaml)
- Runbook: [`runbooks/youngai-deepseek-v4.1-flash-ds4.md`](runbooks/youngai-deepseek-v4.1-flash-ds4.md)
- Launcher: [`scripts/start-youngai-v41-flash.sh`](scripts/start-youngai-v41-flash.sh)

It is the one entry here whose artifact and runtime come from a third party
rather than from this repository's own measurement work, and its recipe predates
the 2026-10-17 volume split that put the read-once payloads on the 953 GB volume
and everything read at run time on the fastest device. The numbers in its recipe
and runbook are the artifact's, not this repository's, and nothing in it has been
re-measured here.

## GLM-5.3-Flash VQ, measured here on 2026-10-17

A 72 GiB vector-quantized GLM-5.3-Flash: the routed experts of layers 3 to 44 are
8-dimensional vector quantization at roughly 1.6 bits per weight with a per-layer
E4M3 codebook, 316 nonexpert matrices are Q4_K, and the embedding, routers, norms
and the MTP layer keep source precision. Served at the model's native 1,048,576
context with two banks, on port 8007.

- Recipe contract: [`recipes/glm-53-flash-vq.yaml`](recipes/glm-53-flash-vq.yaml)
- Runbook: [`runbooks/glm-53-flash-vq.md`](runbooks/glm-53-flash-vq.md)
- Launcher: [`scripts/start-glm53-flash-vq.sh`](scripts/start-glm53-flash-vq.sh)

The release is a **directory**, not a file: 56 GGUF parts with the tables that
describe them beside them (`files.json`, `tensor-manifest.json`, `tokenizer.json`,
`tokenizer_config.json`, `chat_template.jinja`). `-m` takes the directory, and the
engine verifies every file, tensor and payload SHA256 during load, about 20
seconds for this artifact.

The engine's own quote at the default shape, read with `--check-config` on the
Spark on 2026-10-18 (engine `fix/glm53-vq-penalties`, `416d4f5a`): shared weights
77,272,028,416 B, per bank 13,787,683,840 B, mtp state 783,368,192 B, scratch
11,440,271,104 B, floor 4 GiB, two banks, total 121,366,002,688 B against
127,133,745,152 B available — 95 percent of what the engine sees, and
2,937,047,040 B more than the 2026-10-17 checkout quoted for the same shape.

Measured with 256-token greedy completions: 24.2 and 24.3 tok/s on one stream, and
12.1 / 12.0 tok/s each with two streams at once, the pair finishing in 22.67 s
against 22.65 s for the same two requests back to back. Two banks buy a second
client not waiting, not extra tokens per second. Decode is bytes per token against
the weight stream, and batching two rows does not halve those bytes.

Two findings worth carrying forward. The embedded predictor is armed either way —
the plan reports `mtp=on weights=true` and `DS4_CONT_MTP_MODE=2` /
`DS4_CONT_MTP_DEPTH=2` are confirmed in the running process's environment — but
what it is worth depends on the engine build. On the 2026-10-17 optimize4 checkout
every request reported `tok_per_step` 1.0; on the 2026-10-18 build under the
launcher, requests reported 2.46 and 2.61 at 38.4 tok/s on one stream and 18.6 /
20.4 with two, which is the artifact card's 34.6 to 40.6 tok/s band reached on the
served lane. And thinking can run away: on a bare prompt, `max` effort —
or an omitted field, which the template resolves to `max` — ran to the cap with no
answer at all, byte-identical at temperature 0 and 1.0, while `low` closed in 13
tokens. The model's author recommends `max`, and it behaves on real tasks; the
practical guard is a bounded completion and `/effort low` for trivial prompts.

## GLM-5.3-Flash Uncensored VQ, refetched to the 19-layer R13+8 revision

The abliterated GLM-5.3-Flash through the same conversion as the base VQ release, on
port 8009. The all-R13 revision of it was loaded and served here on 2026-10-17; the
artifact then moved twice on 2026-10-18, first adding an 8-bit residual stage to
routed layers 3-16 and then to layers 17, 22, 27, 41 and 44 as well. This repo
follows the newest of the three: 19 of the 42 routed layers carry the residual stage,
and the other 23 stay at R13. The payload went from 77,272,028,544 bytes (no stage)
to 89,960,211,968 (14 layers) to 94,491,712,768, and 19 of the 56 part files were
replaced in place upstream: layers 03-09 from 1,477,184,128 to 2,383,481,600 bytes,
and layers 10-16, 17, 22, 27, 41 and 44 from 1,477,184,896 to 2,383,485,056. The
other 37 parts — 23 R13 layers, 9 native, 4 MTP and the vision tower — are
byte-identical across all three revisions: 37 of the 56 digests match, checked
against each revision's own Hub listing.

The trap this repository already guarded against got a second half. The two release
markers (`chat_template.jinja` at 10,644 bytes and the MTP-02 part at 1,997,061,632)
are **identical across all three revisions**, so a half-refetched directory passes
them, and the engine — whose shape name is still the literal string
`GLM-5.3-Flash-VQ` — would serve stale layers without a word. The installer therefore
carries a revision fingerprint as well: it reads the 19 upgraded parts by size in
three groups (layers 03-09, layers 10-16, and the five the newest revision adds) and
reports the directory as `pinned`, `l3-16`, `r13`, `mixed`, `absent` or `unknown`,
naming every part that is stale or missing. Every action that touches weights refuses
anything but the revision that run asked for.

The residual stage is also a format change, not just a date: the 19 parts declare
GVQ1 container version 2 and carry `GVR8` residual tensors, and a build older than
PR #96 has no reader for them — its loader falls through to
`unsupported tensor type`. The floor is therefore `34c46d1`, and the check that
proves it is `--check-config`, which opens no weights.

Memory changed shape too. The card's quote for the 14-layer revision is 112.0 GiB
(weights 83.8, bank 12.8, scratch 10.7, MTP state 0.7, floor 4) of the 118.7 GiB the
engine sees on GB10, and this revision's five extra layers weigh 4.2 GiB more: about
116.2 GiB, and about 2.5 GiB of headroom, so **one** 1M bank fits where the all-R13
revision fitted two. The installer passes `--max-seqs 1` at the native context
explicitly, and its post-load and watchdog memory floors sit below that headroom
rather than at the 4 GB that suited the wider 14-layer margin.

The refetch is in place, by operator decision: one directory
(`/mnt/models/GLM-5.3-Flash-Uncensored-VQ-GGUF`) and one endpoint
(`glm-5.3-flash-uncensored-vq` on 8009), so an open-grok entry written for an earlier
revision keeps working. It costs 17.2 GB over the all-R13 revision and 4.5 GB over
the 14-layer one, rather than 94.5 GB, because the 37 identical parts are not
re-read. Both earlier revisions stay available upstream, at the tags `q4k-v3` and
`r13p8-l3-16`, and the installer can fetch either into a directory of its own. The
all-R13 installer could not tell any of the three apart, and it has been retired.

Nothing about this revision has been loaded or timed here. The operator's download
run on 2026-10-18 answered `fetching the whole release`, which is what the installer
prints when it finds none of the 19 upgraded parts in that directory: what the Spark
holds at that path right now is an open question, not an assumption. The speed and
quality figures in the contract are the artifact author's, measured on the **base**
release: 1,113.7 prefill / 31.81 decode tok/s at 14 layers against R13's
1,175.4 / 35.00, and — run on this release's own parts — PPL 3.780 / KL 0.282 at 19
layers against 3.927 / 0.331 at 14.

- Recipe contract: [`recipes/glm-53-flash-uncensored-vq.yaml`](recipes/glm-53-flash-uncensored-vq.yaml)
- Runbook: [`runbooks/glm-53-flash-uncensored-vq.md`](runbooks/glm-53-flash-uncensored-vq.md)
- Installer: [`scripts/install-glm53-uncensored-vq-r13p8.sh`](scripts/install-glm53-uncensored-vq-r13p8.sh)
- Earlier revisions: [`r13p8-l3-16`](https://huggingface.co/Baekpica/GLM-5.3-Flash-Uncensored-VQ-GGUF/tree/r13p8-l3-16) and [`q4k-v3`](https://huggingface.co/Baekpica/GLM-5.3-Flash-Uncensored-VQ-GGUF/tree/q4k-v3)

## YoungAi DeepSeek-V4.1-Flash-1017, the corrected packaging

DeepSeek's October 17 V4.1 Flash checkpoint through YoungAi's
`vq8sh14-q4k-mtpnative` recipe, repackaged with an explicitly dated base, a dated
vision sidecar and five 1017-specific domain sidecars. One 113.56 GB base GGUF
assembled from 40 parts, a 971 MB vision sidecar, five sidecars of about 42 MB
each, and the two official 1017 Engram tables (2 x 101.5 GB) fetched separately
from DeepSeek and read in rows from NVMe. Port 8008.

- Recipe contract: [`recipes/youngai-deepseek-v41-flash-1017.yaml`](recipes/youngai-deepseek-v41-flash-1017.yaml)
- Runbook: [`runbooks/youngai-deepseek-v41-flash-1017.md`](runbooks/youngai-deepseek-v41-flash-1017.md)
- Launcher: [`scripts/ds41flash_1017_install.sh`](scripts/ds41flash_1017_install.sh)

The layout follows the same rule as everything else here: the base is read once
at load and stays resident, so it goes on the roomy `/mnt/models`; the five
sidecars, the vision tower and the Engram tables are read while the server runs,
so they go under `/home/leandro/models` on NVMe. The payload is 317.8 GB, of
which 203.1 GB is the Engram tables.

This is a different base from the Baekpica packaging below, not a rename: both
are 113,556,639,424 bytes and their digests differ (`0da4ae2d...` against
`9f3afe6a...`). The header read from the first 16 MB of part01 with the engine's
own `ds41_inspect` reports 73 KV entries, 1000 tensors, the native 1,048,576
context, three MTP towers with targets 37, 38 and 39, and Engram layers 1 and 14.
Its internal `general.name` is still "DeepSeek V4.1 Flash"; the date is in the
repository and file names. The five sidecar directories were checked against a
SHA-256 aggregate computed from the repository's LFS metadata, and the finance
directory was downloaded in full here to verify the formula end to end. The
launcher has since fetched and assembled the artifact on the box itself
(2026-10-18), and those files match the published sizes over the sftp mount.
Nothing has been loaded or measured on the Spark.

## The superseded Baekpica 1017 packaging, fetched on the box, never loaded

DeepSeek's October 17 V4.1 Flash checkpoint through YoungAi's
`vq8sh14-q4k-mtpnative` recipe: a 113.56 GB base assembled from 40 byte-range
parts that carries the model's own three-tower DSpark drafter, a 971 MB vision
sidecar, and the 1017 Engram tables (2 x 101.5 GB) read in rows from disk. Port
8008.

Superseded on 2026-10-18 by the corrected packaging above. Its base has a
different digest at the same byte size, it ships no domain sidecars, and the five
sidecars in the new packaging were solved against the new base, so the two must
not be mixed. The section remains because those files were fetched and assembled
on the box on 2026-10-17 and the older recipe stays reproducible.

- Recipe contract: [`recipes/ds41-1017-vq.yaml`](recipes/ds41-1017-vq.yaml)
- Runbook: [`runbooks/ds41-1017-vq.md`](runbooks/ds41-1017-vq.md)
- Launcher: [`scripts/start-ds41-1017.sh`](scripts/start-ds41-1017.sh)

Three silent failures the launcher exists to prevent, all of them name-and-size
identical between V4.1 and 1017: the Engram tables, the vision sidecar
(532,623,100 of its 971,066,016 bytes differ), and YoungAI's V4.1 domain sidecars,
which do not fit these weights at all. `verify` hashes both Engram files and the
sidecar against the digests the card publishes, rather than trusting names.

Nothing here has been measured, and now that the artifact is on the box that
distinction is worth stating precisely: the fetch and the assembly have run on the
reference Spark on 2026-10-17, and they produced exactly the published files -
base GGUF 113,556,639,424 bytes from the 40 parts, vision sidecar 971,066,016, and
the two Engram shards at 101,535,150,936 and 101,537,926,640 bytes. No load, no
request, no speed and no quality figure exists: the numbers in its recipe and
runbook are V4.1 Flash's, measured with the same recipe, and the card says plainly
that the artifact is lossy at roughly 1.6 bits per routed-expert weight and that no
1017 speed or fidelity figure exists anywhere yet. The base is read once at load
and then resident, so it goes on the roomy volume; the tables are read in rows, so
they belong on the fastest device, and on the box they are in
`~/models/ds41-1017-engram` while the base sits under `/mnt/models`.

## DeepSeek-V4.1-Flash-1017 UNCENSORED VQ, published 2026-10-18, measured nowhere

dealignai's uncensored DeepSeek-V4.1-Flash-1017 through YoungAi's published
`vq8sh14-q4k-mtpnative` recipe — the same conversion that built the Baekpica 1017
packaging above, with the input swapped for the uncensored FP8 checkpoint. Port
8010. One 113.56 GB base assembled from 40 byte-range parts that carries the
model's three DSpark draft towers, a 971 MB vision sidecar, and the two 1017 Engram
tables, which this repository ships inside the artifact rather than fetching from
DeepSeek. No domain sidecar ships at all.

It is four files that answer to names shared with other packagings, and every one
of them is a silent mismatch if it is the wrong one: the Engram tables (identical
names and sizes to the older V4.1 tables, different bytes), the vision sidecar
(same size, 532,623,100 bytes different), and the base (same 113,556,639,424-byte
size as the other two 1017 packagings, digests `9f3afe6a…` and `0da4ae2d…` against
this release's `2680747e…`). The installer checks each of the four, names the wrong
digest when it sees one instead of reporting "unknown", and verifies each part
against the release's `SHA256SUMS` as it is appended to the base.

Two design points are worth naming, because both were found while building it.
`sha256sum -c --ignore-missing` exits 0 on a directory where none of the listed
files exist, so `verify` checks explicitly and counts instead — a vacuous pass is
not possible. And the digests are read once, by `verify`, which writes a
verification record keyed on the size and mtime of the base, the sidecar and both
tables; `start` refuses to serve unless that record still matches what is on disk,
so the expensive read happens once per fetch instead of on every `status`.

The vision sidecar is reused the same way when this release's copy already sits
under another state directory — it is name-and-size identical to the older V4.1
file, so candidates are hashed and only a `3a8b194a…` copy is adopted. The base is
assembled on the roomy volume by the card's own loop — append a part,
delete it as it lands — so the peak extra space is one part rather than a second
copy of the base. The Engram tables are reused from whatever 1017 copy is already
on the box when one of the published sizes is found, which is the artifact author's
own advice; otherwise they cost a 203 GB fetch on the fast volume. Both the search
and the fetch account for the release's one subdirectory payload: the repository
keeps the two tables in `deepseek-engram/`, and the Hugging Face CLI preserves that
path under `--local-dir`, so a fetch writes `<dir>/deepseek-engram/<file>` while the
parts and the sidecar (at the repository root) land where the script looks for
them. `download` and `verify` move such a fetch up with a rename rather than
re-fetching 203 GB, and the reuse search checks each candidate one level deeper
too. The first Spark run fetched the tables that way and then refused them on size;
the runbook records the measurement and the repair.

The artifact was fetched, assembled and verified on the Spark on 2026-10-18: all 40
parts passed their per-part `SHA256SUMS` digests as they were appended, the assembled
base measured 113,556,639,424 bytes on `/mnt/models/ds41-1017-unc`, and a copy of
each table at the published sizes sits in `~/models/ds41-1017/deepseek-engram`
together with the vision sidecar, which the search proved by digest before adopting
it. `verify` printed all four identity proofs — base `2680747e…`, vision
`3a8b194a…`, tables `76a05106…` and `9dc51433…` — and then failed to write its
record, because the state directory did not exist and only `download` created it
(fixed in `e37c3a4`). Nothing has been loaded, so the artifact is still measured
nowhere — the card says serving on DGX Spark has not been measured. Its reference
numbers are V4.1 Flash's with the same recipe (1,039.65 prefill / 38.17 decode
tok/s over 2K-64K with embedded MTP) and dealignai's FP8 checkpoint's (MMLU 83.77
against 87.63 for the model it edits, HarmBench-320 at 320 of 320). The card's own
warning matters more than those: quantizing an FP8 bundle keeps the quantization
error on top of the uncensoring, and compliance can regress at low bit widths.

- Recipe contract: [`recipes/ds41-1017-uncensored-vq.yaml`](recipes/ds41-1017-uncensored-vq.yaml)
- Runbook: [`runbooks/ds41-1017-uncensored-vq.md`](runbooks/ds41-1017-uncensored-vq.md)
- Installer: [`scripts/install-ds41-1017-uncensored-vq.sh`](scripts/install-ds41-1017-uncensored-vq.sh)

## DeepSeek-V4.1-Flash-1017 hVQ, the first DeepSeek artifact here measured on a Spark

The same 1017 checkpoint, the same `vq8sh14-q4k-mtpnative` file layout, and the
third pass over the routed experts. VQ fits its codebooks to the weights. iVQ
weights that fit by the diagonal of each expert's input second moment. hVQ uses the
off-diagonal too, GPTQ-style: the 8-weight blocks of a row are assigned in order,
and each block's error is fed into the targets of the blocks after it through the
factor of `H = V Vᵀ`, so errors on correlated input channels cancel in the expert's
output instead of adding up. `t = 1`, damping 0, one setting for all 40 layers. Only
the 40 `blk.{0..39}.ffn_exps_vq.blob` tensors differ from the VQ base, and inside
them only the index streams and the F16 row gains differ from iVQ — 8,359,513,152
bytes of the base are the VQ release's, byte for byte, and so are the vision
sidecar and both Engram tables. Port 8014.

What makes this one different from every other DeepSeek recipe here is that the
numbers describe these bytes on this hardware. The author ran the released GGUF
through `ds4-server` on one DGX Spark over 26 held-out cases: generated-position KL
0.247 against 0.296 for iVQ and 0.302 for VQ, the same top-1 84.02 percent against
81.87 and 81.96, and a final hidden-state cosine, measured on the reference
forward, of 0.869 against 0.798 and 0.778. The NLL column does not follow: it is
0.012 worse than iVQ's, inside the reported interval. The card's explanation is
worth keeping, because it is the honest shape of a low-bit release: hVQ is nearly
as sharp as the original and follows it even where the original's top-1 is not the
text's token, while the flatter iVQ hedges, which scores better on exactly the
tokens where the original is right. Fidelity to the checkpoint improved; the text
that comes out is not automatically better.

The speed belongs to the engine as much as the artifact. PR #147 and #149 moved
index scores, the routed experts with E4M3 activations and the q4_K projections with
F16 weights onto tensor cores, which took the 2K-64K prefill median from 955.5 to
1,662.2 tok/s on the author's box — 1,291 at 2K, 1,717 at 16K, 1,647 at 64K — while
decode stayed at 32.5, because the two PRs change prefill arithmetic only. So the
launcher checks the engine's commit against `58738c04` and warns when it is older,
rather than refusing: any build with the V4.1 route serves the file, just at the old
number.

The file set is the part to get right. Five packagings now ship a base named exactly
`DeepSeek-V4.1-Flash-vq8sh14-q4k-mtpnative.gguf` at exactly 113,556,639,424 bytes —
this one plus VQ, iVQ, the UNCENSORED VQ release and YoungAi's own — and only the
assembled digest separates them. The installer hashes every part against the
release's manifest as it appends it and the assembled file against `d000e791…` at
the end, and its new `selftest` action needs no payload at all: it builds the 40
part names, checks the size arithmetic, compares all four identity digests and all
40 part names against the live pinned manifest, and exercises the verification
record's staleness logic. It passed on 2026-11-13. This release's `SHA256SUMS`
lists only the 44 payload files, so unlike the MiniMax artifact it has no advisory
half that a card edit can make stale.

The box's own state was read on 2026-11-13 rather than assumed, and it has changed
since the 1017 work: the vision sidecar survives at
`~/models/ds41-1017-unc/DeepSeek-V4.1-Flash.vision.gguf` with a record proving
`3a8b194a…`, which is this release's digest, so it is reused; the Engram tables and
every 1017 base are gone, so the honest figure here is 316.6 GB — 113.6 GB of parts
plus 203 GB of tables — and not the 114.5 GB a box that already served VQ would
need. `/mnt/models` and `$HOME` have 675 GB and 677 GB free, so both halves fit. The
placement rule holds the same way it does for the other DeepSeek recipes: the base
on the roomy volume, the tables and the sidecar on the NVMe, where a running server
reads them.

On 2026-12-14 the 1017 model artifacts on the Spark were removed on operator
request to make room for the 1214 release: `/mnt/models/ds41-1017`,
`/mnt/models/ds41-1017-hvq`, `$HOME/models/ds41-1017-hvq`,
`$HOME/models/ds41-1017-unc`, `$HOME/models/ds41-1017-engram` and the 1017
server logs. The code and history remain; `/mnt/models` went from 478 GB to
595 GB free and `$HOME` from 198 GB to 392 GB free.

- Recipe contract: [`recipes/ds41-1017-hvq.yaml`](recipes/ds41-1017-hvq.yaml)
- Runbook: [`runbooks/ds41-1017-hvq.md`](runbooks/ds41-1017-hvq.md)
- Launcher: [`scripts/install-ds41-1017-hvq.sh`](scripts/install-ds41-1017-hvq.sh)

## DeepSeek-V4.1-Flash-1214 VQ, the 1017 hVQ recipe on the December checkpoint

1214 is DeepSeek's December 14 update to V4.1 Flash and keeps 1017's architecture:
the card states `config.json`, the tokenizer and DeepSeek's reference
`inference/` code are byte-identical, while all 48 weight shards changed, both
Engram tables included. Baekpica converts it with the 1017 hVQ recipe end to end
in one pass: YoungAi's `vq8sh14-q4k-mtpnative` VQ base, then calibration-weighted
iVQ codebooks, then hVQ error feedback through each expert's input correlation
(`t = 1`, damping 0, 4,096-token scalar shrink), with layers 0-13 at 13-bit
K=8192 and layers 14-39 at 12-bit K=4096. The card states the layout, size and
runtime are the 1017 releases' and that the same kernels run on the same bytes
per token.

The payload published on 2026-12-15 at `bf762e52`: the 40 base parts and the
vision sidecar landed in `0633664`, then `SHA256SUMS` (44 entries), the card and
the tools in `bf762e52`. The launcher resolves the latest Hub head with a
complete manifest (falling back to the pin `bf762e52`), reads the base and
vision digests from that `SHA256SUMS`, pins the two 1214 Engram digests
(`d2f2b00b…` and `56f2a0e3…`) and refuses the 1017 and V4.1 tables by name.
`download` and `update` compare the upstream manifest with the local copy and
replace only files whose digests changed, so a later upload is picked up without
re-downloading unchanged parts. The Hugging Face CLI nests the Engram tables at
`deepseek-engram/deepseek-engram/`; the launcher moves them up after the fetch.

On the Spark the fetch completed on 2026-12-15: 40/40 parts in
`/mnt/models/ds41-1214-vq`, the vision sidecar and both Engram tables in
`$HOME/models/ds41-1214-vq`, size-checked by update. They are not yet assembled,
verified or loaded. Port 8017.

The model's own numbers on the card are DeepSeek's original-checkpoint
benchmarks (1214 against 1017: Terminal-Bench 4.1 61.1 against 39.2, SWE-sweep
13.1 against 4.9, OSWorld V2.1 83.3 against 74.9); the card's speed section is
explicitly the 1017 hVQ measurement, not 1214, and its conversion fidelity is
still to be posted. The trap is the same one 1017 taught, with a new byte value:
the 1214 Engram shards have the same names and sizes as 1017's and must not be
mixed with the old tables or the 1017 vision sidecar.

- Contract: [`recipes/ds41-1214-vq.yaml`](recipes/ds41-1214-vq.yaml)
- Runbook: [`runbooks/ds41-1214-vq.md`](runbooks/ds41-1214-vq.md)
- Launcher: [`scripts/start-ds41-1214.sh`](scripts/start-ds41-1214.sh)
- Artifact: [`Baekpica/DeepSeek-V4.1-Flash-1214-VQ-GGUF`](https://huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1214-VQ-GGUF) at `bf762e52`

## ERNIE 5.5 Flash Preview VQ, a 280B-A14B MoE at 2.63 bits

Baidu's ERNIE 5.5 Flash Preview is the first Baidu model here and the first
100 GB-class release in this repository to put a 13-bit VQ index and an 8-bit
residual index on every MoE layer. It is a 280B-A14B post-trained checkpoint with chat,
thinking and tool calling, a 1,048,576-token window and a three-block DSpark
drafter. Baekpica's conversion turns the 282 GB FP8 edition into 107.0 GB of
GGUF across 48 parts, which is small enough for one GB10 at its native context.
Port 8016.

The routed experts are the whole story again. Each layer has one shared E4M3
codebook for all 512 experts and for gate, up and down, one F16 gain per row,
and 8-dimensional codes. The first stage stores 13 bits, the second an 8-bit
residual, and the decode rule is `w = g * (C1[i1] + C2[i2])`, so 2.63 bits per
routed-expert weight. hVQ fits both stages under each expert's input second
moment: the 8-column blocks of a row are assigned in order and each block's
error is moved onto the columns not yet quantized. The body stays Q8_0, the
routers and indexer projections stay BF16, and the token embedding stays BF16
in its own part.

The architecture is worth one line because it is not the DeepSeek shape: 43
layers, layer 0 dense and 42 latent MoE, hidden 4,096; 37 HCA layers with a
128-token window and one compressed entry per 128 tokens, and six MLA + DSA
layers with a 64-head lightning indexer selecting 2,048 older tokens beside the
window. The drafter is DSpark, three window-attention MoE blocks with their own
512 routed experts each, 19.3B weights in the backbone's R13+8 format.

On the author's GB10, teacher-forced against the original, the release reads KL
0.0195 with the same top-1 95.0 percent at generated positions, against 0.0261
and 94.6 for plain VQ without calibration data; over all 115,688 positions,
0.2630 and 88.8 percent against 0.3029 and 88.4. The same two-thirds chat and
agentic mix that helps it there leaves it behind VQ on raw documents, which the
card states rather than hides. The headline speed is 1,169.98 prefill and 22.96
decode tok/s over a 2K-64K sweep with two DSpark proposals at engine `0b44e7d8`
(PR 168), against 1,027.36 / 20.48 at PR 165. Plain decode averaged 20.18; a
cold 2K story with 128 outputs measured 23.67 with two proposals. The native
1,048,576-token retrieval is a batch job: 284.9 prefill tok/s and 3,681.2 s to
the first token on the author's box, with the planted code returned.

The memory plan has two accountings and the launcher uses the engine's. The
card's conversion budget is 110.16 GiB with a 4,096-row scratch and a 4 GiB
floor; the engine's one-bank DSpark quote at 1M is 108.929 GiB with a 2 GiB
floor and the 1.65 GB embedding resident, against 117.2 GiB seen. The bank is
5.295 GiB because only six layers keep a token-level cache: 37 HCA layers hold
a compressed BF16 entry per 128 positions, and the six DSA layers hold 132 bytes
of index and 656 bytes of latent per token.

The artifact is a release directory, not a split GGUF. The engine reads every
filename from `release.json`; the launcher refuses an undeclared `.gguf` before
the engine sees it, and `verify` then checks a chain rooted in
`release.json`'s pinned digest (`fdd06779…`) over all 48 payload files, writing
a record keyed on size and mtime that `start` requires. The release now lives on
`/mnt/models`: the copy sustained 150-190 MB/s, verify read it there in 226 s,
and a cold start took 260 s against 55-70 s from the NVMe root. The engine
copies the embedding resident, so decode does not read the volume. The
launcher's `selftest` passed on 2026-12-02. On the Spark the same day the
60-file fetch took 3m32s, `verify` matched all 48 parts in 53s on NVMe and 226s
on `/mnt/models`, the engine built at `0b44e7d8` in 306s, `--check-config`
quoted 108.929 GiB, `start` answered in 55s on NVMe and 260s on `/mnt/models`,
and a wire test returned `OK` at 17.2-25.7 decode tok/s with two DSpark
proposals. The author's 2K-64K sweep remains the only speed measurement;
the on-box test is 32 prompt tokens, and the engine's 4K qualification table
leaves the native 1M flagged but configured.

- Contract: [`recipes/ernie55-flash-preview-vq.yaml`](recipes/ernie55-flash-preview-vq.yaml)
- Runbook: [`runbooks/ernie55-flash-preview-vq.md`](runbooks/ernie55-flash-preview-vq.md)
- Launcher: [`scripts/install-ernie55-flash-preview-vq.sh`](scripts/install-ernie55-flash-preview-vq.sh)
- Artifact: [`Baekpica/ERNIE-5.5-Flash-Preview-VQ-GGUF`](https://huggingface.co/Baekpica/ERNIE-5.5-Flash-Preview-VQ-GGUF) at `ea01bb25`

## MiniMax-M3.1-Flash VQ, a 428B MoE at two bits, fetched nowhere

MiniMax's 428B native multimodal MoE through the GVQ1 conversion, 61 independent GGUF
parts, 115,526,325,376 bytes, served on one Spark at 524,288 tokens, the configuration
its author names for a 128 GB host. The routed experts are the whole story: 413.1B of the parameters sit in them,
and they are stored at 1.63 bits per weight on 37 layers and 2.63 on 20 — 1.98 on
average — with everything else at Q4_K, Q8_0 or source precision. The twenty layers
carrying the 8-bit residual stage are not a rule of thumb: the author converted every
MoE layer both ways, switched each one alone to the residual stage and re-ran the
held-out set, and took the twenty with the largest drop in assistant-turn KL. That
choice is worth 0.171 instead of 0.150, on the same bytes, against the protection the
bottom of the stack would have got.

What makes 1M tokens fit beside the weights is not the quantization alone. MiniMax
Sparse Attention keeps the full history of every layer, so the K/V alone would be
37.97 GiB at 1M; instead the index keys — 4.22 GiB, the only thing every step has to
score — stay resident, and the K/V pages past 131,072 tokens live in an unlinked
`O_DIRECT` file that the runtime reads block by block, exactly the blocks the indexer
selected. At 1M that file is 33.75 GiB and it is fallocated in full before the port
binds, which is why this recipe's launcher sets `DS4_KV_OFFLOAD_DIR` to the NVMe and
checks the room for it rather than discovering the shortfall mid-forward.

The engine support is [PR #110](https://github.com/Baekpica/ds4-dfm-rs/pull/110),
merged into `main` on 2026-10-25, so a current engine builds it; what has not happened
is the measurement. Nothing has been loaded, and no `--check-config` quote exists. It was fetched to the Spark on 2026-10-26 and the payload's
digests check out; the release's own `SHA256SUMS` is stale for its model card, which the
installer now reports instead of failing on. Every number in the contract belongs to the
author's own box — 905.1 prefill and 19.56 decode tok/s over 2K-64K with the DSpark drafter gated on
measured rates, KL 0.150 on assistant turns with the same next token 88.2% of the time
— and the launcher says so before it starts anything. The one figure that should shape
a deployment decision is the author's own warning: at 1M with the drafter the run
peaked at 114.75 GiB and let systemd-oomd kill other user scopes on a 128 GB host.
Without the drafter the same run peaked at 110.7 GiB, and the plan is 113.95 GiB of the
117.2 GiB the engine sees. Run it alone, and let the watchdog have the last word.

The weights are under the MiniMax Community License rather than MIT, which is also a
first for this repository: free for non-commercial use, with the attribution and
notification the license describes before commercial use.

- Recipe contract: [`recipes/minimax-m31-flash-vq.yaml`](recipes/minimax-m31-flash-vq.yaml)
- Runbook: [`runbooks/minimax-m31-flash-vq.md`](runbooks/minimax-m31-flash-vq.md)
- Installer: [`scripts/install-minimax-m31-flash-vq.sh`](scripts/install-minimax-m31-flash-vq.sh)

## MiniMax-H3, a video model on the same box, and the first recipe here that is not an LLM

MiniMax-H3 is MiniMax's diffusion transformer that generates video and its
soundtrack together. It shares this repository's box, its engine checkout and
its habit of stating what is measured, and nothing else: there is no context, no
K/V cache, no token stream, no MTP and no GGUF or VQ loader, so the launcher
shares no flag with the LLM recipes. The checkpoint is two partitions of one
release — FL2VA for a prompt with optional first/last-frame anchors, Ref2VA for
ordered image, video and audio references — and the engine's required set is 102
unique files and 210,331,771,721 bytes: all of FL2VA, the Ref2VA transformer
with its own model index, and five root metadata files. The five remaining
Ref2VA components are byte-identical to their FL2VA counterparts at this
revision, which is why the release's own instructions link them; the copy on the
box holds them as real files, so it weighs 288,102,365,238 bytes, and that is 134
GiB of duplicate payload for no behavioural difference.

Two answers this unit exists to give plainly. First, the H3 host has no daemon
option and neither does the LLM engine's binary — the whole flag surface is
`--bind`, `--out-dir`, `--model-dir`, `--steps`, `--reuse`, `--renderer`,
`--renderer-arg`, `--max-jobs`, `--timeout-secs` — so daemonising is the
launcher's `setsid nohup` plus a pid file, exactly as in every other launcher
here. The open-grok `h3-video` skill drives the host over the wire, and the
daemon is the launcher: `setsid`, `nohup`, a pid file, and nothing else
installed. Second, `make cuda-spark` does
**not** build the H3 binaries: it builds `ds4`, `ds4-agent`, `ds4-bench`,
`ds4-eval`, `ds4-server` and `ds4_weight_server`. The H3 targets are named
explicitly, `make CUDA_ARCH=sm_121 h3-server-rs`, which is what the launcher
runs.

The host opens metadata only. It requires `FL2VA/transformer/config.json` and
`FL2VA/tokenizer/tokenizer.json`, inventories four components, and treats
`Ref2VA/transformer/model.safetensors.index.json` as the whole presence test for
the optional partition; then the port answers in about two seconds and the
component loads happen inside the first render. That makes readiness a wire
fact, not a rendering fact, and the contract has no `/health` and no
`/v1/models` — the cheap probe is a refusal, `GET /v1/videos/<unknown>` -> 404
`video_not_found`, which queues nothing.

Verified on the Spark on 2026-10-27: preflight against the real checkpoint
(both required files, four inventoried components, the Ref2VA index, byte totals
equal to the measured baselines), the build, `start --daemon` on 0.0.0.0:8090
with the listener confirmed and the process at 213 MB resident, a wire test of
five refusals, a quick byte-total verification, and the open-grok client
reaching the daemon from another host and printing the server's own refusal.
Nothing has been rendered: the smallest request this API can express is 1:1 at
768x768 with 107 frames, which measured 22m20s at two steps on a GB10, and the
release's own setting is twenty. Every timing in the contract belongs to the
engine maintainer's validation until a clip is timed here.

- Recipe contract: [`recipes/minimax-h3.yaml`](recipes/minimax-h3.yaml)
- Runbook: [`runbooks/minimax-h3.md`](runbooks/minimax-h3.md)
- Launcher: [`scripts/start-minimax-h3.sh`](scripts/start-minimax-h3.sh)
- Client: the open-grok `h3-video` skill (plain shell plus curl, no config entry)

## MiMo-V2.6-Flash UNCENSORED VQ, and the fastest shape it ships with

dealignai's refusal-removed MiMo-V2.6-Flash-RL is a 309B omnimodal MoE with 15B
active, a 1M context, a vision tower, an audio tokenizer, a DFlash drafter and
three embedded MTP blocks. Baekpica converted it with the same 8-dimensional VQ
method the DeepSeek, GLM and MiniMax releases use: 13 bits on all 47 routed
layers, an 8-bit residual stage on 32 of them, 2.3 bits per routed-expert weight
on average. The 166 GB checkpoint becomes 98.52 GB of GGUF parts, and the card's
quote for the default plan at 1M is 109.79 GiB of 117.6. Port 8012.

The parts are 53 independent files in one directory, not numbered splits. The
launcher therefore hands `ds4-server` the directory, refuses a directory holding
an undeclared `.gguf` (the loader fails on one at
`crates/ds4-core/src/mimo2_vq/release.rs:392`), and adopts a fetch that landed
loose in a shared root rather than fetching a second copy.

The default is the fastest measured shape, and the measurement is the artifact
author's at engine `2fa8c08e`: one serial sequence at 1M with two embedded MTP
drafts, 26.35 decode tok/s against 23.96 without drafting over a 2K-64K sweep,
and 35.96, 36.29 and 25.40 on three chat prompts against 24.9-25.1. DFlash
drafting lost on the same hardware, 17.4 against 24.2 at 32K on raw prose, and
every bank shape on the card carries MTP off, so neither is in the fast default.
One sequence is also the only 1M shape that fits: a 1M text bank beside the
serial media session is 123.2 GiB.

Disk placement is decided by what the loader does, not by habit. It hashes every
part with `O_DIRECT` at each open and then reads the bytes again to copy them to
the device, so a cold start streams the trunk twice; the only part read while
serving is the token embedding, whose release entry is `ssd-rows`. Measured here
on 2026-10-31, with the fetch still writing: 2.8 GB/s sequential and 98.6 us per
random 8 KiB row on the NVMe root, 63.7 MB/s and 13,883.6 us on `/mnt/models`,
whose USB link is 10 Gbps and so is not the ceiling. The launcher puts the
embedding on the fast root as a symlink, reports both readings in `preflight`,
and moves the bulk with `--gguf-dir`.

Nothing has been loaded or timed on the Spark. Every speed and quality figure in
the contract belongs to the artifact author, on driver 615.71.10 and CUDA 13.4.92;
this box runs driver 580.178.04, so the recipe labels the numbers as a reference
point rather than a promise.

- Contract: [`recipes/mimo26-uncensored-vq.yaml`](recipes/mimo26-uncensored-vq.yaml)
- Runbook: [`runbooks/mimo26-uncensored-vq.md`](runbooks/mimo26-uncensored-vq.md)
- Launcher: [`scripts/install-mimo26-uncensored-vq.sh`](scripts/install-mimo26-uncensored-vq.sh)
- Artifact: [`Baekpica/MiMo-V2.6-Flash-RL-UNCENSORED-VQ-GGUF`](https://huggingface.co/Baekpica/MiMo-V2.6-Flash-RL-UNCENSORED-VQ-GGUF) at `2b65148d`

## Gemma-4 26B A4B hVQ, 128K/256K with BF16 or FP8 rows

The 13-bit hVQ refit of the Gemma-4 VQ release adds the choice the VQ launcher
did not name: 128K or the native 256K window, BF16 or E4M3 full-layer rows, and
disk-KV checkpoints on by default. The refit keeps the VQ container, tensor
inventory and kernels; the routed experts' code indices and row gains are
selected from each expert's input second moment, and only the recipe id marks
the build.

| Choice | Context | Rows | KV/session | Engine plan | Record |
|---|---:|---|---:|---|---|
| `--ctx 256k --kv bf16` (default) | 262,144 | BF16 | 5.59 GiB | 17.70 GiB, 101.21 GiB left | 2K-128K 1,540.02 / 44.30; native prefill 929.37 |
| `--ctx 256k --kv fp8` | 262,144 | E4M3 | 3.10 GiB | 14.63 GiB, 104.01 GiB left | 128K FP8 1,354.26 / 44.06 |
| `--ctx 128k --kv bf16` | 131,072 | BF16 | 3.09 GiB | 14.62 GiB, 104.18 GiB left | 128K frontier 1,236.9 / 22.9 |
| `--ctx 128k --kv fp8` | 131,072 | E4M3 | 1.84 GiB | 13.37 GiB, 105.49 GiB left | 128K 799.2 / 21.5; 2K-16K 1,554.92 / 52.80 |

The launcher is a front end to the VQ launcher's lane machinery: it reads the
release directory's `release.json`, verifies the parts, asks the engine for a
`--check-config` plan, and starts and stops the server with MTP draft 2 on the
serial lane (`--cont-width 0`) and the KV disk at
`$HOME/models/gemma4-hvq/kv` (32G, `--no-kv-disk` to disable).

    bash scripts/start-gemma4-26b-a4b-hvq.sh verify
    bash scripts/start-gemma4-26b-a4b-hvq.sh --ctx 256k --kv bf16 start
    bash scripts/start-gemma4-26b-a4b-hvq.sh --ctx 128k --kv fp8 start

The native 262,144 frontier is prefill-only: one process prefilled the whole
window at 929.37 tok/s, a 6.41 GiB session beside the 7.29 GiB release, and wrote
the last row's 262,144-way distribution (argmax 21793). A generated token would
need position 262,145, outside the model's window, so decode lives below 256K.

- Contract: [`recipes/gemma4-26b-a4b-hvq.yaml`](recipes/gemma4-26b-a4b-hvq.yaml)
- Runbook: [`runbooks/gemma4-26b-a4b-hvq.md`](runbooks/gemma4-26b-a4b-hvq.md)
- Launcher: [`scripts/start-gemma4-26b-a4b-hvq.sh`](scripts/start-gemma4-26b-a4b-hvq.sh)
- Artifact: [`Jlfn/gemma-4-26b-a4b-hvq-gguf`](https://huggingface.co/Jlfn/gemma-4-26b-a4b-hvq-gguf)

## Attribution

Model artifacts and the FP8 PLE runtime work are by
[Baekpica](https://huggingface.co/Baekpica); the engine is a fork of
[`antirez/ds4`](https://github.com/antirez/ds4). This repo contributes the
operational recipe: the artifact set, the launch shape that fits, and the
measurements behind it. Recipes here are provided as-is, with no warranty.
