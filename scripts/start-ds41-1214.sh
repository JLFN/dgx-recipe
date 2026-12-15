#!/usr/bin/env bash
# DeepSeek-V4.1-Flash-1214 VQ (hVQ conversion): fetch or update the release,
# prove the bytes on the box, assemble the base GGUF, and serve it on the
# DGX Spark.
#
#   artifact  Baekpica/DeepSeek-V4.1-Flash-1214-VQ-GGUF
#             revision resolved from the Hub head when it carries a complete
#             SHA256SUMS, else the known-good pin bf762e52 (2026-12-15).
#             download and update compare the upstream manifest with the local
#             copy and replace only files whose digests changed.
#   layout    same as the 1017 releases: 40 byte-range parts assemble into one
#             base GGUF carrying the three DSpark draft towers, one vision
#             sidecar, and the two 1214 Engram tables in deepseek-engram/. The
#             card states the base layout and size are the 1017 ones
#             (113,556,639,424 bytes) and names SHA256SUMS as the manifest; the
#             launcher reads the base and vision digests from that manifest
#             rather than hardcoding unpublished values. The two Engram digests
#             below are the 1214 files present in the repository, read from the
#             Hub's LFS listing on 2026-12-14.
#   engine    ds4-dfm-rs, built with make cuda-spark. The 1214 card names no new
#             engine commit; it keeps the 1017 tensor names, shapes, types and
#             byte layout. The 1017 hVQ prefill numbers used 58738c04 (PR #147
#             and #149), so that remains the advisory floor for prefill speed.
#   source    deepseek-ai/DeepSeek-V4.1-Flash-1214 at 1589ebaad349c28fa53ee02584ff0b48c1728522.
#             1214 has the architecture of 1017 (config.json, tokenizer and
#             DeepSeek's inference/ code byte-identical; all 48 weight shards
#             changed, the two Engram tables included). The conversion applies
#             the 1017 hVQ recipe end to end in one pass: YoungAi's
#             vq8sh14-q4k-mtpnative VQ base, then iVQ (calibration-weighted
#             codebooks), then hVQ (error feedback through the input correlation,
#             t = 1, damping 0, rare-expert shrink 4,096 tokens).
#
# THIS SCRIPT'S SHAPE, AND WHERE IT CAME FROM
#   scripts/install-ds41-1017-hvq.sh is the lineage: same actions, same split
#   (read-once base on the roomy volume, run-time tables and sidecar on the
#   NVMe), same append-and-delete assembly, verification record and watchdog.
#   Two things differ: the base and vision digests are read from the resolved
#   revision's SHA256SUMS (the Engram digests stay pinned), and nothing from
#   1017 is reused because 1214 changed both Engram tables and the vision
#   sidecar is built from 1214 weights.
#
# WHERE EACH PIECE GOES, AND WHY
#   --gguf-dir (default /mnt/models/ds41-1214-vq): the 40 parts and the base they
#   assemble into. The base is read once at load and stays resident.
#   --dir (default $HOME/models/ds41-1214-vq): vision sidecar, logs, pid files
#   and the disk-KV store.
#   --engram-dir (default <--dir>/deepseek-engram): the two 1214 n-gram tables,
#   read in rows at run time and therefore kept on the NVMe.
#
# THE MISTAKES THIS SCRIPT EXISTS TO PREVENT
#   1. Serving the 1017 Engram tables with 1214 weights. The names and sizes are
#      identical and the contents differ, so an engine pointed at the old tables
#      loads without a word and runs a mismatched model. The 1214 table digests
#      are fixed here and old digests are named when verify finds them.
#   2. Mounting the 1017 vision sidecar. 1214 builds its sidecar from the 1214
#      weights; the launcher does not adopt another directory's file, and verify
#      checks the sidecar against the 1214 manifest.
#   3. Mixing the 1214 base with the 1017 packaging's file names. The file names
#      and expected size are the same across releases; only the manifest digests
#      separate them, so every part and the assembled base are checked against
#      the 1214 SHA256SUMS.
#   4. Starting or updating from an incomplete or stale manifest. download
#      resolves the latest Hub head with a complete SHA256SUMS (else the pin
#      bf762e52), refuses when the manifest lacks the 40 parts, base, vision
#      sidecar or both Engram tables, and update replaces only changed files.
#
# WHAT IS KNOWN ABOUT THE ARTIFACT (2026-12-14)
#   The card publishes DeepSeek's own benchmarks for the original checkpoint
#   (1214 vs 1017: Terminal-Bench 4.1 61.1 vs 39.2, Terminal-Bench Science 0.1
#   46.5 vs 11.3, SWE-sweep 13.1 vs 4.9, OSWorld V2.1 83.3 vs 74.9,
#   THU-ResearchMath 65.7 vs 42.7). Conversion fidelity and its own Spark speed
#   are not yet posted: the card's speed section is the 1017 hVQ measurement
#   (1,291-1,757 prefill and 30-36 decode tok/s at 2K-64K), explicitly not 1214.
#
# USAGE
#   bash scripts/start-ds41-1214.sh selftest
#   bash scripts/start-ds41-1214.sh preflight
#   bash scripts/start-ds41-1214.sh download    # latest payload revision, manifest-checked
#   bash scripts/start-ds41-1214.sh update      # check upstream and fetch changed files
#   bash scripts/start-ds41-1214.sh assemble    # 40 parts -> the base, hash-checked
#   bash scripts/start-ds41-1214.sh verify      # SHA256SUMS + the four identity digests
#   bash scripts/start-ds41-1214.sh build       # check (or build) the engine, and its floor
#   bash scripts/start-ds41-1214.sh start       # 0.0.0.0:8017
#   bash scripts/start-ds41-1214.sh install     # all of the above, then start
#   bash scripts/start-ds41-1214.sh stop | status | logs | test | plan | selftest
#
# OPTIONS (each is also an environment variable of the same name)
#   --dir DIR          fast-device root: vision sidecar, logs, pid files, KV store
#                      (default $HOME/models/ds41-1214-vq)
#   --gguf-dir DIR     where the parts land and the base is assembled
#                      (default /mnt/models/ds41-1214-vq)
#   --engram-dir DIR   the two 1214 Engram tables
#                      (default <--dir>/deepseek-engram)
#   --vision PATH      the 1214 vision sidecar (default <--dir>/DeepSeek-V4.1-Flash.vision.gguf)
#   --port N           listen port (default 8017, the next free after 8016)
#   --host ADDR        listen address (default 0.0.0.0)
#   --mtp-mode MODE    off | auto | on, the embedded DSpark drafter (default auto)
#   --mem-budget-mb N  the engine's load budget (default 110000)
#   --kv-disk-dir DIR  the disk-KV store (default <--dir>/kv); on by default
#   --kv-disk-space-mb N  the store's budget in MB (default: the engine's 4096)
#   --no-kv-disk       do not keep the store; a restart re-prefills
#   --engine-dir DIR   the ds4-dfm-rs tree (default $HOME/ds4-dfm-rs)
#   --server-bin PATH  the binary to run (default <--engine-dir>/ds4-server)
#   --hf-bin PATH      the Hugging Face CLI to use
#   --revision SHA     pin another revision of the repository (the Engram
#                      digests below stay pinned to the 1214 files)
#   --watchdog 0|1     memory watchdog (default 1)
#   --no-vision        serve text only; do not mount the vision tower
#   --no-build         never run make, even when the binary is missing
#   --no-start         everything except starting the server
#   --allow-shared     overrule the single-owner probe before starting
#   -h, --help         this text
#
# Notes
#   - The repository is public: no token is required and none is ever written
#     into this file. HF_TOKEN only raises the CDN rate limit.
#   - The context is not a flag on this family. The GGUF metadata carries
#     1,048,576 and the engine takes it from there; -c/--ctx is never passed.
#   - Thinking is off by default for this weight recipe (YoungAi's finding that it
#     under-weights stop decisions), and the card recommends temperature 1.0 with
#     top_p 1.0 sent explicitly in each request. This launcher sets neither: the
#     smoke test sends 0.
#   - start checks sizes; verify checks digests. Run verify at least once after a
#     fetch, and always after assemble.
#   - The two Engram tables are the only payload of this release that lives in a
#     subdirectory (deepseek-engram/). The HF CLI keeps the repository path under
#     --local-dir, so a fresh fetch arrives at <engram-dir>/deepseek-engram/.
#     download and verify move them up into <engram-dir> with a rename: nothing is
#     re-fetched.
#   - assemble and verify print one line per part and say how long each read is
#     expected to take; their long loops are never silent.
#   - The engine takes a single global lock: only one ds4 model can be resident.

set -Eeuo pipefail

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
REPO="${REPO:-Baekpica/DeepSeek-V4.1-Flash-1214-VQ-GGUF}"
# Known-good payload revision; when REVISION is empty, resolve_revision()
# follows the repository head whenever it carries a complete SHA256SUMS and
# falls back to this pin otherwise.
PIN=bf762e520282a34c64be67432441b00fc9a6ed16
REVISION="${REVISION:-}"

MODEL_DIR="${MODEL_DIR:-$HOME/models/ds41-1214-vq}"      # fast device
GGUF_DIR="${GGUF_DIR:-/mnt/models/ds41-1214-vq}"         # roomy volume
ENGRAM_DIR="${ENGRAM_DIR:-}"                              # resolved below if empty
VISION_PATH="${VISION_PATH:-}"                            # resolved below if empty
ENGINE_DIR="${ENGINE_DIR:-$HOME/ds4-dfm-rs}"
SERVER_BIN="${SERVER_BIN:-$ENGINE_DIR/ds4-server}"
HOST_ADDR="${HOST_ADDR:-0.0.0.0}"
# 8000 is the V4.1 port deployment, 8003 Qwen3.8, 8005 Bonsai, 8006 YoungAi V4.1,
# 8007 GLM-5.3 VQ, 8008 YoungAi 1017, 8009 GLM-5.3 Uncensored VQ, 8010 the 1017
# UNCENSORED VQ, 8011 MiniMax-M3.1-Flash VQ, 8012 MiMo-V2.6, 8013 Gemma-4 VQ,
# 8014 DeepSeek 1017 hVQ, 8015 Gemma-4 hVQ, 8016 ERNIE 5.5 and 8090 MiniMax-H3,
# so this one takes 8017.
PORT="${PORT:-8017}"
MTP_MODE="${MTP_MODE:-auto}"
BUDGET_MB="${BUDGET_MB:-110000}"
WATCHDOG="${WATCHDOG:-1}"
KV_DISK_DIR="${KV_DISK_DIR:-}"
KV_DISK_SPACE_MB="${KV_DISK_SPACE_MB:-}"
NO_KV_DISK="${NO_KV_DISK:-0}"
NO_VISION="${NO_VISION:-0}"
NO_BUILD="${NO_BUILD:-0}"
NO_START="${NO_START:-0}"
ALLOW_SHARED="${ALLOW_SHARED:-0}"
MAX_WORKERS="${MAX_WORKERS:-8}"
READY_TIMEOUT="${READY_TIMEOUT:-1200}"
START_FLOOR_MB="${START_FLOOR_MB:-100000}"
RUN_FLOOR_MB="${RUN_FLOOR_MB:-6000}"
KILL_MB="${KILL_MB:-2500}"

GGUF="DeepSeek-V4.1-Flash-vq8sh14-q4k-mtpnative.gguf"
VISION="DeepSeek-V4.1-Flash.vision.gguf"
ENGRAM_47="model-00047-of-00048.safetensors"
ENGRAM_48="model-00048-of-00048.safetensors"

# The card states the base layout and size are the 1017 release's; the two
# Engram sizes below are the 1214 files listed by the Hub on 2026-12-14. The
# vision sidecar size is the 1017 layout's until the 1214 file is uploaded and
# its manifest entry confirms it.
PARTS=40
PART_BYTES_BIG=2838915986      # parts 01-24
PART_BYTES_SMALL=2838915985    # parts 25-40
BASE_BYTES=113556639424
VISION_BYTES=971066016
ENGRAM_47_BYTES=101535150936
ENGRAM_48_BYTES=101537926640
EXPECTED_CORE_BYTES=317600783016   # base + vision + both tables, at the 1017 sizes

# The 1214 Engram digests are the two files currently in the repository, read
# from the Hub's LFS listing on 2026-12-14. They are NOT the 1017 or V4.1 files:
# the names and sizes match and the contents do not.
ENGRAM_47_SHA=d2f2b00b1913d0c508acee1c04051c648ce9dcf4e0328702fc5f0ed4d14dc7bf
ENGRAM_48_SHA=56f2a0e34e77d02ced3a9a25569283b1836dd0480faeb5c26811d9fdb70e9ead
# Old tables, same names and sizes, different bytes. Recognised so the refusal
# can name what it found instead of saying "unknown".
ENGRAM_1017_47_SHA=76a05106ece259be83d1bfea0dcb54f23377864ee60fd321690f35e6698a2af5
ENGRAM_1017_48_SHA=9dc51433e195bc78b5ad846b68643cc0351d3b174e5e4309222d3b7402c83afd
V41_ENGRAM_47_SHA=824db4881320407ac340736d14dcee5ecd748c27d0f5836b8127ecc2e3781b0f
V41_ENGRAM_48_SHA=976330f4954338e1ad8b508c32aa912032c7ad908959fd53c8307650fe4520ed
VISION_1017_SHA=3a8b194a011e630e8e49a51b5f4e9821e48a9e5674e678d52c0302d6b164698c

# The base and vision digests come from the pinned revision's SHA256SUMS once
# the 1214 payload is published; they are loaded by require_payload_manifest.
BASE_SHA=""
VISION_SHA=""

# The 1017 packagings' bases: same file name and size, different digests. Named
# when a base digest mismatch is reported.
OTHER_BASE_SHAS="d000e791 (1017 hVQ) 2680747e (1017 UNCENSORED VQ) 9f3afe6a (1017 VQ) 746fb52d (1017 iVQ) 0da4ae2d (wenzhouwu YoungAi 1017)"
# The 1017 hVQ prefill numbers used 58738c04 (PR #147 and #149); the 1214 card
# names no new commit. Advisory only: an older engine serves the file at old speed.
ENGINE_FLOOR=58738c04257cf630cac42fb57713de2ea103fd8e

PIDF="$MODEL_DIR/ds41-1214.pid"
SERVER_LOG="$MODEL_DIR/ds41-1214.log"
WD_PIDF="$MODEL_DIR/ds41-1214-watchdog.pid"
WD_LOG="$MODEL_DIR/ds41-1214-watchdog.log"

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
say()  { printf 'ds41-1214: %s\n' "$*"; }
warn() { printf 'ds41-1214: warning: %s\n' "$*" >&2; }
die()  { printf 'ds41-1214: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "missing command: $1"; }

avail_mb() { awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }
total_mb() { awk '/MemTotal/{print int($2/1024)}' /proc/meminfo; }
fsize()    { stat -L -c %s "$1" 2>/dev/null || echo 0; }
df_avail() { df -B1 --output=avail "$1" 2>/dev/null | tail -1 | tr -d ' \n' || true; }
df_target(){ df --output=target "$1" 2>/dev/null | tail -1 || true; }
human()    { awk -v b="$1" 'BEGIN{printf "%.1f GB", b/1000000000}'; }
sha_file() { sha256sum "$1" 2>/dev/null | cut -d' ' -f1; }
alive()    { [ -s "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }

part_name()  { printf '%s.part%s-of-40' "$GGUF" "$1"; }
# Counted from the directory rather than from a generated name list: `printf %02d`
# treats 08 and 09 as invalid octal, which silently lost two parts when the list
# was generated (found on the Spark, 2026-10-18).
parts_present() { find "$GGUF_DIR" -maxdepth 1 -name "$GGUF.part*-of-40" 2>/dev/null | wc -l; }
parts_partial() { find "$GGUF_DIR" -maxdepth 1 -name '*.part*.incomplete' 2>/dev/null | wc -l; }

# The manifest is the source of the base and vision digests: they are read
# from the resolved revision's SHA256SUMS rather than hardcoded. The Engram
# digests below are pinned and cross-checked against that manifest. The payload
# was published on 2026-12-15; update follows a newer manifest and replaces
# only files whose digests changed.
manifest_path() {
    if [ -s "$GGUF_DIR/SHA256SUMS" ]; then printf '%s' "$GGUF_DIR/SHA256SUMS"
    elif [ -s "$MODEL_DIR/SHA256SUMS" ]; then printf '%s' "$MODEL_DIR/SHA256SUMS"
    else return 1; fi
}

manifest_sha() {   # $1 manifest, $2 exact path in SHA256SUMS
    [ -s "$1" ] || return 1
    awk -v f="$2" '$2 == f {print $1; found=1} END {exit !found}' "$1" 2>/dev/null | head -1
}

manifest_complete_file() {   # $1 = manifest path
    local m="$1"
    [ -s "$m" ] || return 1
    [ -n "$(manifest_sha "$m" "$GGUF")" ] || return 1
    [ -n "$(manifest_sha "$m" "$VISION")" ] || return 1
    [ -n "$(manifest_sha "$m" "deepseek-engram/$ENGRAM_47")" ] || return 1
    [ -n "$(manifest_sha "$m" "deepseek-engram/$ENGRAM_48")" ] || return 1
    local i p
    for i in $(seq -w 1 40); do
        p=$(part_name "$i")
        [ -n "$(manifest_sha "$m" "$p")" ] || return 1
    done
    return 0
}

manifest_complete() {
    local m; m=$(manifest_path) || return 1
    manifest_complete_file "$m"
}

saved_revision() {
    [ -s "$GGUF_DIR/.revision" ] && cat "$GGUF_DIR/.revision"
}

# Follow the repository head when it publishes a complete payload manifest;
# otherwise use the known-good pin. An explicit --revision/REVISION wins.
resolve_revision() {
    [ -n "$REVISION" ] && return 0
    local head="" m=""
    if command -v curl >/dev/null 2>&1; then
        head=$(curl -fsSL --max-time 30 "https://huggingface.co/api/models/$REPO" 2>/dev/null \
            | sed -n 's/.*"sha":"\([0-9a-f]\{40\}\)".*/\1/p' | head -1)
        if [ -n "$head" ]; then
            m=$(mktemp "${TMPDIR:-/tmp}/ds41-1214-manifest.XXXXXX")
            if curl -fsSL --max-time 30 "https://huggingface.co/$REPO/resolve/$head/SHA256SUMS" -o "$m" 2>/dev/null \
               && manifest_complete_file "$m"; then
                rm -f "$m"; REVISION="$head"
                say "resolved latest payload revision $REVISION"
                return 0
            fi
            rm -f "$m"
            warn "latest revision $head has no complete SHA256SUMS payload; using pinned $PIN"
        fi
    fi
    REVISION="$PIN"
    return 0
}

# Fetch the manifest for the resolved revision. When its payload digests differ
# from the manifest already on disk, remove only the superseded files so the
# fetch below replaces them; unchanged parts stay on disk.
refresh_manifest() {
    local newm="$GGUF_DIR/.SHA256SUMS.new"
    local oldm; oldm=$(manifest_path || true)
    if command -v curl >/dev/null 2>&1; then
        if ! curl -fsSL --max-time 30 "https://huggingface.co/$REPO/resolve/$REVISION/SHA256SUMS" -o "$newm" 2>/dev/null; then
            rm -f "$newm"
            [ -n "$oldm" ] || die "cannot fetch SHA256SUMS at $REPO@$REVISION and none is on disk"
            say "warning: could not fetch SHA256SUMS from the Hub; using the existing manifest"
            return 0
        fi
    else
        die "curl is required to fetch the current SHA256SUMS"
    fi
    manifest_complete_file "$newm" \
        || { rm -f "$newm"; die "SHA256SUMS at $REPO@$REVISION does not list the full payload (40 parts, base, vision sidecar and both Engram tables)"; }
    if [ -n "$oldm" ] && cmp -s "$oldm" "$newm"; then
        rm -f "$newm"
        return 0
    fi
    if [ -n "$oldm" ]; then
        say "payload manifest changed at $REPO@$REVISION; removing superseded files"
        local name os ns
        for name in "$GGUF" "$VISION" "deepseek-engram/$ENGRAM_47" "deepseek-engram/$ENGRAM_48"; do
            os=$(manifest_sha "$oldm" "$name" || true)
            ns=$(manifest_sha "$newm" "$name")
            if [ "$os" != "$ns" ]; then
                case "$name" in
                    "$GGUF") rm -f "$GGUF_DIR/$GGUF"; say "  removed stale $name";;
                    "$VISION") rm -f "$VISION_PATH" "$VISION_PATH.incomplete"; say "  removed stale $name";;
                    "deepseek-engram/$ENGRAM_47") rm -f "$ENGRAM_DIR/$ENGRAM_47" "$ENGRAM_DIR/$ENGRAM_47.incomplete"; say "  removed stale $name";;
                    "deepseek-engram/$ENGRAM_48") rm -f "$ENGRAM_DIR/$ENGRAM_48" "$ENGRAM_DIR/$ENGRAM_48.incomplete"; say "  removed stale $name";;
                esac
            fi
        done
        local i p
        for i in $(seq -w 1 40); do
            p=$(part_name "$i")
            os=$(manifest_sha "$oldm" "$p" || true)
            ns=$(manifest_sha "$newm" "$p")
            if [ "$os" != "$ns" ]; then
                rm -f "$GGUF_DIR/$p" "$GGUF_DIR/$p.incomplete"
                say "  removed superseded $p"
            fi
        done
        rm -f "$(verify_mark_path)" 2>/dev/null || true
    else
        say "installing manifest at $REPO@$REVISION"
    fi
    mv -f "$newm" "$GGUF_DIR/SHA256SUMS"
    printf '%s\n' "$REVISION" >"$GGUF_DIR/.revision"
}

require_payload_manifest() {
    local m
    m=$(manifest_path) || die "no SHA256SUMS on the box (looked in $GGUF_DIR and $MODEL_DIR). Run: bash $0 download"
    manifest_complete \
        || die "$m does not list the 1214 payload (base, vision sidecar, both Engram tables and all $PARTS parts). Run: bash $0 download to refresh the manifest at $REPO@${REVISION:-latest}."
    BASE_SHA=$(manifest_sha "$m" "$GGUF")
    VISION_SHA=$(manifest_sha "$m" "$VISION")
    [ -n "$BASE_SHA" ] && [ -n "$VISION_SHA" ] || die "could not read the base or vision digest from $m"
}

# Which release's Engram tables are in ENGRAM_DIR: 1214, 1017, v41, or unknown.
# HASHES 203 GB, so it is called only by verify, where that read is the point.
# Every other caller uses engram_ok() (sizes) plus the verify marker.
engram_identity() {
    local a b
    a=$(sha_file "$ENGRAM_DIR/$ENGRAM_47"); b=$(sha_file "$ENGRAM_DIR/$ENGRAM_48")
    if [ "$a" = "$ENGRAM_47_SHA" ] && [ "$b" = "$ENGRAM_48_SHA" ]; then printf '1214'
    elif [ "$a" = "$ENGRAM_1017_47_SHA" ] && [ "$b" = "$ENGRAM_1017_48_SHA" ]; then printf '1017'
    elif [ "$a" = "$V41_ENGRAM_47_SHA" ] && [ "$b" = "$V41_ENGRAM_48_SHA" ]; then printf 'v41'
    else printf 'unknown'; fi
}

engram_ok() {   # sizes only: cheap, and the only test that does not read 203 GB
    [ -n "$ENGRAM_DIR" ] || return 1
    [ "$(fsize "$ENGRAM_DIR/$ENGRAM_47")" = "$ENGRAM_47_BYTES" ] || return 1
    [ "$(fsize "$ENGRAM_DIR/$ENGRAM_48")" = "$ENGRAM_48_BYTES" ] || return 1
    return 0
}

# The two Engram tables are the only payload of this release that the repository
# keeps in a subdirectory (deepseek-engram/), and the HF CLI preserves the
# repository path under --local-dir: `hf download --include "deepseek-engram/*"
# --local-dir D` writes D/deepseek-engram/<file>, not D/<file>. Measured against
# huggingface_hub 1.23.0 on 2026-10-18 with the sibling repository and a 264 KB
# subdirectory file: `--include "docs/*" --local-dir X` produced X/docs/img/....,
# while a top-level include produced X/<file>. Everything else this script fetches
# (the 40 parts, SHA256SUMS, the docs, the vision sidecar) is at the repository
# root, which is why only these two arrive one level too deep.
engram_nested_dir() {   # prints the one-level-deep directory, when that is where the tables are
    local d
    [ -n "$ENGRAM_DIR" ] || return 1
    d="$ENGRAM_DIR/deepseek-engram"
    [ -d "$d" ] || return 1
    engram_ok && return 1
    [ "$(fsize "$d/$ENGRAM_47")" = "$ENGRAM_47_BYTES" ] || return 1
    [ "$(fsize "$d/$ENGRAM_48")" = "$ENGRAM_48_BYTES" ] || return 1
    printf '%s' "$d"
}

# True when the tables are on this disk in either place a fetch can put them, so
# the space arithmetic does not ask for 203 GB that are already here.
engram_here() { engram_ok || [ -n "$(engram_nested_dir || true)" ]; }

# Adopts a fetch that landed one level deep by moving the two tables up. That is a
# rename inside one filesystem, so no byte is copied; if the two directories are on
# different filesystems (a mount point in between) it refuses instead of silently
# copying 203 GB.
adopt_nested_engram() {
    local d f dev_nested dev_top
    d=$(engram_nested_dir) || return 1
    dev_nested=$(stat -L -c %d "$d" 2>/dev/null || echo -)
    dev_top=$(stat -L -c %d "$ENGRAM_DIR" 2>/dev/null || echo +)
    if [ "$dev_nested" != "$dev_top" ]; then
        warn "the Engram tables are in $d, on a different filesystem from $ENGRAM_DIR; moving them would copy 203 GB"
        warn "  move them yourself, or run everything with --engram-dir $d"
        return 1
    fi
    say "engram: the two tables are in $d, one level too deep (the HF CLI keeps the repository path under --local-dir)"
    say "        moving them up into $ENGRAM_DIR: a rename, nothing is copied or re-downloaded"
    for f in "$ENGRAM_47" "$ENGRAM_48"; do
        mv "$d/$f" "$ENGRAM_DIR/$f" || { warn "could not move $d/$f up into $ENGRAM_DIR"; return 1; }
    done
    rmdir "$d" 2>/dev/null || true
    say "        sizes now $ENGRAM_47=$(fsize "$ENGRAM_DIR/$ENGRAM_47") and $ENGRAM_48=$(fsize "$ENGRAM_DIR/$ENGRAM_48")"
    return 0
}

# Nothing is adopted from the 1017 directories: 1214 changed both Engram tables
# and its vision sidecar is built from 1214 weights. A copy the user points at
# explicitly is still checked by verify against the 1214 digests.
resolve_engram_dir() {
    [ -n "$ENGRAM_DIR" ] || ENGRAM_DIR="$MODEL_DIR/deepseek-engram"
}

resolve_vision_path() {
    [ -n "$VISION_PATH" ] || VISION_PATH="$MODEL_DIR/$VISION"
}

base_ok()  { [ "$(fsize "$GGUF_DIR/$GGUF")" = "$BASE_BYTES" ]; }
vision_ok() { [ "$(fsize "$VISION_PATH")" = "$VISION_BYTES" ]; }

# --------------------------------------------------------------------------
# The verification record. `verify` hashes the four identity files and writes what
# it proved; `start` refuses to serve unless the record still matches the bytes on
# disk (size and mtime for each file), so the expensive read happens once per
# fetch instead of once per start - and a table set that is swapped afterwards for
# one of the same size is caught by the mtime.
# --------------------------------------------------------------------------
verify_mark_path() { printf '%s/.verified' "$MODEL_DIR"; }

# 0 when the verification record already fingerprints this file at this size and
# mtime, i.e. verify hashed exactly these bytes and recorded them. Used to adopt a
# file that is already proven without reading it again: hashing 971 MB on every
# start is exactly what the record exists to avoid.
fp_recorded() {
    local m; m=$(verify_mark_path)
    [ -f "$m" ] || return 1
    grep -qxF "fp $1 $(fsize "$1") $(stat -L -c %Y "$1" 2>/dev/null || echo -)" "$m"
}

fingerprint() {
    local p
    for p in "$GGUF_DIR/$GGUF" "$VISION_PATH" \
             "${ENGRAM_DIR:+$ENGRAM_DIR/$ENGRAM_47}" "${ENGRAM_DIR:+$ENGRAM_DIR/$ENGRAM_48}"; do
        [ -n "$p" ] || continue
        if [ -f "$p" ]; then
            printf 'fp %s %s %s\n' "$p" "$(fsize "$p")" "$(stat -L -c %Y "$p" 2>/dev/null || echo -)"
        else
            printf 'fp %s absent -\n' "$p"
        fi
    done
}

write_verify_mark() {
    local m; m=$(verify_mark_path)
    # The record lives in the state directory, which only download used to create.
    # verify can be the first thing run against a box whose payload was placed by
    # hand, and then the redirect fails and every digest proof is thrown away
    # (found on the Spark, 2026-10-18: "line 368: .verified: No such file or
    # directory" after all four digests had matched).
    mkdir -p "$MODEL_DIR" 2>/dev/null || { warn "cannot create the state directory $MODEL_DIR"; return 1; }
    { printf '# written by start-ds41-1214.sh verify at %s\n' "$(date -Is)"
      printf 'repo %s\n' "$REPO"
      printf 'revision %s\n' "${REVISION:-$(saved_revision || true)}"
      printf 'base_sha %s\n' "$BASE_SHA"
      printf 'vision_sha %s\n' "$VISION_SHA"
      printf 'engram47_sha %s\n' "$ENGRAM_47_SHA"
      printf 'engram48_sha %s\n' "$ENGRAM_48_SHA"
      fingerprint
    } >"$m" 2>/dev/null || { warn "could not write the verification record at $m"; return 1; }
    return 0
}

# 0 when a verification record exists and still describes what is on disk.
verify_mark_ok() {
    local m; m=$(verify_mark_path)
    [ -f "$m" ] || return 1
    diff -q <(grep '^fp ' "$m") <(fingerprint) >/dev/null 2>&1
}

# --------------------------------------------------------------------------
# preflight
# --------------------------------------------------------------------------
preflight() {
    local fatal=0
    resolve_engram_dir
    resolve_vision_path

    if [ "$(uname -s)/$(uname -m)" = "Linux/aarch64" ]; then
        say "arch ok: Linux/aarch64"
    else
        warn "this is $(uname -s)/$(uname -m); the ds4 CUDA host and its kernels target the DGX Spark (sm_121)"; fatal=1
    fi

    if command -v nvidia-smi >/dev/null 2>&1; then
        local gpu; gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
        case "$gpu" in
            *GB10*) say "gpu ok: $gpu";;
            *) warn "GPU is '$gpu'; the CUDA kernels are built for GB10 (sm_121)"; fatal=1;;
        esac
    else
        warn "nvidia-smi not found: no NVIDIA driver on this machine"; fatal=1
    fi

    local ldc miss=() lib
    ldc=$(command -v ldconfig || echo /sbin/ldconfig)
    if [ -x "$ldc" ]; then
        for lib in libcudart.so.13 libcublas.so.13 libcublasLt.so.13; do
            "$ldc" -p 2>/dev/null | grep -q "$lib" || miss+=("$lib")
        done
        if [ "${#miss[@]}" -eq 0 ]; then
            say "cuda ok: CUDA 13 runtime registered with ldconfig"
        else
            warn "not in the ldconfig cache: ${miss[*]} (the CUDA 13 runtime is required; DGX OS ships it)"; fatal=1
        fi
    else
        warn "ldconfig not found; cannot check the CUDA 13 runtime"
    fi

    local t; t=$(total_mb)
    if [ "$t" -ge 115000 ]; then
        say "memory ok: ${t} MB total   (the base is about 106 GiB resident at run time)"
    else
        warn "only ${t} MB of memory; this base is about 106 GiB resident, and the card's serving line budgets 110000 MB"; fatal=1
    fi
    say "memory available now: $(avail_mb) MB (start refuses below ${START_FLOOR_MB} MB)"

    mkdir -p "$MODEL_DIR" "$GGUF_DIR" "$ENGRAM_DIR" 2>/dev/null \
        || { warn "cannot create one of $MODEL_DIR, $GGUF_DIR, $ENGRAM_DIR"; fatal=1; }

    local free need
    # The parts assemble in place, so the roomy volume needs the payload plus one
    # part of slack (the card's own loop deletes each part as it lands).
    need=0
    base_ok || need=$((BASE_BYTES + PART_BYTES_BIG))
    free=$(df_avail "$GGUF_DIR")
    if [ -n "$free" ] && [ "$free" -gt "$need" ]; then
        say "base volume ok: $(human $need) still to fetch, $(human $free) free on $(df_target "$GGUF_DIR")"
    else
        warn "$(df_target "$GGUF_DIR") has $(human ${free:-0}) free; the base alone needs $(human $need), assembly in place included"; fatal=1
    fi

    need=0
    vision_ok || need=$((need + VISION_BYTES))
    engram_here || need=$((need + ENGRAM_47_BYTES + ENGRAM_48_BYTES))
    free=$(df_avail "$MODEL_DIR")
    if [ -n "$free" ] && [ "$free" -gt "$need" ]; then
        say "fast volume ok: $(human $need) still to fetch, $(human $free) free on $(df_target "$MODEL_DIR")"
    else
        warn "$(df_target "$MODEL_DIR") has $(human ${free:-0}) free; the vision sidecar and the tables need $(human $need) there"
        warn "point --dir (or --engram-dir) at a volume with room; none of the 1017 tables or sidecar is reused, because 1214 changed both tables and the vision weights"; fatal=1
    fi

    # What is already here, by identity rather than by name.
    if base_ok; then
        say "base ok: $GGUF_DIR/$GGUF is $(human "$BASE_BYTES") (assembled)"
    else
        local par=""
        [ "$(parts_partial)" != 0 ] && par=" ($(parts_partial) PARTIAL)"
        say "base: $(parts_present)/$PARTS parts present in $GGUF_DIR$par"
        say "the assembled base's digest is checked by assemble and verify, not here"
    fi
    vision_ok || warn "vision sidecar not present yet at $VISION_PATH"
    if engram_ok; then
        say "engram: both files are present at the published sizes in $ENGRAM_DIR"
        say "        the digests are what separates these 1214 tables from the 1017 and V4.1 ones, which carry the same names and sizes; verify proves them"
    else
        local nd; nd=$(engram_nested_dir || true)
        if [ -n "$nd" ]; then
            say "engram: the two tables are complete but one level too deep in $nd; download or verify moves them up with a rename (nothing is re-fetched)"
        else
            say "engram: will be fetched into $ENGRAM_DIR ($(human $((ENGRAM_47_BYTES + ENGRAM_48_BYTES))))"
        fi
    fi
    if verify_mark_ok; then
        say "verification record ok: $(verify_mark_path) matches the bytes on disk"
    else
        say "verification record: none, or stale ($(verify_mark_path)); run verify before start"
    fi

    if [ -x "$SERVER_BIN" ]; then
        say "runtime ok: $SERVER_BIN"
        local help; help=$("$SERVER_BIN" --help 2>&1 || true)
        local gap=()
        # The disk store is optional, so its flag is required only when start asks
        # for it; an engine too old to carry it must not be handed the directory.
        local flags=(--engram-dir --vision-gguf --mem-budget-mb --mtp-mode)
        [ -n "$KV_DISK_DIR" ] && flags+=(--kv-disk-dir)
        for f in "${flags[@]}"; do
            case "$help" in
                *"$f"*) ;;
                *) gap+=("$f");;
            esac
        done
        if [ "${#gap[@]}" -eq 0 ]; then
            say "runtime ok: advertises --engram-dir, --vision-gguf, --mem-budget-mb and --mtp-mode"
            [ -n "$KV_DISK_DIR" ] && say "runtime ok: advertises --kv-disk-dir, which this start asks for"
        else
            warn "$SERVER_BIN does not advertise ${gap[*]}: it predates the DeepSeek V4.1 route (PR #80) or its vision sidecar (PR #83); rebuild with: cd $ENGINE_DIR && make cuda-spark"; fatal=1
        fi
        engine_floor
    else
        warn "no executable at $SERVER_BIN; build the host with: cd $ENGINE_DIR && make cuda-spark"; fatal=1
    fi

    # The disk store, when start will ask for it. The engine refuses the directory
    # rather than degrading, so the writability and the room are checked here.
    if [ -n "$KV_DISK_DIR" ]; then
        local budget="${KV_DISK_SPACE_MB:-4096}"
        if mkdir -p "$KV_DISK_DIR" 2>/dev/null; then
            local kdfree; kdfree=$(df_avail "$KV_DISK_DIR")
            if [ -n "$kdfree" ] && [ "$kdfree" -gt $((budget * 1000000)) ]; then
                say "kv disk ok: $KV_DISK_DIR on $(df_target "$KV_DISK_DIR"), $(human "$kdfree") free against a ${budget} MB budget"
            else
                warn "the KVC disk store at $KV_DISK_DIR has $(human "${kdfree:-0}") free and a ${budget} MB budget; lower --kv-disk-space-mb or point --kv-disk-dir elsewhere"
                fatal=1
            fi
        else
            warn "cannot create the KVC disk store directory $KV_DISK_DIR"; fatal=1
        fi
    fi

    if command -v curl >/dev/null 2>&1; then
        local busy=() p
        for p in 8000 8001 8002 8003 8004 8005 8006 8007 8008 8009 8010 8011 8012 8013 8014 8015 8016; do
            curl -fsS --max-time 2 "http://127.0.0.1:$p/v1/models" >/dev/null 2>&1 && busy+=("$p")
        done
        [ "${#busy[@]}" -gt 0 ] && warn "these ports already serve a model: ${busy[*]} - the engine's lock will refuse this start"
        if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
            warn "port $PORT already answers /v1/models; pick another with --port"; fatal=1
        fi
    fi
    local owners; owners=$(other_owners)
    [ -n "$owners" ] && warn "a ds4 owner is already running: $owners"

    [ "$fatal" = 0 ] && say "preflight: this machine can run the artifact" || return 1
}

# Advisory: the speed table needs the tensor-core prefill kernels, and the serving
# check ran a slightly older commit. Neither is fatal - the file serves on any
# build that has the V4.1 route - so this reports and does not fail.
engine_floor() {
    [ -d "$ENGINE_DIR/.git" ] || { say "engine floor: cannot tell ($ENGINE_DIR is not a git checkout)"; return 0; }
    if ! git -C "$ENGINE_DIR" cat-file -e "$ENGINE_FLOOR^{commit}" 2>/dev/null; then
        say "engine floor: cannot tell ($ENGINE_FLOOR is not in this checkout; git -C $ENGINE_DIR fetch)"
        return 0
    fi
    local head; head=$(git -C "$ENGINE_DIR" rev-parse --short HEAD 2>/dev/null || echo '?')
    if git -C "$ENGINE_DIR" merge-base --is-ancestor "$ENGINE_FLOOR" HEAD 2>/dev/null; then
        say "engine floor ok: $head carries 58738c04 (PR #147 and #149, the tensor-core VQ prefill the 1017 hVQ sweep used)"
    else
        warn "the engine at $head is older than 58738c04: this artifact serves, but prefill will be the pre-#147 path (the 1017 hVQ sweep put that at 955.5 tok/s median against 1,662.2 after); update with: git -C $ENGINE_DIR pull && bash $0 build"
    fi
}

other_owners() { pgrep -af 'ds4(-server|-bench)?($| )' | grep -v "$$" || true; }

# --------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------
cmd_plan() {
    resolve_engram_dir
    resolve_vision_path
    say "fast root:     $MODEL_DIR    (vision sidecar, logs, pid files)"
    say "gguf root:     $GGUF_DIR    (the 40 parts and the assembled base)"
    say "engram dir:    $ENGRAM_DIR"
    say "runtime:       $SERVER_BIN"
    say "serve:         $HOST_ADDR:$PORT, mtp $MTP_MODE, budget ${BUDGET_MB} MB, watchdog below ${KILL_MB} MB"
    local kv_line="off (--no-kv-disk: a restart re-prefills)"
    if [ -n "$KV_DISK_DIR" ]; then
        if [ -d "$KV_DISK_DIR" ]; then
            kv_line="$KV_DISK_DIR, budget ${KV_DISK_SPACE_MB:-4096} MB, $(human "$(df_avail "$KV_DISK_DIR")") free on $(df_target "$KV_DISK_DIR") (K_pre and K_turn; a restart prefers K_turn)"
        else
            kv_line="$KV_DISK_DIR, budget ${KV_DISK_SPACE_MB:-4096} MB, not created yet (K_pre and K_turn; a restart prefers K_turn)"
        fi
    fi
    say "kv disk:       $kv_line"
    say ""
    say "artifacts   $REPO @ ${REVISION:-main}"
    say "  base      $GGUF   $PARTS parts -> $(human $BASE_BYTES)   $(base_ok && echo assembled || echo "$(parts_present)/$PARTS parts")"
    say "            part sizes $PART_BYTES_BIG (01-24) and $PART_BYTES_SMALL (25-40)"
    say "            digest $(manifest_sha "$(manifest_path || true)" "$GGUF" 2>/dev/null || true)   (from SHA256SUMS when published)"
    say "  vision    $VISION   $(human $VISION_BYTES)   $(vision_ok && echo present || echo absent)"
    say "            digest $(manifest_sha "$(manifest_path || true)" "$VISION" 2>/dev/null || true)   (from SHA256SUMS when published)"
    say "  engram    $ENGRAM_47 + $ENGRAM_48   $(human $((ENGRAM_47_BYTES + ENGRAM_48_BYTES)))"
    say "            digests $ENGRAM_47_SHA and $ENGRAM_48_SHA   $(engram_ok && echo present || (engram_here && echo present-one-level-deep || echo absent)) (digests proven by verify)"
    say "  sidecar   none ships with this artifact"
    say ""
    say "the command start would run:"
    say "  $SERVER_BIN --cuda -m $GGUF_DIR/$GGUF \\"
    say "      --engram-dir $ENGRAM_DIR \\"
    [ "$NO_VISION" = 1 ] || say "      --vision-gguf $VISION_PATH \\"
    [ -n "$KV_DISK_DIR" ] && say "      --kv-disk-dir $KV_DISK_DIR \\"
    [ -n "$KV_DISK_SPACE_MB" ] && say "      --kv-disk-space-mb $KV_DISK_SPACE_MB \\"
    say "      --mtp-mode $MTP_MODE --mem-budget-mb $BUDGET_MB --host $HOST_ADDR --port $PORT"
    say "  (no -c: this family takes its 1,048,576 context from the GGUF metadata)"
    say ""
    local need_gguf=0 need_fast=0
    base_ok || need_gguf=$((BASE_BYTES + PART_BYTES_BIG))
    vision_ok || need_fast=$((need_fast + VISION_BYTES))
    engram_here || need_fast=$((need_fast + ENGRAM_47_BYTES + ENGRAM_48_BYTES))
    say "still to fetch: $(human $need_gguf) on $(df_target "$GGUF_DIR") ($(human "$(df_avail "$GGUF_DIR")") free)"
    say "                $(human $need_fast) on $(df_target "$MODEL_DIR") ($(human "$(df_avail "$MODEL_DIR")") free)"
    say "expected core payload $(human $EXPECTED_CORE_BYTES) (base, sidecar and both tables at the 1017 sizes); 1214 changed all of them, so none is reused from 1017"
    engine_floor
}

# --------------------------------------------------------------------------
# hugging face CLI
# --------------------------------------------------------------------------
ensure_hf() {
    if [ -n "${HF_BIN:-}" ]; then HF="$HF_BIN"; return; fi
    if command -v hf >/dev/null 2>&1 && hf download --help >/dev/null 2>&1; then HF=hf; return; fi
    if command -v huggingface-cli >/dev/null 2>&1; then HF=huggingface-cli; return; fi
    if [ -x "$HOME/hfenv/bin/hf" ]; then HF="$HOME/hfenv/bin/hf"; return; fi
    die "no Hugging Face CLI found (looked for hf, huggingface-cli and ~/hfenv/bin/hf); install huggingface_hub"
}

# --include is what routes each half of the payload to its own volume. It is
# probed rather than assumed: without it the fetch cannot be split, and fetching
# 203 GB of tables onto the base volume would be the wrong layout.
hf_download() {   # $1 = target dir, rest = include patterns
    local target="$1"; shift
    "$HF" download --help 2>&1 | grep -q -- '--include' \
        || die "$HF does not support --include, which is how this script sends the parts, the vision sidecar and the tables to their own volumes. Upgrade huggingface_hub."
    export HF_HUB_MAX_WORKERS="$MAX_WORKERS"
    export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-120}"
    [ -n "${ENDPOINT:-}" ] && export HF_ENDPOINT="$ENDPOINT"
    [ "${NO_XET:-0}" = 1 ] && export HF_HUB_DISABLE_XET=1
    local -a rev=() inc=()
    [ -n "$REVISION" ] && rev=(--revision "$REVISION")
    local p; for p in "$@"; do inc+=(--include "$p"); done
    mkdir -p "$target"
    "$HF" download "$REPO" "${rev[@]}" "${inc[@]}" --local-dir "$target" --max-workers "$MAX_WORKERS"
}

# --------------------------------------------------------------------------
# download, assemble, verify
# --------------------------------------------------------------------------
cmd_download() {
    resolve_engram_dir
    resolve_vision_path
    adopt_nested_engram || true      # a fetch that landed one level deep is moved up, not re-fetched
    ensure_hf
    mkdir -p "$GGUF_DIR" "$MODEL_DIR" "$ENGRAM_DIR"

    # Resolve the latest revision that publishes a complete manifest, then
    # refresh the local manifest and prune only superseded files so new or
    # changed upstream files are fetched while unchanged parts are reused.
    resolve_revision
    say "checking the 1214 manifest at $REPO@$REVISION"
    refresh_manifest
    require_payload_manifest

    if base_ok && vision_ok && engram_ok; then
        say "already downloaded: the base, the vision sidecar and both Engram tables are present at the published sizes"
        return 0
    fi

    local free
    if ! base_ok; then
        free=$(df_avail "$GGUF_DIR")
        [ -z "$free" ] || [ "$free" -gt $((BASE_BYTES + PART_BYTES_BIG)) ] \
            || die "$(df_target "$GGUF_DIR") has $(human ${free:-0}) free; the parts need $(human $((BASE_BYTES + PART_BYTES_BIG))) including assembly in place"
        say "fetching the 40 base parts into $GGUF_DIR ($(human $BASE_BYTES)), resumable"
        say "  the CLI prints its own progress bars; it is quiet for a while first while it resolves the file list"
        hf_download "$GGUF_DIR" "$GGUF.part*-of-40" SHA256SUMS RECIPE.md EVALUATION.md SOURCE.md \
            || die "the parts fetch failed; run the same command again to resume"
        say "parts: $(parts_present)/$PARTS present"
    else
        say "the base is already assembled at $GGUF_DIR/$GGUF"
    fi

    if ! vision_ok; then
        say "fetching the vision sidecar into $MODEL_DIR ($(human $VISION_BYTES))"
        hf_download "$MODEL_DIR" "$VISION" || die "the vision fetch failed; run the same command again to resume"
    else
        say "the vision sidecar is already present at $VISION_PATH"
    fi

    if engram_ok; then
        say "using the Engram tables already in $ENGRAM_DIR (sizes match; verify proves the digests)"
    else
        free=$(df_avail "$ENGRAM_DIR" 2>/dev/null || true)
        [ -z "$free" ] || [ "$free" -gt $((ENGRAM_47_BYTES + ENGRAM_48_BYTES)) ] \
            || die "$(df_target "$ENGRAM_DIR") has $(human ${free:-0}) free; the two tables need $(human $((ENGRAM_47_BYTES + ENGRAM_48_BYTES)))"
        say "fetching the two 1214 Engram tables into $ENGRAM_DIR ($(human $((ENGRAM_47_BYTES + ENGRAM_48_BYTES))))"
        hf_download "$ENGRAM_DIR" "deepseek-engram/*" || die "the Engram fetch failed; run the same command again to resume"
    fi

    # Sizes first, so a truncated file is named before any hashing starts.
    [ "$(parts_present)" = "$PARTS" ] || die "the fetch finished but only $(parts_present)/$PARTS parts are present"
    [ "$(parts_partial)" = 0 ] || die "the fetch left $(parts_partial) partial file(s); re-run to resume"
    vision_ok || die "the vision sidecar is not the published size: $(fsize "$VISION_PATH") against $VISION_BYTES bytes"
    # The HF CLI preserves the repository path under --local-dir, so a fresh
    # fetch of deepseek-engram/* lands at $ENGRAM_DIR/deepseek-engram/. Move it
    # up now, after the fetch; the earlier adoption ran before anything arrived.
    if ! engram_ok; then
        adopt_nested_engram || true
    fi
    if ! engram_ok; then
        local nd; nd=$(engram_nested_dir || true)
        [ -z "$nd" ] \
            || die "the Engram tables are complete but sit one level too deep in $nd and could not be moved up; run everything with --engram-dir $nd, or move the two files into $ENGRAM_DIR yourself"
        die "the Engram tables are not at the published sizes in $ENGRAM_DIR: $ENGRAM_47 is $(fsize "$ENGRAM_DIR/$ENGRAM_47") of $ENGRAM_47_BYTES bytes, $ENGRAM_48 is $(fsize "$ENGRAM_DIR/$ENGRAM_48") of $ENGRAM_48_BYTES. Re-run the same command to resume."
    fi
    say "sizes ok. Next: bash $0 assemble (verifies each part as it lands), then bash $0 verify"
}

cmd_update() {
    resolve_engram_dir
    resolve_vision_path
    cmd_download "$@"
    say "update check complete at revision ${REVISION:-$(saved_revision || true)}"
}

cmd_assemble() {
    resolve_engram_dir
    [ -f "$GGUF_DIR/SHA256SUMS" ] || die "$GGUF_DIR/SHA256SUMS is missing; run download first"
    require_payload_manifest
    need sha256sum
    if base_ok; then
        say "the base is already assembled ($(human "$BASE_BYTES")); checking its digest"
        local d; d=$(sha_file "$GGUF_DIR/$GGUF")
        [ "$d" = "$BASE_SHA" ] || die "the assembled base hashes to $d, not $BASE_SHA. Delete it and re-run assemble."
        say "base digest ok: $BASE_SHA"
        return 0
    fi
    # A base file that is neither absent nor the published size is the wreck of an
    # interrupted assembly. It cannot be continued: the loop deletes each part as
    # it appends it, so the parts already inside it are gone from disk. Say that
    # plainly instead of letting the parts check below report a puzzle.
    local have; have=$(fsize "$GGUF_DIR/$GGUF")
    if [ "$have" != 0 ] && [ "$have" != "$BASE_BYTES" ]; then
        die "$GGUF_DIR/$GGUF exists but is $(human "$have") of $(human $BASE_BYTES): an interrupted assemble.
       The parts it already appended were deleted, so they must be fetched again:
         rm '$GGUF_DIR/$GGUF'
         bash $0 download
         bash $0 assemble"
    fi
    [ "$(parts_present)" = "$PARTS" ] || die "only $(parts_present)/$PARTS parts are present; run download first"

    # The card's own loop: append each part and delete it as it lands, so only one
    # part of extra room is ever needed. Each part is hashed against the release's
    # SHA256SUMS before it is appended, so a wrong or truncated part never enters
    # the base. The loop prints one line per part: hashing 2.8 GB and appending it
    # takes seconds, so silence here read as a hang (reported on the Spark,
    # 2026-10-18).
    say "assembling $PARTS parts into $GGUF_DIR/$GGUF; each part is verified against SHA256SUMS, appended, then removed"
    say "  one line per part; expect about $((PARTS * 5))s in total on a fast volume"
    local i p sz acc=0 t0=$SECONDS
    for i in $(seq -w 1 40); do
        p=$(part_name "$i")
        [ -f "$GGUF_DIR/$p" ] || die "missing $p"
        sz=$(fsize "$GGUF_DIR/$p")
        ( cd "$GGUF_DIR" && grep -qF "  $p" SHA256SUMS ) || die "$p is not in $GGUF_DIR/SHA256SUMS; this is not the pinned revision's part set"
        ( cd "$GGUF_DIR" && grep -F "  $p" SHA256SUMS | sha256sum -c --quiet - ) \
            || die "$p does not match SHA256SUMS; delete the parts and fetch them again"
        cat "$GGUF_DIR/$p" >> "$GGUF_DIR/$GGUF" || die "append of $p failed"
        rm -f "$GGUF_DIR/$p"
        acc=$((acc + sz))
        say "  [$i/$PARTS] $p verified and appended: $(human "$acc") of $(human "$BASE_BYTES")  ($((SECONDS - t0))s elapsed)"
    done
    [ "$(fsize "$GGUF_DIR/$GGUF")" = "$BASE_BYTES" ] \
        || die "the assembled base is $(fsize "$GGUF_DIR/$GGUF") bytes, not $BASE_BYTES; delete it and start over"
    say "the base is complete ($(human $BASE_BYTES)); hashing it once against the release's digest (this reads the whole file)"
    local d; d=$(sha_file "$GGUF_DIR/$GGUF")
    [ "$d" = "$BASE_SHA" ] || die "the assembled base hashes to $d, not the published $BASE_SHA. Other bases under this name: $OTHER_BASE_SHAS. Delete it and fetch this release's parts."
    say "assembled: $(human $BASE_BYTES), digest $BASE_SHA (the release's own)"
}

cmd_verify() {
    resolve_engram_dir
    resolve_vision_path
    adopt_nested_engram || true      # verify repairs the fetch's one-level-deep landing instead of failing on it
    [ -n "$REVISION" ] || REVISION=$(saved_revision || true)
    require_payload_manifest
    need sha256sum
    local bad=0

    # Every check below is explicit and counted. `sha256sum -c --ignore-missing`
    # is deliberately NOT used on its own: on a directory where none of the listed
    # files exist it exits 0 without verifying anything (measured, 2026-10-18), so
    # a vacuous pass would be possible. Presence is asserted first instead.

    # 1. The parts, or the base they assemble into.
    if base_ok; then
        say "hashing the assembled base ($(human $BASE_BYTES)); this reads the whole file, so expect a minute or two"
        local d; d=$(sha_file "$GGUF_DIR/$GGUF")
        if [ "$d" = "$BASE_SHA" ]; then say "  base ok: $BASE_SHA"
        else warn "  base MISMATCH: $d, published $BASE_SHA (other bases under this name: $OTHER_BASE_SHAS)"; bad=1; fi
    else
        [ "$(parts_present)" = "$PARTS" ] \
            || die "neither the assembled base nor all $PARTS parts are present in $GGUF_DIR (found $(parts_present)); run download"
        [ -f "$GGUF_DIR/SHA256SUMS" ] || die "$GGUF_DIR/SHA256SUMS is missing; run download first"
        say "hashing the $PARTS parts ($(human $BASE_BYTES)); one line per part"
        local i p want got ok=0
        for i in $(seq -w 1 40); do
            p=$(part_name "$i")
            want=$(awk -v n="$p" '$2 == n {print $1}' "$GGUF_DIR/SHA256SUMS")
            [ -n "$want" ] || { warn "  $p is not listed in SHA256SUMS; this is not the pinned revision's part set"; bad=1; continue; }
            got=$(sha_file "$GGUF_DIR/$p")
            if [ "$got" = "$want" ]; then ok=$((ok + 1)); say "  [$i/$PARTS] $p ok"
            else warn "  [$i/$PARTS] $p MISMATCH: $got, published $want"; bad=1; fi
        done
        [ "$ok" = "$PARTS" ] && say "  parts ok: $ok/$PARTS match SHA256SUMS"
    fi

    # 2. The vision sidecar. The older V4.1 sidecar is a different file under the
    #    same name and size.
    if vision_ok; then
        local dv; dv=$(sha_file "$VISION_PATH")
        if [ "$dv" = "$VISION_SHA" ]; then say "vision identity ok: $VISION_SHA"
        else
            warn "vision identity FAILED: $dv, published $VISION_SHA"
            [ "$dv" = "$VISION_1017_SHA" ] && warn "  that is the 1017 hVQ sidecar ($VISION_1017_SHA); 1214 changed the vision weights and has its own sidecar"
            bad=1
        fi
    else
        warn "the vision sidecar is missing or the wrong size at $VISION_PATH ($(fsize "$VISION_PATH") against $VISION_BYTES)"; bad=1
    fi

    # 3. The two Engram tables, by digest. Same names and sizes as the V4.1 ones.
    if engram_ok; then
        say "hashing the two Engram tables ($(human $((ENGRAM_47_BYTES + ENGRAM_48_BYTES)))); this reads both files once, so expect several minutes"
        case "$(engram_identity)" in
            1214) say "  engram identity ok: both 1214 tables, $ENGRAM_47_SHA and $ENGRAM_48_SHA";;
            1017) warn "  engram identity FAILED: these are the 1017 tables ($ENGRAM_1017_47_SHA / $ENGRAM_1017_48_SHA), not 1214"; bad=1;;
            v41)  warn "  engram identity FAILED: these are the older V4.1 tables ($V41_ENGRAM_47_SHA / $V41_ENGRAM_48_SHA)"; bad=1;;
            *)    warn "  engram identity FAILED: not the 1214 tables"; bad=1;;
        esac
    else
        warn "the Engram tables are missing or the wrong sizes in $ENGRAM_DIR"; bad=1
    fi

    [ "$bad" = 0 ] || die "verify found a mismatch; nothing here should be served until it is fixed. No verification record was written."
    say "verify: every digest matches the pinned revision"
    # The record is the whole point of this run: without it start refuses, so a
    # failed write must not be reported as success.
    write_verify_mark \
        || die "every digest matched, but the record could not be written at $(verify_mark_path); make its directory writable and run verify again"
    say "verification record written: $(verify_mark_path); start will now accept this file set"
}

# --------------------------------------------------------------------------
# build, start, stop, status, logs, test, selftest
# --------------------------------------------------------------------------
cmd_build() {
    if [ -x "$SERVER_BIN" ] && [ "$NO_BUILD" = 1 ]; then
        say "runtime ok: $SERVER_BIN (--no-build: not checking the tree)"
        engine_floor
        return 0
    fi
    [ -d "$ENGINE_DIR/.git" ] || die "$ENGINE_DIR is not a git checkout of ds4-dfm-rs"
    need make
    say "building the engine in $ENGINE_DIR with: make cuda-spark"
    ( cd "$ENGINE_DIR" && make cuda-spark ) || die "the engine build failed"
    [ -x "$SERVER_BIN" ] || die "the build finished but $SERVER_BIN is not executable"
    say "runtime ok: $SERVER_BIN"
    engine_floor
}

watchdog() {   # $1 pid, $2 floor MB, $3 log file
    local pid="$1" bad=0 a
    while kill -0 "$pid" 2>/dev/null; do
        a=$(avail_mb)
        if [ "$a" -lt "$2" ]; then bad=$((bad + 1)); else bad=0; fi
        if [ "$bad" -ge 2 ]; then
            printf '%s MemAvailable %s MB below %s MB twice; stopping the server\n' "$(date)" "$a" "$2" >>"$3"
            kill "$pid" 2>/dev/null || true
            return 0
        fi
        sleep 5
    done
}

cmd_start() {
    resolve_engram_dir
    resolve_vision_path
    base_ok || die "$GGUF_DIR/$GGUF is not assembled; run: bash $0 download && bash $0 assemble"
    if ! engram_ok; then
        local nd; nd=$(engram_nested_dir || true)
        [ -z "$nd" ] || die "the Engram tables are one level too deep in $nd; run: bash $0 verify (it moves them up and writes the verification record)"
    fi
    vision_ok || [ "$NO_VISION" = 1 ] \
        || die "the vision sidecar is missing or the wrong size at $VISION_PATH ($(fsize "$VISION_PATH") against $VISION_BYTES bytes); run download, pass --vision PATH, or pass --no-vision"
    engram_ok || die "the Engram tables are missing or the wrong size in $ENGRAM_DIR; run download"
    verify_mark_ok \
        || die "no verification record matches the bytes on disk ($(verify_mark_path)).
       Run: bash $0 verify
       It hashes the assembled base, the vision sidecar and the two tables (about 317 GB of reads) and
       proves that the tables are the 1214 files rather than the 1017 or V4.1 ones, which carry
       the same names and the same sizes; it also proves the base and the vision sidecar are the
       1214 packaging's files listed in the pinned revision's SHA256SUMS."
    [ -x "$SERVER_BIN" ] || die "no executable at $SERVER_BIN; build it with: bash $0 build"
    need curl
    if alive; then die "already running (pid $(cat "$PIDF")); stop it first with: bash $0 stop"; fi

    local owners; owners=$(other_owners)
    if [ -n "$owners" ] && [ "$ALLOW_SHARED" != 1 ]; then
        printf 'ds41-1214: another model owner is running:\n%s\n' "$owners" >&2
        die "stop it first (the engine takes a single global lock), or set ALLOW_SHARED=1 to overrule"
    fi

    local a; a=$(avail_mb)
    [ "$a" -ge "$START_FLOOR_MB" ] || die "only $a MB of memory available, need $START_FLOOR_MB: stop another model first"

    mkdir -p "$MODEL_DIR"
    local args=(--cuda -m "$GGUF_DIR/$GGUF" --engram-dir "$ENGRAM_DIR"
                --mtp-mode "$MTP_MODE" --mem-budget-mb "$BUDGET_MB"
                --host "$HOST_ADDR" --port "$PORT")
    [ "$NO_VISION" = 1 ] || args+=(--vision-gguf "$VISION_PATH")
    if [ -n "$KV_DISK_DIR" ]; then
        mkdir -p "$KV_DISK_DIR"
        args+=(--kv-disk-dir "$KV_DISK_DIR")
        [ -n "$KV_DISK_SPACE_MB" ] && args+=(--kv-disk-space-mb "$KV_DISK_SPACE_MB")
    fi

    say "starting ds4-server on $HOST_ADDR:$PORT (mapping 113.6 GB; wait for /v1/models)"
    say "  base:    $GGUF_DIR/$GGUF"
    say "  engram:  $ENGRAM_DIR"
    say "  vision:  $([ "$NO_VISION" = 1 ] && echo off || echo "$VISION_PATH")"
    say "  kv disk: $([ -n "$KV_DISK_DIR" ] && echo "$KV_DISK_DIR (resume across a restart)" || echo off)"
    say "  log:     $SERVER_LOG"
    setsid nohup "$SERVER_BIN" "${args[@]}" >"$SERVER_LOG" 2>&1 </dev/null &
    echo $! >"$PIDF"

    if [ "$WATCHDOG" = 1 ]; then
        export -f watchdog avail_mb
        nohup bash -c "watchdog $(cat "$PIDF") $KILL_MB '$WD_LOG'" >/dev/null 2>&1 </dev/null &
        echo $! >"$WD_PIDF"
        say "  watchdog pid $(cat "$WD_PIDF"), stops the server if MemAvailable stays below ${KILL_MB} MB"
    fi

    local waited=0
    say "waiting for the endpoint (up to ${READY_TIMEOUT}s)"
    while [ "$waited" -lt "$READY_TIMEOUT" ]; do
        if curl -fsS --max-time 3 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then break; fi
        if ! kill -0 "$(cat "$PIDF")" 2>/dev/null; then
            tail -n 15 "$SERVER_LOG" 2>/dev/null | sed 's/^/  /' >&2
            die "the server exited while loading (full log: $SERVER_LOG)"
        fi
        sleep 5; waited=$((waited + 5))
        [ $((waited % 60)) -eq 0 ] && say "  still loading (${waited}s)"
    done
    [ "$waited" -lt "$READY_TIMEOUT" ] || { tail -n 15 "$SERVER_LOG" | sed 's/^/  /' >&2; die "no answer on port $PORT within ${READY_TIMEOUT}s"; }

    a=$(avail_mb)
    if [ "$a" -lt "$RUN_FLOOR_MB" ]; then
        cmd_stop >/dev/null 2>&1 || true
        die "only $a MB left after loading (need $RUN_FLOOR_MB); the machine would start swapping"
    fi
    say "loaded; ${a} MB of memory left"
    cmd_test || warn "the smoke request failed; the server is up, so read $SERVER_LOG"
    local ip; ip=$(hostname -I 2>/dev/null | awk '{print $1}')
    say "ready: http://127.0.0.1:$PORT/v1   (lan http://${ip:-<host>}:$PORT/v1, port $PORT)"
    say "this family defaults to non-thinking mode; send temperature and top_p explicitly"
}

cmd_stop() {
    [ -s "$WD_PIDF" ] && kill "$(cat "$WD_PIDF")" 2>/dev/null || true
    if alive; then
        local pid; pid=$(cat "$PIDF")
        say "stopping ds4-server (pid $pid)"
        kill "$pid" 2>/dev/null || true
        local i=0
        while [ "$i" -lt 30 ] && kill -0 "$pid" 2>/dev/null; do sleep 1; i=$((i + 1)); done
        kill -0 "$pid" 2>/dev/null && { say "  still alive after 30 s, sending KILL"; kill -9 "$pid" 2>/dev/null || true; }
    else
        say "ds4-server: not running"
    fi
    rm -f "$PIDF" "$WD_PIDF"
}

cmd_status() {
    resolve_engram_dir
    resolve_vision_path
    if alive; then
        say "ds4-server:  running (pid $(cat "$PIDF"))"
        ps -o pid=,etime=,rss= -p "$(cat "$PIDF")" 2>/dev/null | sed 's/^/  /'
    else
        say "ds4-server:  not running"
    fi
    [ -s "$WD_PIDF" ] && kill -0 "$(cat "$WD_PIDF")" 2>/dev/null \
        && say "watchdog:    running (pid $(cat "$WD_PIDF"))" || say "watchdog:    not running"
    say "memory:      $(avail_mb) MB available of $(total_mb) MB"
    say "base:        $([ "$(fsize "$GGUF_DIR/$GGUF")" = "$BASE_BYTES" ] && echo "assembled $(human "$BASE_BYTES")" || echo "$(parts_present)/$PARTS parts, not assembled") in $GGUF_DIR"
    say "vision:      $([ "$(fsize "$VISION_PATH")" = "$VISION_BYTES" ] && echo "present $(human "$VISION_BYTES")" || echo "absent or wrong size") at $VISION_PATH"
    say "engram:      $([ -z "$ENGRAM_DIR" ] && echo unresolved || (engram_ok && echo "present at the published sizes" || (engram_here && echo "present but one level too deep; run download or verify to move it up" || echo "absent or wrong size"))) in $ENGRAM_DIR"
    say "verified:    $(if verify_mark_ok; then echo "yes - $(verify_mark_path) matches the bytes on disk"; elif [ -f "$(verify_mark_path)" ]; then echo "no - the record is stale against the bytes on disk, re-run verify"; else echo "no record; run: bash $0 verify"; fi)"
    local kv_status="off (--no-kv-disk: a restart re-prefills the prompt)"
    if [ -n "$KV_DISK_DIR" ]; then
        if [ -d "$KV_DISK_DIR" ]; then
            kv_status="$KV_DISK_DIR, budget ${KV_DISK_SPACE_MB:-4096} MB, on $(df_target "$KV_DISK_DIR") with $(human "$(df_avail "$KV_DISK_DIR")") free (K_pre and K_turn; a restart prefers K_turn)"
        else
            kv_status="$KV_DISK_DIR, budget ${KV_DISK_SPACE_MB:-4096} MB, not created yet (K_pre and K_turn; a restart prefers K_turn)"
        fi
    fi
    say "kv disk:     $kv_status"
    if curl -fsS --max-time 3 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | head -c 300; then
        say ""; say "endpoint:    answering on port $PORT"
    else
        say "endpoint:    no answer on port $PORT"
    fi
    if [ -f "$SERVER_LOG" ]; then say ""; say "log tail:"; tail -n 5 "$SERVER_LOG" | sed 's/^/  /'; fi
}

cmd_logs() {
    say "server log:   $SERVER_LOG"
    [ -f "$SERVER_LOG" ] && tail -n 20 "$SERVER_LOG" | sed 's/^/  /'
    say ""
    say "watchdog log: $WD_LOG"
    [ -f "$WD_LOG" ] && tail -n 10 "$WD_LOG" | sed 's/^/  /'
    return 0
}

cmd_test() {
    need curl
    # The model id this endpoint advertises is read back rather than assumed.
    local mid out
    mid=$(curl -fsS --max-time 5 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null \
          | sed -n 's/.*"id"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -1)
    mid=${mid:-deepseek-v4.1-flash-1214}
    say "smoke request against model id '$mid' (read from /v1/models)"
    out=$(curl -s -m 600 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
        -d "{\"model\":\"$mid\",\"temperature\":0,\"max_tokens\":64,\"messages\":[{\"role\":\"user\",\"content\":\"In one sentence, what does error feedback do when a vector quantizer rounds a block of weights?\"}]}")
    case "$out" in
        *'"choices"'*)
            printf '%s\n' "$out" | sed -n 's/.*"timings":{\(.*\)}.*/  timings: \1/p' | head -1
            printf '%s\n' "$out" | sed -n 's/.*"content":"\([^"]\{0,90\}\)".*/  answer: \1.../p' | head -1;;
        *) warn "the request failed: $(printf '%s' "$out" | head -c 300)"; return 1;;
    esac
}

# Checks that need no payload: the part list, the recorded constants against the
# release's own SHA256SUMS, and the verification record's staleness logic. Every
# check is falsifiable; a failure prints what it expected and what it saw.
cmd_selftest() {
    local fail=0 tmp
    if [ -z "$REVISION" ] && command -v curl >/dev/null 2>&1; then
        resolve_revision >/dev/null 2>&1 || true
    fi
    tmp=$(mktemp -d "${TMPDIR:-/tmp}/ds41-1214-selftest.XXXXXX")
    # shellcheck disable=SC2064
    trap "rm -rf '$tmp'" RETURN

    # 1. The 40 part names. `seq -w` pads to the same width for 1..40, and the
    #    historical `printf %02d` bug (08 and 09 read as invalid octal) would show
    #    up here as 38 names rather than 40.
    local -a names=() i
    for i in $(seq -w 1 40); do names+=("$(part_name "$i")"); done
    if [ "${#names[@]}" -eq 40 ]; then say "selftest: 40 part names built"
    else say "selftest: FAIL part count ${#names[@]}"; fail=1; fi
    case " ${names[*]} " in
        *" $GGUF.part01-of-40 "*) say "selftest: first part $GGUF.part01-of-40";;
        *) say "selftest: FAIL first part name"; fail=1;;
    esac
    case " ${names[*]} " in
        *" $GGUF.part40-of-40 "*) say "selftest: last part $GGUF.part40-of-40";;
        *) say "selftest: FAIL last part name"; fail=1;;
    esac
    local eighth=""; for i in "${names[@]}"; do case "$i" in *part08-of-40) eighth=1;; esac; done
    [ -n "$eighth" ] && say "selftest: part 08 is in the list (the octal trap)" \
        || { say "selftest: FAIL part 08 missing from the list"; fail=1; }

    # 2. The pinned digests are well-formed and mutually distinct. The base and
    #    vision digests are read from the resolved revision's SHA256SUMS; the
    #    Engram and known-old digests are pinned here.
    local d n
    for n in ENGRAM_47_SHA ENGRAM_48_SHA ENGRAM_1017_47_SHA ENGRAM_1017_48_SHA \
             V41_ENGRAM_47_SHA V41_ENGRAM_48_SHA VISION_1017_SHA; do
        d="${!n}"
        case "$d" in
            *[!0-9a-f]*|'') say "selftest: FAIL $n is not lowercase hex: $d"; fail=1;;
            *) [ "${#d}" -eq 64 ] || { say "selftest: FAIL $n is ${#d} characters"; fail=1; };;
        esac
    done
    [ "$ENGRAM_47_SHA" != "$ENGRAM_48_SHA" ] \
        && [ "$ENGRAM_47_SHA" != "$ENGRAM_1017_47_SHA" ] \
        && [ "$ENGRAM_47_SHA" != "$V41_ENGRAM_47_SHA" ] \
        && say "selftest: the 1214 Engram digests differ from the 1017 and V4.1 digests" \
        || { say "selftest: FAIL the 1214 and old Engram digests are not distinct"; fail=1; }

    # 3. The size arithmetic: parts plus sidecar plus tables is the expected
    #    core payload, at the 1017 sizes the card says 1214 keeps.
    local core=$((BASE_BYTES + VISION_BYTES + ENGRAM_47_BYTES + ENGRAM_48_BYTES))
    if [ "$core" = "$EXPECTED_CORE_BYTES" ]; then
        say "selftest: base + sidecar + tables = $core bytes (expected core)"
    else
        say "selftest: FAIL size arithmetic: $core against expected $EXPECTED_CORE_BYTES"; fail=1
    fi
    if [ $((24 * PART_BYTES_BIG + 16 * PART_BYTES_SMALL)) = "$BASE_BYTES" ]; then
        say "selftest: 24 x $PART_BYTES_BIG + 16 x $PART_BYTES_SMALL = $BASE_BYTES"
    else
        say "selftest: FAIL the part sizes do not add up to the base"; fail=1
    fi

    # 4. The release's own SHA256SUMS: 44 entries, every part listed, base and
    #    vision named, and the two Engram digests matching the pinned 1214 files.
    #    If the resolved revision has no manifest, fall back to the Hub API's
    #    Engram LFS check so the local logic is still exercised.
    if command -v curl >/dev/null 2>&1; then
        if curl -fsSL --max-time 30 "https://huggingface.co/$REPO/resolve/$REVISION/SHA256SUMS" -o "$tmp/SHA256SUMS" 2>/dev/null; then
            local count; count=$(grep -c . "$tmp/SHA256SUMS" || true)
            [ "$count" = 44 ] && say "selftest: the resolved SHA256SUMS lists 44 files" \
                || { say "selftest: FAIL SHA256SUMS has $count entries, expected 44"; fail=1; }
            local missing=0
            for i in "${names[@]}"; do
                grep -qF "  $i" "$tmp/SHA256SUMS" || { say "selftest: FAIL $i is not in SHA256SUMS"; missing=1; fail=1; }
            done
            [ "$missing" = 0 ] && say "selftest: all 40 part names are in the resolved SHA256SUMS"
            local name sha
            for name in "$GGUF" "$VISION" "deepseek-engram/$ENGRAM_47" "deepseek-engram/$ENGRAM_48"; do
                [ -n "$(manifest_sha "$tmp/SHA256SUMS" "$name")" ] \
                    || { say "selftest: FAIL $name is not in the resolved SHA256SUMS"; fail=1; }
            done
            [ "$(manifest_sha "$tmp/SHA256SUMS" "deepseek-engram/$ENGRAM_47")" = "$ENGRAM_47_SHA" ] \
                && [ "$(manifest_sha "$tmp/SHA256SUMS" "deepseek-engram/$ENGRAM_48")" = "$ENGRAM_48_SHA" ] \
                && say "selftest: the resolved manifest carries the two 1214 Engram digests" \
                || { say "selftest: FAIL the resolved manifest does not match the 1214 Engram digests"; fail=1; }
            local bsha vsha
            bsha=$(manifest_sha "$tmp/SHA256SUMS" "$GGUF"); vsha=$(manifest_sha "$tmp/SHA256SUMS" "$VISION")
            case "$bsha" in *[!0-9a-f]*|'') say "selftest: FAIL base digest in manifest is malformed: $bsha"; fail=1;; *) [ "${#bsha}" -eq 64 ] || { say "selftest: FAIL base digest is ${#bsha} chars"; fail=1; };; esac
            case "$vsha" in *[!0-9a-f]*|'') say "selftest: FAIL vision digest in manifest is malformed: $vsha"; fail=1;; *) [ "${#vsha}" -eq 64 ] || { say "selftest: FAIL vision digest is ${#vsha} chars"; fail=1; };; esac
            [ "$bsha" != "$vsha" ] && say "selftest: manifest base $bsha and vision $vsha are distinct" \
                || { say "selftest: FAIL manifest base and vision digests are equal"; fail=1; }
        else
            say "selftest: SHA256SUMS is not available at $REPO@$REVISION"
            if command -v python3 >/dev/null 2>&1 && curl -fsSL --max-time 30 \
                "https://huggingface.co/api/models/$REPO/tree/main?recursive=true&expand=true" -o "$tmp/tree.json" 2>/dev/null; then
                python3 - "$tmp/tree.json" "$ENGRAM_47" "$ENGRAM_47_BYTES" "$ENGRAM_47_SHA" \
                    "$ENGRAM_48" "$ENGRAM_48_BYTES" "$ENGRAM_48_SHA" <<'PYEOF'
import json, sys
tree = json.load(open(sys.argv[1]))
files = {x["path"]: x for x in tree if x.get("type") == "file"}
ok = True
for name, size, sha in ((sys.argv[2], int(sys.argv[3]), sys.argv[4]),
                        (sys.argv[5], int(sys.argv[6]), sys.argv[7])):
    e = files.get("deepseek-engram/" + name)
    if not e or e.get("size") != size or (e.get("lfs") or {}).get("oid") != sha:
        print("selftest: FAIL uploaded Engram shard mismatch: %s size=%s lfs=%s" %
              (name, e.get("size") if e else None, (e.get("lfs") or {}).get("oid") if e else None))
        ok = False
print("ds41-1214: selftest: uploaded 1214 Engram shards match the pinned sizes and LFS digests" if ok else "")
sys.exit(0 if ok else 1)
PYEOF
                [ $? = 0 ] || fail=1
            else
                say "selftest: skipped the Hub API Engram check (no network, curl or python3)"
            fi
            say "selftest: payload digest cross-check skipped because this revision has no SHA256SUMS"
        fi
    else
        say "selftest: skipped the remote manifest check (no curl)"
    fi

    # 5. The verification record: written into a temp state directory, accepted at
    #    once, then rejected the moment a file it fingerprints appears or changes.
    mkdir -p "$tmp/state"
    ( GGUF_DIR="$tmp/gguf"; MODEL_DIR="$tmp/state"; VISION_PATH="$tmp/vision"; ENGRAM_DIR="$tmp/engram"
      BASE_SHA="$ENGRAM_47_SHA"; VISION_SHA="$ENGRAM_48_SHA"
      write_verify_mark >/dev/null || exit 1
      verify_mark_ok || exit 2
      mkdir -p "$ENGRAM_DIR"
      printf 'x' >"$ENGRAM_DIR/$ENGRAM_47"
      verify_mark_ok && exit 3
      exit 0 )
    case $? in
        0) say "selftest: the verification record accepts the bytes it wrote and rejects a changed tree";;
        1) say "selftest: FAIL the verification record could not be written"; fail=1;;
        2) say "selftest: FAIL the record did not match the tree it had just written"; fail=1;;
        3) say "selftest: FAIL a file appearing after the record was written did not stale it"; fail=1;;
        *) say "selftest: FAIL the record check exited $?"; fail=1;;
    esac

    [ "$fail" = 0 ] && { say "selftest: PASS"; return 0; } || { say "selftest: FAIL"; return 1; }
}

# Prints the leading comment block, however long it grows. The sibling's fixed
# line range (sed -n '2,118p') silently truncated help when a line was added.
usage() { awk 'NR==1{next} /^#/{sub(/^# ?/,""); print; next} {exit}' "$0"; }

# --------------------------------------------------------------------------
# options: consumed only while the first argument is an option. The action word
# (preflight, download, ...) ends the loop, and the action case below reads it.
# --------------------------------------------------------------------------
while [ $# -gt 0 ]; do
    case "$1" in
        --dir)          [ $# -ge 2 ] || die "--dir needs a directory"; MODEL_DIR="$2"; PIDF="$MODEL_DIR/ds41-1214.pid"; SERVER_LOG="$MODEL_DIR/ds41-1214.log"; WD_PIDF="$MODEL_DIR/ds41-1214-watchdog.pid"; WD_LOG="$MODEL_DIR/ds41-1214-watchdog.log"; shift 2;;
        --gguf-dir)     [ $# -ge 2 ] || die "--gguf-dir needs a directory"; GGUF_DIR="$2"; shift 2;;
        --engram-dir)   [ $# -ge 2 ] || die "--engram-dir needs a directory"; ENGRAM_DIR="$2"; shift 2;;
        --vision)       [ $# -ge 2 ] || die "--vision needs a path"; VISION_PATH="$2"; shift 2;;
        --port)         [ $# -ge 2 ] || die "--port needs a number"; PORT="$2"; shift 2;;
        --host)         [ $# -ge 2 ] || die "--host needs an address"; HOST_ADDR="$2"; shift 2;;
        --mtp-mode)     [ $# -ge 2 ] || die "--mtp-mode needs off | auto | on"; MTP_MODE="$2"; shift 2;;
        --mem-budget-mb) [ $# -ge 2 ] || die "--mem-budget-mb needs a number"; BUDGET_MB="$2"; shift 2;;
        --kv-disk-dir)  [ $# -ge 2 ] || die "--kv-disk-dir needs a directory"; KV_DISK_DIR="$2"; NO_KV_DISK=0; shift 2;;
        --kv-disk-space-mb) [ $# -ge 2 ] || die "--kv-disk-space-mb needs a number"; KV_DISK_SPACE_MB="$2"; shift 2;;
        --no-kv-disk)   NO_KV_DISK=1; KV_DISK_DIR=""; shift;;
        --engine-dir)   [ $# -ge 2 ] || die "--engine-dir needs a directory"; ENGINE_DIR="$2"; shift 2;;
        --server-bin)   [ $# -ge 2 ] || die "--server-bin needs a path"; SERVER_BIN="$2"; shift 2;;
        --hf-bin)       [ $# -ge 2 ] || die "--hf-bin needs a path"; HF_BIN="$2"; shift 2;;
        --revision)     [ $# -ge 2 ] || die "--revision needs a sha"; REVISION="$2"; shift 2;;
        --watchdog)     [ $# -ge 2 ] || die "--watchdog needs 0 or 1"; WATCHDOG="$2"; shift 2;;
        --no-vision)    NO_VISION=1; shift;;
        --no-build)     NO_BUILD=1; shift;;
        --no-start)     NO_START=1; shift;;
        --allow-shared) ALLOW_SHARED=1; shift;;
        -h|--help)      usage; exit 0;;
        -*)             printf 'unknown option: %s (see --help)\n' "$1" >&2; usage >&2; exit 2;;
        *)              break;;
    esac
done

# The K/V store is on by default: it is what makes a restart resume instead of
# re-prefilling, and it lives beside the run-time files so --dir moves it too.
if [ "$NO_KV_DISK" = 1 ]; then
    KV_DISK_DIR=""
elif [ -z "$KV_DISK_DIR" ]; then
    KV_DISK_DIR="$MODEL_DIR/kv"
fi

case "${1:-}" in
    preflight) shift; preflight "$@";;
    plan)      shift; cmd_plan "$@";;
    download)  shift; cmd_download "$@";;
    update)    shift; cmd_update "$@";;
    assemble)  shift; cmd_assemble "$@";;
    verify)    shift; cmd_verify "$@";;
    build)     shift; cmd_build "$@";;
    start)     shift; cmd_start "$@";;
    stop)      shift; cmd_stop "$@";;
    status)    shift; cmd_status "$@";;
    logs)      shift; cmd_logs "$@";;
    test)      shift; cmd_test "$@";;
    selftest)  shift; cmd_selftest "$@";;
    install)
        shift
        preflight
        cmd_download
        cmd_assemble
        cmd_verify
        cmd_build
        [ "$NO_START" = 1 ] || cmd_start "$@"
        ;;
    "")        usage; exit 2;;
    *)         printf 'unknown action: %s (see --help)\n' "$1" >&2; usage >&2; exit 2;;
esac
