#!/usr/bin/env bash
# Gemma-4 26B A4B hVQ: native 256K or 128K, BF16 or FP8 full-layer rows, disk KV.
#
#   artifact   Jlfn/gemma-4-26b-a4b-hvq-gguf, a GVQ1 release DIRECTORY of three
#              GGUF parts: gemma4-hvq8-trunk.gguf (5.73 GB, 13-bit hVQ experts),
#              gemma4-hvq8-embedding.gguf (1.48 GB, sd-rows) and
#              gemma4-hvq8-mtp.gguf (0.62 GB, the assistant drafter).
#   engine     ds4-dfm-rs, family gemma4_vq, merged main; built with
#              make cuda-spark (sm_121) on the GB10.
#   lane       GPU only. The trunk is copied to the device, the drafter runs on
#              the serial lane at draft 2, and the full-layer KV is BF16 or E4M3.
#              MTP is serial only, so the launcher keeps one bank.
#
# usage:
#   bash start-gemma4-26b-a4b-hvq.sh preflight|verify|build|check|start|stop|status|logs|test|plan|install
#
# choices:
#   --ctx 256k|256|262144   the model's native window (default)
#   --ctx 128k|128|131072   half the window
#   --kv bf16               BF16 full-layer rows (default; faster prefill)
#   --kv fp8                E4M3 full-layer rows (smaller KV, slower prefill)
#   --kv-disk-dir DIR       disk-KV checkpoints (default $HOME/models/gemma4-hvq/kv)
#   --kv-disk-space 32G     disk budget (default 32G)
#   --no-kv-disk            keep the KV in memory only
#   --no-mtp                serve without the drafter (default draft 2)
#   --mtp-draft N           drafts per verify (default 2)
#   --dir DIR               release directory (default /mnt/models/gemma-4-26b-a4b-hvq-gguf)
#
# Everything else (--port, --engine-src, --server-bin, --prefill, --no-watchdog,
# --allow-shared, ...) passes through to the sibling VQ launcher.
#
# The lane machinery is the sibling start-gemma4-26b-a4b-vq.sh: it reads the
# release directory's release.json, verifies every part, asks the engine for a
# --check-config plan, starts and stops the server and runs the watchdog. This
# file pins the hVQ artifact and the context/row choices above. Keep both
# scripts in the same directory.
#
# KV disk is on by default. The engine writes K_pre after the prefill and K_turn
# when the turn ends, so a restart prefers the turn checkpoint instead of
# re-prefilling the prompt. --no-kv-disk turns it off.

set -Eeuo pipefail

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAUNCHER="$SELF_DIR/start-gemma4-26b-a4b-vq.sh"
die() { printf 'gemma4-hvq: %s\n' "$*" >&2; exit 1; }
[ -f "$LAUNCHER" ] || die "missing sibling launcher: $LAUNCHER"

export REPO="${REPO:-Jlfn/gemma-4-26b-a4b-hvq-gguf}"
export PIN="${PIN:-main}"
export MODEL_DIR="${MODEL_DIR:-/mnt/models/gemma-4-26b-a4b-hvq-gguf}"
export MODEL_ID="${MODEL_ID:-gemma-4-26b-a4b-hvq}"
export PORT="${PORT:-8015}"
export ENGINE_SRC="${ENGINE_SRC:-$HOME/ds4-dfm-rs-hvq}"
export CTX="${CTX:-262144}"
export KV="${KV:-bf16}"
export MAX_SEQS="${MAX_SEQS:-1}"
export MTP="${MTP:-}"
export MTP_DRAFT="${MTP_DRAFT:-2}"
export KV_DISK_DIR="${KV_DISK_DIR:-$HOME/models/gemma4-hvq/kv}"
export KV_DISK_SPACE="${KV_DISK_SPACE:-32G}"
# The hVQ lane's qualified knobs: the dense-down tile and the device drafter.
export DS4_GEMMA4_Q8_DOWN_TOK="${DS4_GEMMA4_Q8_DOWN_TOK:-32}"
export DS4_GEMMA4_DRAFTER_DEVICE="${DS4_GEMMA4_DRAFTER_DEVICE:-1}"
export DS4_CUDA_COPY_MODEL=1

MTP_SET=0
[ -n "${MTP:-}" ] && MTP_SET=1

args=()
while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help)
            sed -n '2,/^set -Eeuo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        --ctx|--ctx=*)
            if [ "$1" = "--ctx" ]; then
                [ $# -ge 2 ] || die "--ctx needs a value"
                val="$2"; shift 2
            else
                val="${1#--ctx=}"; shift
            fi
            case "$val" in
                128|128k|128K|131072) CTX=131072 ;;
                256|256k|256K|262144) CTX=262144 ;;
                *) die "--ctx must be 128k or 256k (got '$val')" ;;
            esac
            ;;
        --kv|--kv=*)
            if [ "$1" = "--kv" ]; then
                [ $# -ge 2 ] || die "--kv needs a value"
                val="$2"; shift 2
            else
                val="${1#--kv=}"; shift
            fi
            case "$val" in
                bf16|fp8) KV="$val" ;;
                *) die "--kv must be bf16 or fp8 (got '$val')" ;;
            esac
            ;;
        --dir|--dir=*)
            if [ "$1" = "--dir" ]; then
                [ $# -ge 2 ] || die "--dir needs a path"
                MODEL_DIR="$2"; args+=(--dir "$2"); shift 2
            else
                MODEL_DIR="${1#--dir=}"; args+=(--dir "$MODEL_DIR"); shift
            fi
            ;;
        --kv-disk-dir)
            [ $# -ge 2 ] || die "--kv-disk-dir needs a directory"
            KV_DISK_DIR="$2"; shift 2
            ;;
        --kv-disk-space)
            [ $# -ge 2 ] || die "--kv-disk-space needs a budget"
            KV_DISK_SPACE="$2"; shift 2
            ;;
        --no-kv-disk)
            KV_DISK_DIR=""; shift
            ;;
        --no-mtp)
            MTP=""; MTP_SET=1; shift
            ;;
        --mtp)
            [ $# -ge 2 ] || die "--mtp needs a path"
            MTP="$2"; MTP_SET=1; shift 2
            ;;
        --mtp-draft)
            [ $# -ge 2 ] || die "--mtp-draft needs a count"
            MTP_DRAFT="$2"; shift 2
            ;;
        --)
            shift
            args+=("$@")
            break
            ;;
        *)
            args+=("$1"); shift
            ;;
    esac
done

if [ "$MTP_SET" = 0 ]; then
    MTP="$MODEL_DIR/gemma4-hvq8-mtp.gguf"
fi

if [ -n "$KV_DISK_DIR" ]; then
    mkdir -p "$KV_DISK_DIR" || die "cannot create the KV disk directory $KV_DISK_DIR"
fi

export MODEL_DIR MODEL_ID PORT CTX KV MAX_SEQS MTP MTP_DRAFT KV_DISK_DIR KV_DISK_SPACE

# The flags go before the action: the sibling parser reads options until the
# first non-option, which is the action.
exec bash "$LAUNCHER" --ctx "$CTX" --kv "$KV" --max-seqs "$MAX_SEQS" "${args[@]}"
