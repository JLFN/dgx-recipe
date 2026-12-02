#!/usr/bin/env bash
# ERNIE 5.5 Flash Preview VQ: fetch Baekpica's 48-part hVQ release directory,
# prove which bytes are on the box, build the ERNIE engine, and serve it on the
# DGX Spark at the native 1,048,576-token context.
#
#   artifact  Baekpica/ERNIE-5.5-Flash-Preview-VQ-GGUF, pinned at
#             ea01bb256530b6f78395cbc9cf825d1a1b5a18ac (2026-11-29T10:36:45Z).
#             Later commits to main edit the card and its chart only: all 48
#             payload digests at HEAD 5457b516 equal the pinned ones, checked
#             against the Hub's file listing on 2026-12-02.
#   layout    one release DIRECTORY, not numbered splits: 42 backbone expert
#             parts (layer-01..42), 3 DSpark drafter expert parts
#             (layer-43..45), body-nonexpert.gguf, dspark-q8_0.gguf and
#             embed-tokens-bf16.gguf. release.json pins the allowed names and
#             layout; the launcher refuses an undeclared .gguf before the engine
#             sees it.
#             payload 106,970,491,648 bytes across 48 GGUF files.
#   engine    ds4-dfm-rs, built with make cuda-spark. The card's quick start pins
#             c41caeec; its 2K-64K table and evidence ran 0b44e7d8 (PR 168), the
#             build this launcher pins for the 1,169.98 prefill / 22.96 decode
#             tok/s numbers. A newer main contains that build; an older one
#             serves the artifact, just without those refinements.
#   source    baidu/ERNIE-5.5-Flash-Preview-FP8 at be26a1d0 (the blockwise-FP8
#             edition; the default repository's experts are MXFP4). Baekpica's
#             conversion keeps the body at Q8_0 and vector-quantizes the routed
#             experts at 13 bits plus an 8-bit residual on all 42 MoE layers,
#             fitted by hVQ: codebooks by importance-weighted Lloyd, indices and
#             row gains by GPTQ-style error feedback through each expert's input
#             second moment, on both stages.
#
# WHERE THE PIECES GO, AND WHY
#   --dir (default /mnt/models/ernie55-flash-preview-vq-gguf) holds the whole
#   release and is read once at load. The reference Spark keeps it on the 10 Gbps
#   USB volume: the 107 GB copy sustained 150-190 MB/s, verify read it in 226 s,
#   and a cold start from /mnt/models took 260 s, against 55-70 s from the NVMe
#   root. The engine copies the 1.65 GB embedding to host memory after the
#   weights bind (DS4_ERNIE55_EMBED_RESIDENT, default on), so after the load
#   nothing reads the directory while serving; the volume only changes cold-start
#   time. The 63.7 MB/s figure measured on 2026-10-31 was a fetch-time
#   measurement and was not the sustained read on this run.
#   --state-dir (default $HOME/models/ernie55-flash-preview-vq) holds the
#   verification record, the pid file, the log, the watchdog log and the disk-KV
#   store, and stays on the NVMe root so session snapshots restore quickly.
#
# THIS SCRIPT'S SHAPE, AND WHERE IT CAME FROM
#   scripts/install-ds41-1017-hvq.sh is the lineage: the same preflight, a
#   resumable fetch, a digests-once verification record enforced by start, a
#   memory watchdog, and the plan/status/logs/test surface. Three things differ,
#   each a property of this artifact: the payload is a release directory of 48
#   parts rather than 40 byte-range parts assembled into one file; the launcher
#   refuses an undeclared .gguf because the manifest allows only declared names;
#   and the release lives on the NVMe root because the reference box's roomy USB
#   volume is the slow one.
#
# THE MISTAKES THIS SCRIPT EXISTS TO PREVENT
#   1. Serving a directory that is missing a part. The engine hashes the parts
#      it selects, but a hand-assembled directory can carry the wrong release's
#      layer files. verify checks all 48 sizes and digests against a chain rooted
#      in the pinned release.json, then writes a record keyed on size and mtime;
#      start refuses to run without a matching record.
#   2. Mixing this release with another ERNIE conversion. Every part is named
#      layer-NN-experts.gguf and the sizes repeat across layers, so only the
#      digests distinguish them. A directory holding an extra .gguf is refused
#      before start, because the manifest allows only the declared names.
#   3. Treating --max-seqs 2 as the fast lane. Two banks use the target alone;
#      DSpark runs on the serial lane at --max-seqs 1, which is the default here.
#   4. Passing -c. The context is the checkpoint's 1,048,576 and the engine takes
#      it from the config; the launcher never passes it.
#
# USAGE
#   bash install-ernie55-flash-preview-vq.sh preflight
#   bash install-ernie55-flash-preview-vq.sh download    # 106.97 GB, resumable
#   bash install-ernie55-flash-preview-vq.sh verify      # 48 sizes + digests; writes the record
#   bash install-ernie55-flash-preview-vq.sh build       # clone/check out the engine, make cuda-spark
#   bash install-ernie55-flash-preview-vq.sh check       # the engine's --check-config quote
#   bash install-ernie55-flash-preview-vq.sh start       # 0.0.0.0:8016
#   bash install-ernie55-flash-preview-vq.sh install     # all of the above, then start
#   bash install-ernie55-flash-preview-vq.sh stop | status | logs | test | plan | selftest
#
# OPTIONS (each is also an environment variable of the same name)
#   --dir DIR            the release directory (default /mnt/models/ernie55-flash-preview-vq-gguf)
#   --state-dir DIR      record, logs, pid and KV store (default $HOME/models/ernie55-flash-preview-vq)
#   --port N             listen port (default 8016, the next free after the 8015 Gemma lane)
#   --host ADDR          listen address (default 0.0.0.0)
#   --max-seqs N         banks (default 1; the DSpark lane is serial only)
#   --mtp-mode MODE      off | auto | on (default auto; the server selects two proposals)
#   --mtp-draft N        proposals when --mtp-mode on (default 2)
#   --mem-floor-gb N     the engine's host-memory floor (default 2)
#   --kv-disk-dir DIR    disk-KV store (default <state-dir>/kv); on by default
#   --kv-disk-space-mb N the store's budget (default: the engine's own 4096)
#   --no-kv-disk         session snapshots off; a restart re-prefills
#   --engine-dir DIR     the ds4-dfm-rs tree (default $HOME/ds4-dfm-rs)
#   --engine-rev SHA     the engine commit to check out on a fresh clone
#   --server-bin PATH    the binary to run (default <engine-dir>/ds4-server)
#   --revision SHA       fetch another revision (the carried digests still pin this one)
#   --hf-bin PATH        the Hugging Face CLI to use
#   --max-workers N      the HF downloader's concurrency (default 8)
#   --watchdog 0|1       memory watchdog (default 1); --no-watchdog is 0
#   --no-build           never run git or make, even when the binary is missing
#   --no-start           everything except starting the server
#   --allow-shared       overrule the single-owner probe before starting
#   -h, --help           this text
#
# Notes
#   - The model repository is public: no token is required and none is written
#     here. HF_TOKEN only raises the CDN rate limit.
#   - The served model id is `ernie` (the card's --model-id). An open-grok model
#     entry's `model` field must carry that id; the section name is free.
#   - The card's memory plan has two accountings: the conversion budget (110.16
#     GiB with a 4 GiB floor and 4,096-row scratch) and the engine's serving
#     quote (108.929 GiB at 2,048-row chunks with a 2 GiB floor, embedding
#     resident). start asks the engine for the second, and sets the measured
#     2,048-row chunk this quote and the 1,169.98 tok/s sweep use.
#   - The engine takes a single global lock: only one ds4 model can be resident.
#   - Fetched, verified, built and served on the reference Spark on 2026-12-02:
#     60 files, 48/48 digests, a 306 s build at 0b44e7d8, and a wire test. The
#     release now lives on /mnt/models (verify 226 s, cold start 260 s); the
#     NVMe root started in 55-70 s. Decode is the same on either volume because
#     the payload is resident. The author's 2K-64K sweep remains the only full
#     speed measurement; the on-box test is 32 prompt tokens.

set -Eeuo pipefail

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
REPO="${REPO:-Baekpica/ERNIE-5.5-Flash-Preview-VQ-GGUF}"
PIN=ea01bb256530b6f78395cbc9cf825d1a1b5a18ac
REVISION="${REVISION:-$PIN}"

MODEL_DIR="${MODEL_DIR:-/mnt/models/ernie55-flash-preview-vq-gguf}"
STATE_DIR="${STATE_DIR:-$HOME/models/ernie55-flash-preview-vq}"
ENGINE_REPO="${ENGINE_REPO:-https://github.com/Baekpica/ds4-dfm-rs.git}"
ENGINE_PIN=0b44e7d8a5c3d9670aa578b830458d3e85093826
ENGINE_DIR="${ENGINE_DIR:-$HOME/ds4-dfm-rs}"
SERVER_BIN_EXPLICIT="${SERVER_BIN:-}"
SERVER_BIN="${SERVER_BIN:-$ENGINE_DIR/ds4-server}"
SERVER_BIN_SET=0
[ -n "$SERVER_BIN_EXPLICIT" ] && SERVER_BIN_SET=1
MODEL_ID="${MODEL_ID:-ernie}"
HOST_ADDR="${HOST_ADDR:-0.0.0.0}"
# 8000 V4.1, 8003 Qwen3.8, 8005 Bonsai, 8006 YoungAi V4.1, 8007 GLM-5.3 VQ,
# 8008 YoungAi 1017, 8009 GLM-5.3 Uncensored VQ, 8010 DeepSeek 1017 UNCENSORED,
# 8011 MiniMax-M3.1, 8012 MiMo-V2.6, 8013 Gemma-4 VQ, 8014 DeepSeek 1017 hVQ,
# 8015 Gemma-4 hVQ and 8090 MiniMax-H3. This one takes 8016.
PORT="${PORT:-8016}"
MAX_SEQS="${MAX_SEQS:-1}"
MTP_MODE="${MTP_MODE:-auto}"
MTP_DRAFT="${MTP_DRAFT:-2}"
MEM_FLOOR_GB="${MEM_FLOOR_GB:-2}"
KV_DISK_DIR="${KV_DISK_DIR:-}"
KV_DISK_SPACE_MB="${KV_DISK_SPACE_MB:-}"
NO_KV_DISK="${NO_KV_DISK:-0}"
WATCHDOG="${WATCHDOG:-1}"
NO_BUILD="${NO_BUILD:-0}"
NO_START="${NO_START:-0}"
ALLOW_SHARED="${ALLOW_SHARED:-0}"
MAX_WORKERS="${MAX_WORKERS:-8}"
READY_TIMEOUT="${READY_TIMEOUT:-1800}"
START_FLOOR_MB="${START_FLOOR_MB:-114000}"
KILL_MB="${KILL_MB:-2500}"
# The measured lane: the 108.929 GiB quote and the 2K-64K sweep both use the
# 2,048-row native chunk. The engine accepts 1-2,048; lower values shrink the
# quote and the prefill dispatch. The resident-embedding copy is the engine's
# default on this build (DS4_ERNIE55_EMBED_RESIDENT=1).
export DS4_ERNIE55_PREFILL_CHUNK="${DS4_ERNIE55_PREFILL_CHUNK:-2048}"

# The release's own numbers. PARTS is the 48 payload GGUFs; the directory also
# carries release.json, config.json, tokenizer.json, the chat-protocol Python
# files, receipts, quality reports and tools, none of which the engine loads.
PARTS=48
PAYLOAD_BYTES=106970491648
BODY_BYTES=9121691008
DSPARK_BYTES=747580416
EMBED_BYTES=1648362240

# The chain root: release.json's digest. The engine's own ERNIE campaign record
# names this same value as "release manifest SHA256 fdd06779…".
MANIFEST_SHA=fdd0677983509765036d4e585a72c6e638307b49f0c68271f2f1c9ab1b39a958
CONFIG_SHA=fb8d14f2a3ed267d2ec3acff9bdb4921bb264e538fe97264b245a4f3e11e1b36
TOKENIZER_SHA=20e7c81f36fdfb90db664583fc6426d5c2ac6d6bcaf631c910941a8d8f30f2d9
TOKENIZER_CONFIG_SHA=3643352cfb6ea8efbd6dd2b1240570e0527ea31c36bc17f8bfdee6970fd1384b
GENERATION_CONFIG_SHA=094c1db050f9ed46b7f54628b5bffea633a65ee1a50a6ba292e6c005278d956e
ENCODING_SHA=0b353d1eb330574cab7704c7a09323fefb0b1b0b594db151f96b67848e3d1912
DECODING_SHA=0ff13c80fcc8c10237c259d8bcd04e7b854ee940605bd84421c9eb89e7092b97
TOKENIZATION_SHA=50dde281b9913278cee68ba587398ebb500343447687f67e4ffe06df83098ec2

# Identity digests a human can quote without reading the manifest:
# layer-01 opens the trunk, layer-43 opens the drafter, and the three singleton
# parts are each their own shape.
LAYER01_SHA=179c118c80797b44943a4d4594baa86503974baef98e1bc90b8142ba7ef4e380
LAYER43_SHA=928fcec2987435c723d372d7bb7c359418d997c56f44454c85c2148138e7eaf3
BODY_SHA=a036849b26f27b2eb36855ac3c037608bbbecf67708879fb60c2d6aa6202c024
DSPARK_SHA=39e2ee5f0a950806eae8f969e669184de729992647818953b4eb25d5adb5dad5
EMBED_SHA=2c2869e870791b0b8391e936c9633ee8407b21e8ee61b8384ed4ed2cdb42b8e4

METADATA=(release.json config.json tokenizer.json tokenizer_config.json \
          generation_config.json encoding_ernie.py decoding_ernie.py \
          tokenization_ernie.py SHA256SUMS)

PIDF="$STATE_DIR/ernie55.pid"
SERVER_LOG="$STATE_DIR/ernie55.log"
WD_PIDF="$STATE_DIR/ernie55-watchdog.pid"
WD_LOG="$STATE_DIR/ernie55-watchdog.log"

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
say()  { printf 'ernie55: %s\n' "$*"; }
warn() { printf 'ernie55: warning: %s\n' "$*" >&2; }
die()  { printf 'ernie55: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "missing command: $1"; }

avail_mb() { awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }
total_mb() { awk '/MemTotal/{print int($2/1024)}' /proc/meminfo; }
fsize()    { stat -L -c %s "$1" 2>/dev/null || echo 0; }
df_avail() { df -B1 --output=avail "$1" 2>/dev/null | tail -1 | tr -d ' \n' || true; }
df_target(){ df --output=target "$1" 2>/dev/null | tail -1 || true; }
human()    { awk -v b="$1" 'BEGIN{printf "%.1f GB", b/1000000000}'; }
sha_file() { sha256sum "$1" 2>/dev/null | cut -d' ' -f1; }
alive()    { [ -s "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }
hex64()    { printf '%s' "$1" | grep -Eq '^[0-9a-f]{64}$'; }

# Layer part sizes: layers 1-9 are 2,121,171,328 bytes, layers 10-42 are
# 2,121,177,472, and the three DSpark parts are 2,121,153,152 each. Read from
# the Hub's file listing at HEAD and equal to release.json's bytes at the pin.
layer_bytes() {
    local n=$((10#$1))
    if   [ "$n" -le 9 ];  then printf '%s' 2121171328
    elif [ "$n" -le 42 ]; then printf '%s' 2121177472
    else                       printf '%s' 2121153152
    fi
}

payload_names() {
    local n
    for n in $(seq 1 42); do printf 'layer-%02d-experts.gguf\n' "$n"; done
    for n in 43 44 45;     do printf 'layer-%02d-experts.gguf\n' "$n"; done
    printf '%s\n' body-nonexpert.gguf dspark-q8_0.gguf embed-tokens-bf16.gguf
}

payload_size() {
    case "$1" in
        body-nonexpert.gguf)   printf '%s' "$BODY_BYTES" ;;
        dspark-q8_0.gguf)      printf '%s' "$DSPARK_BYTES" ;;
        embed-tokens-bf16.gguf) printf '%s' "$EMBED_BYTES" ;;
        layer-*-experts.gguf)
            local n=${1#layer-}; n=${n%%-*}
            layer_bytes "$n" ;;
        *) printf '0' ;;
    esac
}

# The 48 payload digests, from the release's SHA256SUMS at the pinned revision.
# Kept here so verify is a self-contained chain: release.json's pinned digest
# proves the manifest, and these lines prove the bytes even if the downloaded
# SHA256SUMS is missing or was edited after the fetch.
payload_manifest() {
    cat <<'EOF'
179c118c80797b44943a4d4594baa86503974baef98e1bc90b8142ba7ef4e380  layer-01-experts.gguf
543ea1fafb4976e3bd7adbbf178af35b7aab0775d1b0413b13faac9ba0083114  layer-02-experts.gguf
4a1ee137624f286c606a94b2f2dde3aaf1743e3fe4600f3c1946d7404b28214f  layer-03-experts.gguf
587ee0bfbe5d2bdc991725dfe621477749c44e13fb6770a00afdcb51e0fbda9c  layer-04-experts.gguf
2f164ac77859424f3f48f8a9625b4be8f6a33a798200222dee3519e95a86512f  layer-05-experts.gguf
9639b96d0d13283bfff2968a6b325bc433a41e7d26fc0fc80bac2e346943cafc  layer-06-experts.gguf
f56895ff99b99849710b7941d6501bd874c6d860b90c6819e53dcdfd044e8b37  layer-07-experts.gguf
f4acd56ed1f699b178cb383c59da90c0d93d583db2877e416f3555826c009d9d  layer-08-experts.gguf
b54e0265b960d244ad868d2c708528ad437468551076c012b44eda50bf8bff0c  layer-09-experts.gguf
b918f16195a1c91b65a547d85930324bd6c40bf007c53c491d4669f56ae087e5  layer-10-experts.gguf
d5f4b22b9f9587c2ef8eb001f063f8049f6440dd26acc6bd646604e722bbb6a7  layer-11-experts.gguf
13e86885199fdde1c65ef168cae0d8afd7d54b36b1c8bdebac4d49bab56caf37  layer-12-experts.gguf
4209317a4aecdc0d1761673e721719d14de16380ef7afa2e1f53b4b6f9ef78ac  layer-13-experts.gguf
41a71bb38dfb1ae505197af5bead7720ff7e00d0320f6f46c5dac7e76af2eebb  layer-14-experts.gguf
19d783c3e8471a83f65e1a9618ba09f18a320e1915d0183a3ef7d7fb4475a7ad  layer-15-experts.gguf
1cfe2df52516abf077c29b984ba9f915c73c96c711ca04fa8ab4409abb5505e8  layer-16-experts.gguf
8ff89d67099cb9b28042794932696ebae4fa6ed125b98923f585375ab2bb7a14  layer-17-experts.gguf
a44a7a6fb81bccf78d43710e5da097beed83fa9f1606e472a8e93b889202c5e6  layer-18-experts.gguf
c770c45fb0a6a5d18529df186d6569e2f9196fdeedc9d74c696e2cc544e44a77  layer-19-experts.gguf
9afc7bea4861c07a0fe85fa0aec09e0f94036ca9d72d5f3bf0e76ce60993bc1d  layer-20-experts.gguf
4faf1f4ee2454ad872fcab5dbcbf4b7799a13a5f5d077f11fa03c4e3eb0d5ab3  layer-21-experts.gguf
1f889434793da318d9079294653500c7134e4950949aae729eef87e7a959a61f  layer-22-experts.gguf
30731c5f07544e370f24cbdb51a038527df2454e345ca6a85f6c5b7cfe801fec  layer-23-experts.gguf
ebb8819062b1743448df03ed126aefe5a92fef167112ab48e2390c8818773f66  layer-24-experts.gguf
caf7a344385efbc052507165352dd73fb58a4a0e0a17f2cfc7154de60f6bf073  layer-25-experts.gguf
ccc820f3104ec5d392a81331711ea0f8f5bb0ef38bf978ae034690b6350fb012  layer-26-experts.gguf
1b1e7dd593f134cd597903c09d9ddcf53d86925b48f6c25bed1bba0d418270f4  layer-27-experts.gguf
71fe2a92ba5bfc7b3126b4b3816fdd64089319b5d338e5adc5caf58e959127d2  layer-28-experts.gguf
fe4aa288a20d6b95bea76506f31d79189b0e08611becc8d37c54df594e6e2f5b  layer-29-experts.gguf
dea5a11af771f9d5259433a55a33627baab45ea46773230140f12e594da0ef65  layer-30-experts.gguf
d5562009b51c535d6ea83eeda4798d0a8f4ee0aa50c75e22627701aa4896fb11  layer-31-experts.gguf
c79d7c08ae7bdfc57d989cafadeef788cc2c529f15275bd598c3e5d3606c0cdb  layer-32-experts.gguf
57229612cf6411ced0851bc774d0e4eb65e00324169e64e7aa2d1cc24422e33a  layer-33-experts.gguf
ea6d65f9868f8dab5e2c938547a9df7c3f1ab2afcb984508bbe070eb968e0390  layer-34-experts.gguf
43eb2216faedb6c335aabe00d79313304a5e0c08fe571ff4bafed0eba5711ad3  layer-35-experts.gguf
31afeb4b5c1817daf5a73da00acef92c488b99d23996f8a604fdceb2c4079dd7  layer-36-experts.gguf
0888bdff2bfc0597bae3cef072b747aeb46ed2aa6d8fda62cea7d0d455b4ffbd  layer-37-experts.gguf
21f569466bd09fb723bb539547572e86391f89402899d0b1547409cfde8b3e92  layer-38-experts.gguf
01482618aa7a98bdde348395f13da2fcc38fe8730d986ab0a68ff8b6f58115d3  layer-39-experts.gguf
c3001ab9d131a1f1c068b1b078aacc7c2a6b074f879ba93a62c9de52e8280e19  layer-40-experts.gguf
098937515c3be1465c87f6b31062e96e2477e5aa5d3fe138540466c1daa15008  layer-41-experts.gguf
99febca2be152b06a0030e1a3b44d25df0448f581bf80fb49d841dcc216051a7  layer-42-experts.gguf
928fcec2987435c723d372d7bb7c359418d997c56f44454c85c2148138e7eaf3  layer-43-experts.gguf
b65ca3c75cc7524aaaeebfdac52fc155d7de3dc2f7f0b52f79e96a166e5bfabc  layer-44-experts.gguf
65dd9faa980c589bc05acc78efb2772bd373b63a030f1a3e760f4df8c27fd2ed  layer-45-experts.gguf
a036849b26f27b2eb36855ac3c037608bbbecf67708879fb60c2d6aa6202c024  body-nonexpert.gguf
39e2ee5f0a950806eae8f969e669184de729992647818953b4eb25d5adb5dad5  dspark-q8_0.gguf
2c2869e870791b0b8391e936c9633ee8407b21e8ee61b8384ed4ed2cdb42b8e4  embed-tokens-bf16.gguf
EOF
}

# Every .gguf the directory holds that release.json does not declare. The
# engine refuses such a directory at load; naming it here is cheaper than a
# 107 GB hash pass followed by that refusal.
extra_gguf() {
    local declared found f
    declared=$(mktemp) || return 1
    payload_names > "$declared"
    found=$(mktemp) || { rm -f "$declared"; return 1; }
    find "$MODEL_DIR" -maxdepth 1 -type f -name '*.gguf' -printf '%f\n' 2>/dev/null > "$found"
    while IFS= read -r f; do
        grep -qxF "$f" "$declared" || printf '%s\n' "$f"
    done < "$found"
    rm -f "$declared" "$found"
}

payload_present_bytes() {
    local f n=0
    while IFS= read -r f; do
        [ "$(fsize "$MODEL_DIR/$f")" = "$(payload_size "$f")" ] && n=$((n + $(payload_size "$f")))
    done < <(payload_names)
    printf '%s' "$n"
}

payload_missing_bytes() {
    local f n=0
    while IFS= read -r f; do
        [ "$(fsize "$MODEL_DIR/$f")" = "$(payload_size "$f")" ] || n=$((n + $(payload_size "$f")))
    done < <(payload_names)
    printf '%s' "$n"
}

# --------------------------------------------------------------------------
# The verification record. verify hashes the payload and the metadata, then
# writes what it proved keyed on size and mtime. start refuses to serve unless
# the record still matches the directory, so the 107 GB read happens once per
# fetch rather than on every start.
# --------------------------------------------------------------------------
verify_mark_path() { printf '%s/.verified' "$STATE_DIR"; }

fingerprint() {
    local f p
    for f in $(payload_names) "${METADATA[@]}"; do
        p="$MODEL_DIR/$f"
        if [ -f "$p" ]; then
            printf 'fp %s %s %s\n' "$p" "$(fsize "$p")" "$(stat -L -c %Y "$p" 2>/dev/null || echo -)"
        else
            printf 'fp %s absent -\n' "$p"
        fi
    done
}

write_verify_mark() {
    local m; m=$(verify_mark_path)
    mkdir -p "$STATE_DIR" 2>/dev/null || { warn "cannot create the state directory $STATE_DIR"; return 1; }
    { printf '# written by install-ernie55-flash-preview-vq.sh verify at %s\n' "$(date -Is)"
      printf 'repo %s\n' "$REPO"
      printf 'revision %s\n' "$REVISION"
      printf 'release_json_sha %s\n' "$MANIFEST_SHA"
      printf 'payload_bytes %s\n' "$PAYLOAD_BYTES"
      fingerprint
    } >"$m" 2>/dev/null || { warn "could not write the verification record at $m"; return 1; }
    return 0
}

verify_mark_ok() {
    local m; m=$(verify_mark_path)
    [ -f "$m" ] || return 1
    diff -q <(grep '^fp ' "$m") <(fingerprint) >/dev/null 2>&1
}

# --------------------------------------------------------------------------
# preflight / plan
# --------------------------------------------------------------------------
resolve_kv_dir() {
    [ "$NO_KV_DISK" = 1 ] && { KV_DISK_DIR=""; return 0; }
    [ -n "$KV_DISK_DIR" ] || KV_DISK_DIR="$STATE_DIR/kv"
}

preflight() {
    local fatal=0

    if [ "$(uname -s)/$(uname -m)" = "Linux/aarch64" ]; then
        say "arch ok: Linux/aarch64"
    else
        warn "this is $(uname -s)/$(uname -m); the ds4 CUDA host and its sm_121 kernels target the DGX Spark"; fatal=1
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

    if command -v nvcc >/dev/null 2>&1; then
        local nv; nv=$(nvcc --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9.]*\).*/\1/p' | head -1)
        if [ -n "$nv" ]; then
            say "nvcc: $nv (the card's GB10 numbers used CUDA 13.5.37)"
            if awk -v v="$nv" 'BEGIN{split(v,a,"."); exit ((a[1]<13) || (a[1]==13 && a[2]<5)) ? 0 : 1}'; then
                warn "CUDA $nv is older than the author's 13.5.37; the sm_121a kernels may fail to build"
            fi
        fi
    else
        warn "nvcc not found in PATH; the engine build needs the CUDA toolkit"
    fi

    local t; t=$(total_mb)
    if [ "$t" -ge 115000 ]; then
        say "memory ok: ${t} MB total (the one-bank DSpark plan quotes 108.929 GiB, 111,544 MB)"
    else
        warn "only ${t} MB of memory; this cross-section needs 115,000 MB or more"; fatal=1
    fi
    say "memory available now: $(avail_mb) MB (start refuses below ${START_FLOOR_MB} MB)"

    mkdir -p "$MODEL_DIR" "$STATE_DIR" 2>/dev/null \
        || { warn "cannot create $MODEL_DIR or $STATE_DIR"; fatal=1; }
    resolve_kv_dir
    if [ -n "$KV_DISK_DIR" ]; then
        mkdir -p "$KV_DISK_DIR" 2>/dev/null \
            || { warn "cannot create the KV disk directory $KV_DISK_DIR"; fatal=1; }
    fi

    local free need
    need=$(payload_missing_bytes)
    [ "$need" -gt 0 ] && need=$((need + 1073741824))   # one GiB of slack
    free=$(df_avail "$MODEL_DIR")
    if [ -n "$free" ] && [ "$free" -gt "$need" ]; then
        say "disk ok: $(human "$need") still to fetch, $(human "$free") free on $(df_target "$MODEL_DIR")"
    else
        warn "$(df_target "$MODEL_DIR") has $(human ${free:-0}) free; the missing payload plus slack needs $(human "$need")"; fatal=1
    fi

    local present; present=$(payload_present_bytes)
    say "payload: $(human "$present") of $(human "$PAYLOAD_BYTES") present ($PARTS parts)"

    local extra; extra=$(extra_gguf || true)
    if [ -n "$extra" ]; then
        warn "undeclared .gguf file(s) in $MODEL_DIR: $(printf '%s ' $extra)"
        warn "  release.json allows only the declared names; move an undeclared part out"
        fatal=1
    fi

    for lib in "${METADATA[@]}"; do
        [ -f "$MODEL_DIR/$lib" ] || warn "metadata missing: $MODEL_DIR/$lib (run download)"
    done

    if verify_mark_ok; then
        say "verification record ok: $(verify_mark_path) matches the bytes on disk"
    else
        say "verification record: none or stale ($(verify_mark_path)); run verify before start"
    fi

    if [ -x "$SERVER_BIN" ]; then
        say "runtime ok: $SERVER_BIN"
        local help; help=$("$SERVER_BIN" --help 2>&1 || true)
        local gap=() f
        for f in --cuda --max-seqs --mem-floor-gb --model-id --mtp-mode --check-config; do
            case "$help" in *"$f"*) ;; *) gap+=("$f");; esac
        done
        if [ -n "$KV_DISK_DIR" ]; then
            for f in --kv-disk-dir --kv-disk-space-mb; do
                case "$help" in *"$f"*) ;; *) gap+=("$f");; esac
            done
        fi
        if [ "${#gap[@]}" -eq 0 ]; then
            say "runtime ok: advertises the ERNIE serving flags"
        else
            warn "$SERVER_BIN does not advertise ${gap[*]}; rebuild with: cd $ENGINE_DIR && make cuda-spark"; fatal=1
        fi
    else
        warn "no executable at $SERVER_BIN; run: bash $0 build"
    fi

    local owners; owners=$(ps -eo pid=,comm=,args= | awk '$2 == "ds4-server" || $2 == "ds4-server-rs" {print}' | grep -v "install-ernie55" || true)
    if [ -n "$owners" ]; then
        warn "another ds4-server is running (the engine takes one global lock):"
        printf '%s\n' "$owners" >&2
    fi

    [ "$fatal" = 0 ] || die "preflight found a blocker; fix the lines above before continuing"
    say "preflight passed"
}

cmd_plan() {
    resolve_kv_dir
    local present missing extra
    present=$(payload_present_bytes)
    missing=$(payload_missing_bytes)
    extra=$(extra_gguf || true)

    say "plan for $REPO at $REVISION"
    say "  release dir   $MODEL_DIR"
    say "  state dir     $STATE_DIR"
    say "  payload       $(human "$PAYLOAD_BYTES") in $PARTS GGUF files; $(human "$present") present, $(human "$missing") missing"
    say "  context       1,048,576 (from config.json; -c is never passed)"
    say "  engine        $SERVER_BIN (pin $ENGINE_PIN)"
    say "  port          $HOST_ADDR:$PORT, model id '$MODEL_ID', max-seqs $MAX_SEQS"
    say "  drafter       --mtp-mode $MTP_MODE$([ "$MTP_MODE" = on ] && printf ' --mtp-draft %s' "$MTP_DRAFT")"
    say "  memory        --mem-floor-gb $MEM_FLOOR_GB, prefill chunk $DS4_ERNIE55_PREFILL_CHUNK; the engine quote is about 108.929 GiB with the resident embedding"
    say "  kv disk       $([ -n "$KV_DISK_DIR" ] && echo "$KV_DISK_DIR${KV_DISK_SPACE_MB:+ (${KV_DISK_SPACE_MB} MB)}" || echo off)"
    say "  disk free     $(human "$(df_avail "$MODEL_DIR")") on $(df_target "$MODEL_DIR")"
    say "  memory free   $(avail_mb) MB available of $(total_mb) MB"
    say "  record        $(verify_mark_ok && echo matches || echo 'none or stale')"
    [ -n "$extra" ] && say "  undeclared    $(printf '%s ' $extra)"
    say "launch line:"
    say "  DS4_ERNIE55_PREFILL_CHUNK=$DS4_ERNIE55_PREFILL_CHUNK $SERVER_BIN --cuda -m $MODEL_DIR --max-seqs $MAX_SEQS --mem-floor-gb $MEM_FLOOR_GB --model-id $MODEL_ID --host $HOST_ADDR --port $PORT${KV_DISK_DIR:+ --kv-disk-dir $KV_DISK_DIR}${KV_DISK_SPACE_MB:+ --kv-disk-space-mb $KV_DISK_SPACE_MB}"
}

# --------------------------------------------------------------------------
# download
# --------------------------------------------------------------------------
ensure_hf() {
    if [ -n "${HF_BIN:-}" ]; then HF="$HF_BIN"; return; fi
    if command -v hf >/dev/null 2>&1 && hf download --help >/dev/null 2>&1; then HF=hf; return; fi
    if command -v huggingface-cli >/dev/null 2>&1; then HF=huggingface-cli; return; fi
    if [ -x "$HOME/hfenv/bin/hf" ]; then HF="$HOME/hfenv/bin/hf"; return; fi
    die "no Hugging Face CLI found (looked for hf, huggingface-cli and ~/hfenv/bin/hf); install huggingface_hub, or use the curl fallback by setting HF=curl"
}

hf_download() {
    "$HF" download --help 2>&1 | grep -q -- '--include' \
        || die "$HF does not support --include, which is how this script fetches the 48 parts and the metadata. Upgrade huggingface_hub, or run with HF=curl."
    export HF_HUB_MAX_WORKERS="$MAX_WORKERS"
    export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-120}"
    [ -n "${ENDPOINT:-}" ] && export HF_ENDPOINT="$ENDPOINT"
    [ "${NO_XET:-0}" = 1 ] && export HF_HUB_DISABLE_XET=1
    local -a rev=() inc=()
    [ -n "$REVISION" ] && rev=(--revision "$REVISION")
    local p
    for p in "*.gguf" "${METADATA[@]}" tensor-manifest.json memory-budget.json files.json; do
        inc+=(--include "$p")
    done
    "$HF" download "$REPO" "${rev[@]}" "${inc[@]}" --local-dir "$MODEL_DIR" --max-workers "$MAX_WORKERS"
}

curl_file() {   # $1 = repository-relative path
    local f="$1" dest="$MODEL_DIR/$1" tmp="$MODEL_DIR/$1.partial"
    local want got
    want=$(payload_size "$f")
    got=$(fsize "$dest")
    if [ "$want" != 0 ] && [ "$got" = "$want" ]; then return 0; fi
    [ "$want" = 0 ] && [ -f "$dest" ] && return 0
    say "  curl $f"
    curl -fL --retry 5 --retry-delay 3 --connect-timeout 30 -C - \
        -o "$tmp" "https://huggingface.co/$REPO/resolve/$REVISION/$f" \
        || { warn "curl failed on $f; re-run download to resume"; return 1; }
    mv -f "$tmp" "$dest"
}

curl_download() {
    need curl
    local f fail=0
    while IFS= read -r f; do
        [ "$(fsize "$MODEL_DIR/$f")" = "$(payload_size "$f")" ] && continue
        curl_file "$f" || fail=1
    done < <(payload_names)
    for f in "${METADATA[@]}"; do
        curl_file "$f" || fail=1
    done
    return "$fail"
}

cmd_download() {
    mkdir -p "$MODEL_DIR" "$STATE_DIR"
    local missing meta_missing=0 f
    missing=$(payload_missing_bytes)
    for f in "${METADATA[@]}"; do
        [ -f "$MODEL_DIR/$f" ] || meta_missing=$((meta_missing + 1))
    done

    if [ "$missing" = 0 ] && [ "$meta_missing" = 0 ]; then
        say "all $PARTS payload parts and the metadata are present ($(human "$PAYLOAD_BYTES"))"
    else
        local free need=$missing
        [ "$need" -gt 0 ] && need=$((need + 1073741824))
        free=$(df_avail "$MODEL_DIR")
        [ -z "$free" ] || [ "$free" -gt "$need" ] \
            || die "$(df_target "$MODEL_DIR") has $(human ${free:-0}) free; the missing payload plus slack needs $(human "$need")"
        say "fetching $(human "$missing") of payload and $meta_missing metadata file(s) into $MODEL_DIR, resumable"
        if [ "${HF:-}" = curl ]; then
            curl_download || die "the curl fetch did not finish; run the same command again to resume"
        else
            ensure_hf
            say "  using $HF; the CLI resolves the file list first and can be quiet for a while"
            hf_download || die "the Hugging Face fetch failed; run the same command again to resume"
        fi
    fi

    # Sizes first, so a truncated file is named before any hashing starts.
    local bad=0 want got
    while IFS= read -r f; do
        want=$(payload_size "$f"); got=$(fsize "$MODEL_DIR/$f")
        [ "$got" = "$want" ] || { warn "$f is $got bytes, published $want"; bad=1; }
    done < <(payload_names)
    for f in "${METADATA[@]}"; do
        [ -f "$MODEL_DIR/$f" ] || { warn "metadata missing: $f"; bad=1; }
    done
    [ "$bad" = 0 ] || die "the fetch is incomplete; re-run download to resume, then verify"
    local extra; extra=$(extra_gguf || true)
    [ -z "$extra" ] || die "the directory holds undeclared .gguf file(s): $(printf '%s ' $extra). Move them out before verify."
    say "sizes ok: $PARTS parts and $(printf '%s' "${#METADATA[@]}") metadata files. Next: bash $0 verify"
}

# --------------------------------------------------------------------------
# verify
# --------------------------------------------------------------------------
cmd_verify() {
    need sha256sum
    local t0=$SECONDS bad=0 f want got

    [ -d "$MODEL_DIR" ] || die "$MODEL_DIR does not exist; run download first"
    local extra; extra=$(extra_gguf || true)
    [ -z "$extra" ] || die "$MODEL_DIR holds undeclared .gguf file(s): $(printf '%s ' $extra). Move them out; release.json allows only the declared names."

    # 1. Sizes. A truncated part is named before 107 GB of hashing starts.
    while IFS= read -r f; do
        want=$(payload_size "$f"); got=$(fsize "$MODEL_DIR/$f")
        [ "$got" = "$want" ] || { warn "  $f is $got bytes, published $want"; bad=1; }
    done < <(payload_names)
    [ "$bad" = 0 ] || die "the payload has a wrong or missing file; run download, then verify"

    # 2. The manifest root. release.json's digest is the value the engine's own
    #    ERNIE campaign record calls the release manifest SHA-256.
    [ -f "$MODEL_DIR/release.json" ] || die "$MODEL_DIR/release.json is missing; run download"
    got=$(sha_file "$MODEL_DIR/release.json")
    [ "$got" = "$MANIFEST_SHA" ] \
        || die "release.json hashes to $got, not the pinned $MANIFEST_SHA: this is not the pinned revision"
    say "release.json ok: $MANIFEST_SHA"

    # 3. Metadata the engine and the chat protocol read.
    local pair name sha
    for pair in \
        "config.json $CONFIG_SHA" \
        "tokenizer.json $TOKENIZER_SHA" \
        "tokenizer_config.json $TOKENIZER_CONFIG_SHA" \
        "generation_config.json $GENERATION_CONFIG_SHA" \
        "encoding_ernie.py $ENCODING_SHA" \
        "decoding_ernie.py $DECODING_SHA" \
        "tokenization_ernie.py $TOKENIZATION_SHA"
    do
        name=${pair% *}; sha=${pair#* }
        [ -f "$MODEL_DIR/$name" ] || { warn "  $name is missing"; bad=1; continue; }
        got=$(sha_file "$MODEL_DIR/$name")
        if [ "$got" = "$sha" ]; then say "  $name ok"
        else warn "  $name MISMATCH: $got, published $sha"; bad=1; fi
    done
    [ "$bad" = 0 ] || die "metadata mismatch; nothing here should be served until it is fixed"
    [ -f "$MODEL_DIR/SHA256SUMS" ] || { warn "  SHA256SUMS is missing"; bad=1; }
    [ "$bad" = 0 ] || die "metadata missing; run download, then verify"

    # 4. The 48 payload digests. sha256sum -c prints one OK line per file; this
    #    reads all 107 GB, which is the point of the action.
    local list; list=$(mktemp) || die "cannot create a temporary file"
    payload_manifest > "$list"
    local n; n=$(wc -l < "$list")
    [ "$n" = "$PARTS" ] || { rm -f "$list"; die "internal manifest has $n lines, expected $PARTS"; }
    say "hashing $PARTS parts ($(human "$PAYLOAD_BYTES")); one OK line per file, expect minutes"
    ( cd "$MODEL_DIR" && sha256sum -c "$list" ) || { rm -f "$list"; die "a payload digest does not match the pinned release; re-fetch the named file(s)"; }
    rm -f "$list"

    write_verify_mark || die "every digest matched, but the record could not be written at $(verify_mark_path)"
    say "verify passed in $((SECONDS - t0))s; record written: $(verify_mark_path)"
    say "  identity: layer-01 $LAYER01_SHA, layer-43 $LAYER43_SHA, body $BODY_SHA, dspark $DSPARK_SHA, embed $EMBED_SHA"
}

# --------------------------------------------------------------------------
# build / check
# --------------------------------------------------------------------------
engine_floor() {
    git -C "$ENGINE_DIR" rev-parse --git-dir >/dev/null 2>&1 || return 0
    local head; head=$(git -C "$ENGINE_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)
    if git -C "$ENGINE_DIR" merge-base --is-ancestor "$ENGINE_PIN" HEAD 2>/dev/null; then
        say "engine ok: $head contains the pinned $ENGINE_PIN"
    else
        warn "engine is $head, which does not contain $ENGINE_PIN; it may serve ERNIE, but the card's 1,169.98/22.96 numbers need that build"
    fi
}

cmd_build() {
    if [ "$NO_BUILD" = 1 ]; then
        [ -x "$SERVER_BIN" ] || die "--no-build was given but $SERVER_BIN is not executable"
        say "runtime ok: $SERVER_BIN (--no-build)"
        engine_floor
        return 0
    fi
    need make
    if ! git -C "$ENGINE_DIR" rev-parse --git-dir >/dev/null 2>&1; then
        need git
        [ ! -e "$ENGINE_DIR" ] || die "$ENGINE_DIR exists but is not a git checkout; move it aside or pass --engine-dir"
        say "cloning $ENGINE_REPO into $ENGINE_DIR"
        mkdir -p "$(dirname "$ENGINE_DIR")"
        git clone "$ENGINE_REPO" "$ENGINE_DIR" || die "git clone failed"
        git -C "$ENGINE_DIR" checkout "$ENGINE_PIN" || die "could not check out $ENGINE_PIN"
    else
        local head; head=$(git -C "$ENGINE_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)
        [ "$head" = "${ENGINE_PIN:0:7}" ] || say "using the existing checkout at $head (pin $ENGINE_PIN); it is not moved"
    fi
    say "building the engine in $ENGINE_DIR with: make cuda-spark"
    ( cd "$ENGINE_DIR" && make cuda-spark ) || die "the engine build failed"
    [ -x "$SERVER_BIN" ] || die "the build finished but $SERVER_BIN is not executable"
    say "runtime ok: $SERVER_BIN"
    engine_floor
}

start_args() {
    local -a args=(--cuda -m "$MODEL_DIR" --max-seqs "$MAX_SEQS"
                   --mem-floor-gb "$MEM_FLOOR_GB" --model-id "$MODEL_ID")
    case "$MTP_MODE" in
        off)  args+=(--mtp-mode off) ;;
        auto) args+=(--mtp-mode auto) ;;
        on)   args+=(--mtp-mode on --mtp-draft "$MTP_DRAFT") ;;
    esac
    if [ -n "$KV_DISK_DIR" ]; then
        mkdir -p "$KV_DISK_DIR"
        args+=(--kv-disk-dir "$KV_DISK_DIR")
        [ -n "$KV_DISK_SPACE_MB" ] && args+=(--kv-disk-space-mb "$KV_DISK_SPACE_MB")
    fi
    args+=(--host "$HOST_ADDR" --port "$PORT")
    printf '%s\n' "${args[@]}"
}

cmd_check() {
    [ -x "$SERVER_BIN" ] || die "no executable at $SERVER_BIN; run: bash $0 build"
    verify_mark_ok || die "no verification record matches the bytes on disk; run verify first"
    resolve_kv_dir
    say "asking the engine for --check-config; it reads and verifies the selected parts"
    "$SERVER_BIN" --cuda -m "$MODEL_DIR" --max-seqs "$MAX_SEQS" --mem-floor-gb "$MEM_FLOOR_GB" --check-config
}

# --------------------------------------------------------------------------
# start / stop / status / logs / test
# --------------------------------------------------------------------------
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

wait_ready() {
    local t0=$SECONDS pid; pid=$(cat "$PIDF")
    say "waiting for /v1/models on 127.0.0.1:$PORT (up to ${READY_TIMEOUT}s; the load reads 107 GB)"
    while [ $((SECONDS - t0)) -lt "$READY_TIMEOUT" ]; do
        kill -0 "$pid" 2>/dev/null || return 1
        if curl -fsS --max-time 3 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
            say "server ready after $((SECONDS - t0))s"
            return 0
        fi
        sleep 5
    done
    return 1
}

cmd_start() {
    resolve_kv_dir
    local missing; missing=$(payload_missing_bytes)
    [ "$missing" = 0 ] || die "$MODEL_DIR is missing $(human "$missing") of payload; run download"
    local extra; extra=$(extra_gguf || true)
    [ -z "$extra" ] || die "undeclared .gguf file(s) in $MODEL_DIR: $(printf '%s ' $extra); release.json allows only the declared names"
    verify_mark_ok || die "no verification record matches the bytes on disk ($(verify_mark_path)).
       Run: bash $0 verify
       It checks the 48 sizes and SHA-256 digests against the pinned release and writes the record."
    [ -x "$SERVER_BIN" ] || die "no executable at $SERVER_BIN; build it with: bash $0 build"
    need curl
    alive && die "already running (pid $(cat "$PIDF")); stop it first with: bash $0 stop"

    local owners; owners=$(ps -eo pid=,comm=,args= | awk '$2 == "ds4-server" || $2 == "ds4-server-rs" {print}' | grep -v "install-ernie55" || true)
    if [ -n "$owners" ] && [ "$ALLOW_SHARED" != 1 ]; then
        printf 'ernie55: another ds4-server is running:\n%s\n' "$owners" >&2
        die "stop it first (the engine takes a single global lock), or set ALLOW_SHARED=1 to overrule"
    fi

    local a; a=$(avail_mb)
    [ "$a" -ge "$START_FLOOR_MB" ] || die "only $a MB available, need $START_FLOOR_MB: stop another model first"

    mkdir -p "$STATE_DIR"
    [ -n "$KV_DISK_DIR" ] && mkdir -p "$KV_DISK_DIR"
    local -a args; mapfile -t args < <(start_args)

    say "starting ds4-server on $HOST_ADDR:$PORT (the card reports the plan at 108.929 GiB, chunk $DS4_ERNIE55_PREFILL_CHUNK)"
    say "  release:  $MODEL_DIR"
    say "  state:    $STATE_DIR"
    say "  drafter:  --mtp-mode $MTP_MODE$([ "$MTP_MODE" = on ] && printf ' --mtp-draft %s' "$MTP_DRAFT")"
    say "  kv disk:  $([ -n "$KV_DISK_DIR" ] && echo "$KV_DISK_DIR (session snapshots)" || echo off)"
    say "  log:      $SERVER_LOG"
    setsid nohup "$SERVER_BIN" "${args[@]}" >"$SERVER_LOG" 2>&1 </dev/null &
    echo $! >"$PIDF"

    if [ "$WATCHDOG" = 1 ]; then
        export -f watchdog avail_mb
        nohup bash -c "watchdog $(cat "$PIDF") $KILL_MB '$WD_LOG'" >/dev/null 2>&1 </dev/null &
        echo $! >"$WD_PIDF"
        say "  watchdog pid $(cat "$WD_PIDF"), stops the server if MemAvailable stays below ${KILL_MB} MB"
    fi

    if wait_ready; then
        say "serving: http://$HOST_ADDR:$PORT/v1 (model id '$MODEL_ID')"
        say "next: bash $0 test"
    else
        warn "no answer on 127.0.0.1:$PORT within ${READY_TIMEOUT}s"
        tail -n 40 "$SERVER_LOG" >&2 || true
        die "the server did not become ready; the log above and $SERVER_LOG have the reason"
    fi
}

cmd_stop() {
    local stopped=0 pid
    if [ -s "$WD_PIDF" ]; then
        pid=$(cat "$WD_PIDF")
        kill "$pid" 2>/dev/null && say "stopped watchdog $pid" || true
        rm -f "$WD_PIDF"
    fi
    if alive; then
        pid=$(cat "$PIDF")
        say "stopping ds4-server pid $pid"
        kill "$pid" 2>/dev/null || true
        local i
        for i in $(seq 1 20); do
            kill -0 "$pid" 2>/dev/null || break
            sleep 1
        done
        kill -0 "$pid" 2>/dev/null && { warn "still alive after 20s; sending SIGKILL"; kill -9 "$pid" 2>/dev/null || true; }
        rm -f "$PIDF"
        stopped=1
    else
        rm -f "$PIDF"
    fi
    [ "$stopped" = 1 ] || say "not running"
}

cmd_status() {
    resolve_kv_dir
    if alive; then
        say "running: pid $(cat "$PIDF")"
    else
        say "not running"
    fi
    local models
    if models=$(curl -fsS --max-time 3 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null); then
        printf '%s\n' "$models" | head -c 400
        printf '\n'
    else
        say "port $PORT: no answer"
    fi
    say "record: $(verify_mark_ok && echo matches || echo 'none or stale')"
    say "payload: $(human "$(payload_present_bytes)") of $(human "$PAYLOAD_BYTES")"
    say "disk free: $(human "$(df_avail "$MODEL_DIR")")"
    if [ -f "$SERVER_LOG" ]; then
        say "last log lines:"
        tail -n 5 "$SERVER_LOG"
    fi
}

cmd_logs() { [ -f "$SERVER_LOG" ] || die "no log at $SERVER_LOG"; tail -n "${LINES:-100}" "$SERVER_LOG"; }

cmd_test() {
    need curl
    say "GET /v1/models"
    curl -fsS --max-time 10 "http://127.0.0.1:$PORT/v1/models" || die "the server does not answer on port $PORT"
    printf '\n'
    say "POST /v1/chat/completions"
    local body
    body=$(curl -fsS --max-time 300 "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' \
        -d "{\"model\":\"$MODEL_ID\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word OK.\"}],\"max_tokens\":32,\"temperature\":0}" \
    ) || die "the chat completion failed"
    printf '%s\n' "$body"
    case "$body" in
        *'"choices"'*) say "test passed: /v1/models and a chat completion answered";;
        *) die "the response has no choices";;
    esac
}

# --------------------------------------------------------------------------
# selftest: no payload, no network
# --------------------------------------------------------------------------
cmd_selftest() {
    local fail=0

    # Names: 48 unique parts, every layer from 01 to 45 present once.
    local names n count
    names=$(payload_names)
    count=$(printf '%s\n' "$names" | wc -l)
    if [ "$count" = "$PARTS" ]; then say "selftest: $count payload names"; else warn "selftest: $count names, expected $PARTS"; fail=1; fi
    for n in $(seq -w 1 45); do
        printf '%s\n' "$names" | grep -qxF "layer-$n-experts.gguf" \
            || { warn "selftest: layer-$n missing from the name list"; fail=1; }
    done

    # Sizes: the three groups add to the published payload.
    local sum=0
    for f in $names; do sum=$((sum + $(payload_size "$f"))); done
    if [ "$sum" = "$PAYLOAD_BYTES" ]; then say "selftest: payload arithmetic $sum bytes"; else warn "selftest: payload sums to $sum, expected $PAYLOAD_BYTES"; fail=1; fi

    # The manifest: 48 lines, unique files, 64-hex digests.
    local mlines; mlines=$(payload_manifest)
    local mc; mc=$(printf '%s\n' "$mlines" | wc -l)
    [ "$mc" = "$PARTS" ] || { warn "selftest: manifest has $mc lines"; fail=1; }
    local dup; dup=$(printf '%s\n' "$mlines" | awk '{print $2}' | sort | uniq -d)
    [ -z "$dup" ] || { warn "selftest: duplicate manifest entries: $dup"; fail=1; }
    while read -r sha f; do
        hex64 "$sha" || { warn "selftest: bad digest for $f"; fail=1; }
        printf '%s\n' "$names" | grep -qxF "$f" || { warn "selftest: manifest names $f, not a payload file"; fail=1; }
    done <<< "$mlines"

    # The verification record's staleness rule, on zero-byte placeholders.
    local tmp; tmp=$(mktemp -d) || die "selftest: mktemp failed"
    (
        MODEL_DIR="$tmp/model"; STATE_DIR="$tmp/state"; mkdir -p "$MODEL_DIR" "$STATE_DIR"
        for p in $(payload_names) "${METADATA[@]}"; do : > "$MODEL_DIR/$p"; done
        write_verify_mark >/dev/null 2>&1 || exit 1
        verify_mark_ok || exit 2
        touch -d '2000-01-01 00:00:00' "$MODEL_DIR/layer-01-experts.gguf"
        verify_mark_ok && exit 3
        exit 0
    )
    case $? in
        0) say "selftest: the record accepts what it wrote and goes stale on a touch";;
        *) warn "selftest: the record logic failed"; fail=1;;
    esac
    rm -rf "$tmp"

    [ "$fail" = 0 ] && say "selftest passed" || die "selftest found a defect"
}

# --------------------------------------------------------------------------
# install
# --------------------------------------------------------------------------
cmd_install() {
    preflight
    cmd_download
    cmd_verify
    cmd_build
    cmd_check
    [ "$NO_START" = 1 ] && { say "--no-start: stopping before start"; return 0; }
    cmd_start
}

# --------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------
usage() { sed -n '2,/^set -Eeuo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }

action=""
while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --dir|--dir=*)       if [ "$1" = "--dir" ]; then MODEL_DIR="$2"; shift 2; else MODEL_DIR="${1#--dir=}"; shift; fi ;;
        --state-dir|--state-dir=*) if [ "$1" = "--state-dir" ]; then STATE_DIR="$2"; shift 2; else STATE_DIR="${1#--state-dir=}"; shift; fi ;;
        --engine-dir|--engine-dir=*) if [ "$1" = "--engine-dir" ]; then ENGINE_DIR="$2"; shift 2; else ENGINE_DIR="${1#--engine-dir=}"; shift; fi; [ "$SERVER_BIN_SET" = 1 ] || SERVER_BIN="$ENGINE_DIR/ds4-server" ;;
        --engine-rev)       [ $# -ge 2 ] || die "--engine-rev needs a SHA"; ENGINE_PIN="$2"; shift 2 ;;
        --server-bin)       [ $# -ge 2 ] || die "--server-bin needs a path"; SERVER_BIN="$2"; SERVER_BIN_SET=1; shift 2 ;;
        --revision)         [ $# -ge 2 ] || die "--revision needs a SHA"; REVISION="$2"; shift 2 ;;
        --hf-bin)           [ $# -ge 2 ] || die "--hf-bin needs a path"; HF_BIN="$2"; shift 2 ;;
        --max-workers)      [ $# -ge 2 ] || die "--max-workers needs a number"; MAX_WORKERS="$2"; shift 2 ;;
        --port)             [ $# -ge 2 ] || die "--port needs a number"; PORT="$2"; shift 2 ;;
        --host)             [ $# -ge 2 ] || die "--host needs an address"; HOST_ADDR="$2"; shift 2 ;;
        --max-seqs)         [ $# -ge 2 ] || die "--max-seqs needs a number"; MAX_SEQS="$2"; shift 2 ;;
        --mtp-mode)         [ $# -ge 2 ] || die "--mtp-mode needs off|auto|on"; MTP_MODE="$2"; shift 2 ;;
        --mtp-draft)        [ $# -ge 2 ] || die "--mtp-draft needs a count"; MTP_DRAFT="$2"; shift 2 ;;
        --mem-floor-gb)     [ $# -ge 2 ] || die "--mem-floor-gb needs a number"; MEM_FLOOR_GB="$2"; shift 2 ;;
        --kv-disk-dir)      [ $# -ge 2 ] || die "--kv-disk-dir needs a directory"; KV_DISK_DIR="$2"; shift 2 ;;
        --kv-disk-space-mb) [ $# -ge 2 ] || die "--kv-disk-space-mb needs a number"; KV_DISK_SPACE_MB="$2"; shift 2 ;;
        --no-kv-disk)       NO_KV_DISK=1; shift ;;
        --watchdog)         [ $# -ge 2 ] || die "--watchdog needs 0 or 1"; WATCHDOG="$2"; shift 2 ;;
        --no-watchdog)      WATCHDOG=0; shift ;;
        --no-build)         NO_BUILD=1; shift ;;
        --no-start)         NO_START=1; shift ;;
        --allow-shared)     ALLOW_SHARED=1; shift ;;
        --) shift; break ;;
        -*) die "unknown option: $1 (see --help)" ;;
        *) action="$1"; shift; break ;;
    esac
done
[ $# -eq 0 ] || die "unexpected argument: $1"

case "$MTP_MODE" in off|auto|on) ;; *) die "--mtp-mode must be off, auto or on";; esac
case "$WATCHDOG" in 0|1) ;; *) die "--watchdog must be 0 or 1";; esac

case "${action:-plan}" in
    preflight) preflight ;;
    plan)      cmd_plan ;;
    download)  cmd_download ;;
    verify)    cmd_verify ;;
    build)     cmd_build ;;
    check)     cmd_check ;;
    start)     cmd_start ;;
    stop)      cmd_stop ;;
    status)    cmd_status ;;
    logs)      cmd_logs ;;
    test)      cmd_test ;;
    selftest)  cmd_selftest ;;
    install)   cmd_install ;;
    *)         die "unknown action: $action (preflight, download, verify, build, check, start, stop, status, logs, test, plan, selftest, install)" ;;
esac
