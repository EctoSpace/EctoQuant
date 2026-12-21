#!/bin/sh
# Fresh clone check for Qwen3.8-27B on a Mac: build the native Metal runner from a clean clone and verify a
# downloaded qwen3.8-27b .ecqf end to end. Qwen3.5-9B is checked by `ectoquant start` (docs/TRY_IT.md, sections 9 and 10).
#
#   sh release/verify_install.sh REPO_URL_OR_PATH MODEL.ecqf [WORKDIR]
#
# Shipping no cartridge is fine: without --ecpl the runner uses theta = 0 (identity).
# Steps (stops at the first failure, prints PASS or FAIL per step):
#   1. git clone into WORKDIR (default: a new temp folder)
#   2. make -C native (needs Xcode command line tools)
#   3. deep integrity check of the model (tensor table SHA-256, manifest SHA-256, tensor region, sidecar pins)
#   4. format-tool unit tests on a synthetic file
#   5. pinned sidecars: the runner must refuse a tampered tokenizer
#   6. a short greedy generation with no cartridge (theta = 0, the identity), run twice; the two outputs must be identical
# Steps 3 to 6 use the GPU; run nothing else heavy at the same time.
set -u
REPO=${1:?repo url or path}
MODEL=${2:?path to .ecqf}
WORK=${3:-$(mktemp -d)}
mkdir -p "$WORK" && WORK=$(cd "$WORK" && pwd)
case "$REPO" in /*|*://*|*@*) ;; *) REPO=$(cd "$REPO" && pwd);; esac
MODEL=$(cd "$(dirname "$MODEL")" && pwd)/$(basename "$MODEL")
fail() { echo "FAIL $1"; exit 1; }
step() { echo "PASS $1"; }

git clone -q "$REPO" "$WORK/ectoquant" || fail "clone"
cd "$WORK/ectoquant" || fail "cd"
step "clone ($(git rev-parse --short HEAD))"
make -s -C native > "$WORK/build.log" 2>&1 || { tail -20 "$WORK/build.log"; fail "build"; }
step "build"
mkdir -p models
ln -sf "$MODEL" models/qwen3.8-27b-v2.ecqf
python3 -B python/inspect_ecqf.py models/qwen3.8-27b-v2.ecqf --deep --json "$WORK/inspect.json" > "$WORK/inspect.log" 2>&1 || { tail -20 "$WORK/inspect.log"; fail "integrity"; }
step "integrity (deep)"
python3 -B python/tests/test_m1.py > "$WORK/test_m1.log" 2>&1 || { tail -20 "$WORK/test_m1.log"; fail "format tests"; }
step "format tests"
python3 -B python/tests/test_sidecars.py > "$WORK/sidecars.log" 2>&1 || { tail -20 "$WORK/sidecars.log"; fail "sidecar pins"; }
step "sidecar pins"
for k in 1 2; do
  native/build/ectoquant run --model models/qwen3.8-27b-v2.ecqf --tokenizer-dir sidecars/qwen3.8-27b \
    --prompt "Write a Python function is_prime(n)." --max-tokens 64 --json "$WORK/run$k.json" > "$WORK/run$k.log" 2>&1 \
    || { tail -20 "$WORK/run$k.log"; fail "generate"; }
done
python3 -c "import json,sys;a,b=(json.load(open(sys.argv[k])) for k in (1,2));ka=[k for k in a if 'ids' in k or k=='text'];sys.exit(0 if ka and all(a[k]==b[k] for k in ka) else 1)" "$WORK/run1.json" "$WORK/run2.json" || fail "deterministic output"
step "deterministic output"
echo "ALL PASS ($WORK)"
