#!/bin/bash

#
# Build BLIS for the wasm32 configuration with Emscripten and run the
# fast testsuite and Fortran ABI checks under Node.js.
#
# Usage:
#
#   EMSDK=/path/to/emsdk ci/wasm/do_wasm.sh
#

set -euo pipefail

script_name=${0##*/}

# Run from the top-level source directory, like ci/do_testsuite.sh.
cd "$(dirname "$0")/../.."
DIST_PATH="$(pwd)"

ARTIFACTS_DIR="${ARTIFACTS_DIR:-$DIST_PATH/wasm-artifacts}"
GENERAL_INPUT="testsuite/input.general.fast"
OPS_INPUT="testsuite/input.operations.fast"
TESTSUITE_BIN="test_libblis.x"
TESTSUITE_OUT="output.testsuite"
JOBS="${JOBS:-$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}"

log() { echo "$script_name: $*"; }
die() { echo "$script_name: error: $*" >&2; exit 1; }

# run_wasm_test <name> <emcc arguments...>: link $ARTIFACTS_DIR/<name>.js,
# run it under $NODE and print its output. A failing step prints the end
# of its log before stopping.
run_wasm_test() {
	local name=$1
	shift
	log "compiling $name"
	if ! emcc "$@" -o "$ARTIFACTS_DIR/$name.js" > "$ARTIFACTS_DIR/$name.build.log" 2>&1; then
		tail -n 40 "$ARTIFACTS_DIR/$name.build.log" >&2
		die "$name failed to build; see $ARTIFACTS_DIR/$name.build.log"
	fi
	log "running $name under $NODE"
	if ! "$NODE" "$ARTIFACTS_DIR/$name.js" > "$ARTIFACTS_DIR/$name.log" 2>&1; then
		tail -n 40 "$ARTIFACTS_DIR/$name.log" >&2
		die "$name exited nonzero; see $ARTIFACTS_DIR/$name.log"
	fi
	cat "$ARTIFACTS_DIR/$name.log"
}

rm -rf "$ARTIFACTS_DIR"
mkdir -p "$ARTIFACTS_DIR"

if [ -n "${EMSDK:-}" ]; then
	[ -f "$EMSDK/emsdk_env.sh" ] || die "EMSDK is set to '$EMSDK' but $EMSDK/emsdk_env.sh does not exist"
	# emsdk_env.sh unsets EM_CACHE; preserve a caller-provided path.
	_saved_em_cache="${EM_CACHE:-}"
	# shellcheck disable=SC1090,SC1091
	EMSDK_QUIET=1 source "$EMSDK/emsdk_env.sh"
	if [ -n "$_saved_em_cache" ]; then
		export EM_CACHE="$_saved_em_cache"
	fi
	unset _saved_em_cache
fi

for tool in emcc emar emranlib; do
	command -v "$tool" > /dev/null 2>&1 || die "$tool not found on PATH; set EMSDK=/path/to/emsdk or activate emsdk first"
done

# Prefer an explicit NODE, then the node bundled with emsdk, then PATH.
NODE="${NODE:-${EMSDK_NODE:-node}}"
command -v "$NODE" > /dev/null 2>&1 || die "node executable '$NODE' not found"

{
	echo "date:   $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
	echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
	echo "emcc:   $(emcc --version | sed -n '1p')"
	echo "node:   $("$NODE" --version)"
} | tee "$ARTIFACTS_DIR/versions.txt"

# A stale in-tree config.mk would contaminate this build.
if [ -f config.mk ]; then
	log "found existing config.mk; running make distclean"
	make distclean
fi

log "configuring (wasm32)"
if ! ./configure CC=emcc AR=emar RANLIB=emranlib \
	--disable-threading --disable-shared --enable-cblas --complex-return=gnu wasm32 \
	> "$ARTIFACTS_DIR/configure.log" 2>&1; then
	tail -n 40 "$ARTIFACTS_DIR/configure.log" >&2
	die "configure failed; see $ARTIFACTS_DIR/configure.log"
fi

log "building libblis.a (-j$JOBS)"
if ! make -j"$JOBS" > "$ARTIFACTS_DIR/build.log" 2>&1; then
	tail -n 40 "$ARTIFACTS_DIR/build.log" >&2
	die "build failed; see $ARTIFACTS_DIR/build.log"
fi

# Link through the Makefile's LINKER variable so the configure-computed
# LDFLAGS (-lm etc.) are preserved. --preload-file bakes the fast inputs
# into test_libblis.data for the Emscripten virtual FS; the heap must
# grow past the 16MB default for the testsuite's allocations.
emcc_test_linker="emcc -sALLOW_MEMORY_GROWTH=1"
emcc_test_linker="$emcc_test_linker --preload-file $GENERAL_INPUT@$GENERAL_INPUT"
emcc_test_linker="$emcc_test_linker --preload-file $OPS_INPUT@$OPS_INPUT"

log "building $TESTSUITE_BIN (-j$JOBS)"
if ! make -j"$JOBS" testsuite-bin LINKER="$emcc_test_linker" > "$ARTIFACTS_DIR/link.log" 2>&1; then
	tail -n 40 "$ARTIFACTS_DIR/link.log" >&2
	die "testsuite link failed; see $ARTIFACTS_DIR/link.log"
fi

log "running testsuite under $NODE"
run_status=0
# Run the binary directly to capture stdout and stderr together, preserve the
# exit status (Makefile T=1 targets pipe through tee), and save output on error.
"$NODE" "./$TESTSUITE_BIN" -g "$GENERAL_INPUT" -o "$OPS_INPUT" \
	> "$TESTSUITE_OUT" 2>&1 || run_status=$?

cp "$TESTSUITE_OUT" "$ARTIFACTS_DIR/output.testsuite"

if [ "$run_status" -ne 0 ]; then
	tail -n 40 "$TESTSUITE_OUT" >&2
	die "testsuite process exited with status $run_status; see $ARTIFACTS_DIR/output.testsuite"
fi

"$DIST_PATH/testsuite/check-blistest.sh" "$TESTSUITE_OUT"
pass_count="$(grep -c '[[:space:]]PASS$' "$TESTSUITE_OUT" || true)"
[ "$pass_count" -gt 0 ] || die "testsuite produced no PASS results; see $ARTIFACTS_DIR/output.testsuite"
log "testsuite passed ($pass_count PASS lines)"

# Call the Fortran-77 BLAS symbols with the prototypes an external caller
# such as SciPy uses. wasm-ld only warns about a signature mismatch and
# turns the call into a trap, so the link must treat warnings as errors.
run_wasm_test test-f77-abi ci/wasm/test-f77-abi.c \
	-O2 lib/wasm32/libblis.a -lm -sALLOW_MEMORY_GROWTH=1 -Wl,--fatal-warnings

log "WASM testsuite passed; artifacts in $ARTIFACTS_DIR"
