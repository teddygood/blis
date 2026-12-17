#!/bin/bash

#
# Link the candidate BLIS archive (lib/wasm32/libblis.a, built by
# ci/wasm/do_wasm.sh) into semicolon-lapack and run its CMocka test suite
# as WebAssembly under Node.js.
#
# Usage:
#
#   EMSDK=/path/to/emsdk ci/wasm/do_lapack.sh
#

set -euo pipefail

script_name=${0##*/}

cd "$(dirname "$0")/../.."
DIST_PATH="$(pwd)"

WORK_DIR="${WORK_DIR:-$DIST_PATH/wasm-lapack-work}"
ARTIFACTS_DIR="${ARTIFACTS_DIR:-$DIST_PATH/wasm-artifacts/lapack}"
SEMI_LAPACK_REPO="https://github.com/ilayn/semicolon-lapack.git"
SEMI_LAPACK_REF="${SEMI_LAPACK_REF:-v0.01.5-pre}"
CMOCKA_REPO="https://gitlab.com/cmocka/cmocka.git"
CMOCKA_REF="${CMOCKA_REF:-cmocka-2.0.0}"
MESON="${MESON:-meson}"
JOBS="${JOBS:-$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}"
TEST_JOBS="${TEST_JOBS:-2}"
TIMEOUT_MULT="${TIMEOUT_MULT:-4}"

CANDIDATE_LIB="$DIST_PATH/lib/wasm32/libblis.a"
CANDIDATE_INC="$DIST_PATH/include/wasm32"

log() { echo "$script_name: $*"; }
die() { echo "$script_name: error: $*" >&2; exit 1; }

[ -f "$CANDIDATE_LIB" ] && [ -f "$CANDIDATE_INC/blis.h" ] \
	|| die "candidate BLIS archive or headers missing under $DIST_PATH; run ci/wasm/do_wasm.sh first"

rm -rf "$ARTIFACTS_DIR" "$WORK_DIR"
mkdir -p "$ARTIFACTS_DIR" "$WORK_DIR"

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

NODE="${NODE:-${EMSDK_NODE:-node}}"
for tool in emcc emcmake cmake ninja pkg-config python3 "$MESON" "$NODE"; do
	command -v "$tool" > /dev/null 2>&1 || die "$tool not found on PATH"
done
NODE_BIN="$(command -v "$NODE")"
blis_version="$(awk -F':=' '/^VERSION/{gsub(/ /,"",$2); print $2}' config.mk 2>/dev/null || true)"
blis_version="${blis_version:-2.1}"

{
	echo "date:             $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
	echo "commit:           $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
	echo "emcc:             $(emcc --version | sed -n '1p')"
	echo "node:             $("$NODE_BIN" --version)"
	echo "meson:            $("$MESON" --version)"
	echo "semicolon-lapack: $SEMI_LAPACK_REF"
	echo "cmocka:           $CMOCKA_REF"
} | tee "$ARTIFACTS_DIR/versions.txt"

SEMI_DIR="$WORK_DIR/semicolon-lapack"
CMOCKA_DIR="$WORK_DIR/cmocka"
CMOCKA_PREFIX="$WORK_DIR/prefix"
PC_DIR="$WORK_DIR/pkgconfig"

log "cloning semicolon-lapack ($SEMI_LAPACK_REF) and cmocka ($CMOCKA_REF)"
git -c advice.detachedHead=false clone -q --depth 1 --branch "$SEMI_LAPACK_REF" "$SEMI_LAPACK_REPO" "$SEMI_DIR"
git -c advice.detachedHead=false clone -q --depth 1 --branch "$CMOCKA_REF" "$CMOCKA_REPO" "$CMOCKA_DIR"

log "building cmocka (static wasm32)"
if ! emcmake cmake -S "$CMOCKA_DIR" -B "$CMOCKA_DIR/build" \
	-DCMAKE_INSTALL_PREFIX="$CMOCKA_PREFIX" \
	-DCMAKE_INSTALL_LIBDIR=lib \
	-DBUILD_SHARED_LIBS=OFF -DWITH_EXAMPLES=OFF -DUNIT_TESTING=OFF \
	> "$ARTIFACTS_DIR/cmocka-configure.log" 2>&1; then
	tail -n 40 "$ARTIFACTS_DIR/cmocka-configure.log" >&2
	die "cmocka configure failed; see $ARTIFACTS_DIR/cmocka-configure.log"
fi
if ! cmake --build "$CMOCKA_DIR/build" --parallel "$JOBS" > "$ARTIFACTS_DIR/cmocka-build.log" 2>&1; then
	tail -n 40 "$ARTIFACTS_DIR/cmocka-build.log" >&2
	die "cmocka build failed; see $ARTIFACTS_DIR/cmocka-build.log"
fi
if ! cmake --install "$CMOCKA_DIR/build" > "$ARTIFACTS_DIR/cmocka-install.log" 2>&1; then
	tail -n 40 "$ARTIFACTS_DIR/cmocka-install.log" >&2
	die "cmocka install failed; see $ARTIFACTS_DIR/cmocka-install.log"
fi

# Private pkg-config entry naming the candidate archive by absolute path so
# semicolon-lapack cannot pick up any other BLAS installation.
mkdir -p "$PC_DIR"
cat > "$PC_DIR/blis-under-test.pc" <<PC_EOF
prefix=$DIST_PATH
libdir=$DIST_PATH/lib/wasm32
includedir=$CANDIDATE_INC

Name: blis-under-test
Description: wasm32 libblis.a under test
Version: $blis_version
Libs: $CANDIDATE_LIB -lm
Cflags: -I$CANDIDATE_INC
PC_EOF

# Overlay for semicolon-lapack's emscripten-wasm.ini: use the resolved Node
# binary and restrict pkg-config search to our private directories.
OVERLAY_INI="$WORK_DIR/lapack-overlay.ini"
cat > "$OVERLAY_INI" <<INI_EOF
[binaries]
exe_wrapper = '$NODE_BIN'

[properties]
pkg_config_libdir = ['$PC_DIR', '$CMOCKA_PREFIX/lib/pkgconfig']

[built-in options]
pkg_config_path = []
INI_EOF

SEMI_BUILD="$SEMI_DIR/builddir"
log "configuring semicolon-lapack (-Dblas=blis-under-test)"
if ! "$MESON" setup "$SEMI_BUILD" "$SEMI_DIR" \
	--cross-file "$SEMI_DIR/emscripten-wasm.ini" \
	--cross-file "$OVERLAY_INI" \
	-Dblas=blis-under-test -Dtests=true -Dbenchmarks=false \
	-Dfabi_shim=true -DUSE_INT64=false --default-library=static \
	--wrap-mode=nofallback \
	> "$ARTIFACTS_DIR/meson-setup.log" 2>&1; then
	if [ -f "$SEMI_BUILD/meson-logs/meson-log.txt" ]; then
		cp "$SEMI_BUILD/meson-logs/meson-log.txt" "$ARTIFACTS_DIR/meson-log.txt"
	fi
	tail -n 40 "$ARTIFACTS_DIR/meson-setup.log" >&2
	die "meson setup failed; see $ARTIFACTS_DIR/meson-setup.log"
fi

"$MESON" introspect "$SEMI_BUILD" --tests > "$ARTIFACTS_DIR/lapack-tests.json"

log "building semicolon-lapack (-j$JOBS)"
if ! ninja -C "$SEMI_BUILD" -j "$JOBS" > "$ARTIFACTS_DIR/meson-build.log" 2>&1; then
	tail -n 40 "$ARTIFACTS_DIR/meson-build.log" >&2
	die "ninja build failed; see $ARTIFACTS_DIR/meson-build.log"
fi

log "running semicolon-lapack tests under $NODE_BIN (jobs=$TEST_JOBS, timeout-mult=$TIMEOUT_MULT)"
if ! "$MESON" test -C "$SEMI_BUILD" --no-rebuild \
	--print-errorlogs --num-processes "$TEST_JOBS" \
	--timeout-multiplier "$TIMEOUT_MULT" \
	> "$ARTIFACTS_DIR/meson-test.log" 2>&1; then
	tail -n 60 "$ARTIFACTS_DIR/meson-test.log" >&2
	die "meson test failed; see $ARTIFACTS_DIR/meson-test.log"
fi

# Validate TAP output directly: v0.01.5-pre smoke tests exit 0 without
# protocol: 'tap', so meson test alone would miss CMocka failures there.
python3 -B "$DIST_PATH/ci/wasm/check-lapack-results.py" \
	--testlog "$SEMI_BUILD/meson-logs/testlog.json" \
	--tests-json "$ARTIFACTS_DIR/lapack-tests.json" \
	2>&1 | tee "$ARTIFACTS_DIR/check-results.txt"

log "semicolon-lapack WASM tests passed; artifacts in $ARTIFACTS_DIR"
