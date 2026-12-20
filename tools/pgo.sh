#!/usr/bin/env bash
# Profile-guided release build of zenith.
#
#   tools/pgo.sh OUTPUT [cargo build arguments...]
#
# 1. builds an instrumented binary, 2. runs `zenith bench` (the embedded
# network, depth 9) to record which code is hot, 3. rebuilds with that
# profile and copies the result to OUTPUT. The search tree does not change:
# `bench` prints the same node count as a plain build, only faster.
#
# Needs llvm-profdata from `rustup component add llvm-tools`. RUSTFLAGS and
# ZENITH_NET are passed through; CARGO_TARGET_DIR (default target) gets a
# pgo/ subdirectory.
set -euo pipefail

out=${1:?usage: tools/pgo.sh OUTPUT [cargo build arguments...]}
shift
cargo=${CARGO:-cargo}
work=${CARGO_TARGET_DIR:-target}/pgo
exe=""
case "$(uname -s)" in MINGW* | MSYS* | CYGWIN*) exe=.exe ;; esac

sysroot=$(rustc --print sysroot)
profdata=$(ls "$sysroot"/lib/rustlib/*/bin/llvm-profdata"$exe" 2>/dev/null | head -n 1 || true)
if [ -z "$profdata" ]; then
    echo "llvm-profdata not found; install it with: rustup component add llvm-tools" >&2
    exit 2
fi

rm -rf "$work/profiles"
mkdir -p "$work/profiles"
# rustc needs absolute paths: dependencies compile in their own directories.
profiles=$(cd "$work/profiles" && (pwd -W 2>/dev/null || pwd))
flags=${RUSTFLAGS:-}

RUSTFLAGS="$flags -Cprofile-generate=$profiles" CARGO_TARGET_DIR="$work/generate" \
    "$cargo" build --release --locked --bin zenith "$@"
"$work/generate/release/zenith$exe" bench > /dev/null

"$profdata" merge -o "$profiles/merged.profdata" "$profiles"
RUSTFLAGS="$flags -Cprofile-use=$profiles/merged.profdata" CARGO_TARGET_DIR="$work/use" \
    "$cargo" build --release --locked --bin zenith "$@"
cp "$work/use/release/zenith$exe" "$out"
