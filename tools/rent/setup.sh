#!/usr/bin/env bash
# Prepare a fresh Ubuntu/Debian x86-64 box for Zenith matches. Run from the
# unpacked archive made by tools/rent/pack.sh:  bash tools/rent/setup.sh
# Installs build tools, the pinned Rust toolchain, Fastchess and python-chess,
# then builds target/rent/bins/<name> for the base tree and every patch in
# target/rent/patches. The base build must reproduce the committed bench.
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$PWD
SUDO=$([ "$(id -u)" = 0 ] || echo sudo)
FASTCHESS_TAG=v1.8.2-alpha
BASE_BENCH8=519497

$SUDO apt-get update -qq
$SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential git curl python3-venv patch >/dev/null

if ! command -v cargo >/dev/null; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none
fi
source "$HOME/.cargo/env"
rustup show active-toolchain >/dev/null  # installs the channel from rust-toolchain.toml

if [ ! -x target/fastchess/fastchess ]; then
  rm -rf target/fastchess-src
  git clone -q --depth 1 --branch "$FASTCHESS_TAG" https://github.com/Disservin/fastchess target/fastchess-src
  make -s -C target/fastchess-src -j"$(nproc)"
  mkdir -p target/fastchess
  cp target/fastchess-src/fastchess target/fastchess/fastchess
fi

if [ ! -x .venv/bin/python ]; then python3 -m venv .venv; fi
.venv/bin/pip install -q -r tools/requirements-engine-test.txt

bins=target/rent/bins; mkdir -p "$bins"
build() { # name dir
  (cd "$2" && CARGO_TARGET_DIR="$ROOT/target/rent/cargo" cargo build -q --release --locked --bin zenith)
  cp target/rent/cargo/release/zenith "$bins/$1"
  echo "$1: bench 8 nodes $("$bins/$1" bench 8 | sed -n 's/^total nodes=\([0-9]*\).*/\1/p')"
}
build base "$ROOT"
got=$("$bins/base" bench 8 | sed -n 's/^total nodes=\([0-9]*\).*/\1/p')
if [ "$got" != "$BASE_BENCH8" ]; then
  echo "base bench 8 gives $got nodes, expected $BASE_BENCH8: wrong tree, stopping" >&2
  exit 1
fi
for patch in target/rent/patches/*.patch; do
  name=$(basename "$patch" .patch); tree=target/rent/trees/$name
  rm -rf "$tree"; mkdir -p "$tree"
  cp -r Cargo.toml Cargo.lock rust-toolchain.toml src "$tree/"
  mkdir -p "$tree/data"; cp data/openings.txt "$tree/data/"  # include_str! in src/openings.rs
  patch -s -p1 -d "$tree" < "$patch"
  build "$name" "$tree"
done
echo "logical CPUs: $(nproc); physical cores: $(lscpu -p=core,socket | grep -v '^#' | sort -u | wc -l)"
echo "next: .venv/bin/python tools/rent/sprt_queue.py tools/rent/jobs.json --cores <physical cores - 1>"
