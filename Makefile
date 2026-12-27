# Build entry point for make-based testers such as OpenBench:
#
#     make EXE=Zenith-1a2b3c4d [EVALFILE=/abs/path/net.znnue] [PGO=0] [NATIVE=0]
#
# EVALFILE becomes the embedded default network (build.rs reads ZENITH_NET).
# Without it the network named in networks/default-net.txt is embedded when
# that file exists, otherwise the binary plays with the classical evaluation.
# The binary is written to $(EXE), with .exe added on Windows.
#
# Speed options; neither changes the search tree (`bench` nodes are equal):
# - NATIVE=1 (default) compiles for this machine's CPU. A tester builds on
#   each worker, so that is safe there; use NATIVE=0 for a binary that must
#   run on other computers.
# - PGO=auto (default) builds through tools/pgo.sh when rustup's llvm-tools
#   are installed (`rustup component add llvm-tools`) and falls back to a
#   plain build otherwise. PGO=1 requires it, PGO=0 skips it.

EXE ?= zenith
CARGO ?= cargo
PGO ?= auto
NATIVE ?= 1

ifeq ($(OS),Windows_NT)
SUFFIX := .exe
endif
OUT := $(patsubst %.exe,%,$(EXE))$(SUFFIX)
TARGET_DIR := $(or $(CARGO_TARGET_DIR),target)

ifneq ($(strip $(EVALFILE)),)
export ZENITH_NET := $(EVALFILE)
endif
ifeq ($(NATIVE),1)
export RUSTFLAGS := $(strip $(RUSTFLAGS) -Ctarget-cpu=native)
endif
export CARGO

PLAIN = $(CARGO) build --release --locked --bin zenith && cp $(TARGET_DIR)/release/zenith$(SUFFIX) $(OUT)

.PHONY: all clean

all:
ifeq ($(PGO),0)
	$(PLAIN)
else ifeq ($(PGO),1)
	bash tools/pgo.sh $(OUT)
else
	bash tools/pgo.sh $(OUT) || { echo "PGO build failed; plain build instead"; $(PLAIN); }
endif

clean:
	$(CARGO) clean
