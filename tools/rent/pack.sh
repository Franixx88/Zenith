#!/usr/bin/env bash
# Pack everything a rented box needs into target/rent/zenith-rent.tar.gz:
# the committed tree (git archive HEAD), the working copy of tools/rent and
# tools/engine_test.py, the candidate patches in target/rent/patches and the
# v1 network (networks/*.znnue are not tracked by git). Nothing is pushed.
#   bash tools/rent/pack.sh
#   scp target/rent/zenith-rent.tar.gz box:   then on the box:
#   mkdir zenith && tar -xzf zenith-rent.tar.gz -C zenith && bash zenith/tools/rent/setup.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
NET=networks/zenith-v1-1c7c79756c6e.znnue
stage=target/rent/stage
rm -rf "$stage"; mkdir -p "$stage"
git archive HEAD | tar -x -C "$stage"
mkdir -p "$stage/tools/rent" "$stage/target/rent/patches" "$stage/networks"
cp tools/rent/*.py tools/rent/*.sh tools/rent/*.json "$stage/tools/rent/"
cp tools/engine_test.py "$stage/tools/"
cp target/rent/patches/*.patch "$stage/target/rent/patches/"
cp "$NET" "$stage/networks/"
tar -czf target/rent/zenith-rent.tar.gz -C "$stage" .
rm -rf "$stage"
echo "HEAD $(git rev-parse --short HEAD), patches: $(ls target/rent/patches | tr '\n' ' ')"
ls -l target/rent/zenith-rent.tar.gz
