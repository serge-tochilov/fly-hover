#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
mkdir -p build
tmp=$(mktemp -d build/replay-download.XXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
asset=fly-hover-replay.tar.gz
curl --fail --location --silent --show-error --retry 3 \
  "https://github.com/serge-tochilov/fly-hover/releases/download/v0.1.0/$asset" -o "$tmp/$asset"
cp data/replay.sha256 "$tmp/"
if command -v sha256sum >/dev/null; then
    (cd "$tmp" && sha256sum -c replay.sha256)
else
    (cd "$tmp" && shasum -a 256 -c replay.sha256)
fi
mkdir -p build/replay
tar -xzf "$tmp/$asset" -C build/replay
