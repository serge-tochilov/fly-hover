#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
dest=build/solid
mkdir -p "$dest/web" "$dest/data"
cp ./*.go go.mod NOTICE.txt data/solid/* "$dest/"
cp data/recording.json "$dest/data/"
cp web/shell.html web/style.css "$dest/web/"
for source in diagnostics/vacuum/*test.go.in diagnostics/air/held_test.go.in diagnostics/ringdown/release_test.go.in diagnostics/flow3d/*test.go.in; do
    target=${source##*/}
    cp "$source" "$dest/${target%.in}"
done
(cd "$dest" && go test -c -o solid.test)
