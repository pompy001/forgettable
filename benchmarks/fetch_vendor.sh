#!/usr/bin/env bash
# Fetch third-party libraries under test at their pinned revisions.
# Vendored sources are gitignored — we run them, we don't redistribute them.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p vendor && cd vendor

fetch() {  # name url sha
  if [ -d "$1" ]; then echo "$1: present"; return; fi
  git clone --quiet "$2" "$1"
  git -C "$1" checkout --quiet "$3"
  echo "$1: cloned at $3"
}

fetch memory-decay-engine https://github.com/Emmimal/memory-decay-engine.git ebdef65
