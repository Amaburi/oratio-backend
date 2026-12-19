#!/bin/sh
set -eu
cd "$(dirname "$0")"
: "${H1_CHECKPOINT:=$HOME/Documents/TA/data_training/inesco_HuBERT/H1_42.pt}"
export H1_CHECKPOINT
if ! test -s "$H1_CHECKPOINT"; then
  echo "Checkpoint tidak ditemukan atau kosong: $H1_CHECKPOINT" >&2
  exit 1
fi
if test -x .venv/bin/python; then
  PATH="$PWD/.venv/bin:$PATH"
  export PATH
fi
exec sh run.sh
