#!/bin/sh
set -eu
cd "$(dirname "$0")"
python -m pip install -r requirements-dialogue.txt
python -c 'from faster_whisper import WhisperModel; WhisperModel("small",device="cpu",compute_type="int8")'
if ! command -v ollama >/dev/null; then
  echo "Pasang Ollama dari https://ollama.com/download lalu buka aplikasinya dan jalankan ollama pull qwen2.5:3b"
  exit 1
fi
ollama pull qwen2.5:3b
