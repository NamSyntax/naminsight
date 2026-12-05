#!/usr/bin/env bash
# Run a real, private OpenAI-compatible server with TLS on an isolated runner.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
dir=$(mktemp -d)
pid=
cleanup() {
  if [[ -n "$pid" ]]; then
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  fi
  rm -r -- "$dir"
}
trap cleanup EXIT
model="$dir/model.gguf"
server="$dir/server.tar.gz"
if [[ -n "${NAMINSIGHT_TEST_GGUF:-}" ]]; then
  model="$NAMINSIGHT_TEST_GGUF"
else
  curl --fail --location --silent --show-error --retry 3 \
    'https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/a06e946bb6b655725eafa393f4a9745d460374c9/Qwen3-4B-Instruct-2507-Q4_K_M.gguf' \
    -o "$model"
fi
if [[ -n "${NAMINSIGHT_TEST_SERVER_ARCHIVE:-}" ]]; then
  server="$NAMINSIGHT_TEST_SERVER_ARCHIVE"
else
  curl --fail --location --silent --show-error --retry 3 \
    'https://github.com/ggml-org/llama.cpp/releases/download/b13733/llama-b13733-bin-ubuntu-x64.tar.gz' \
    -o "$server"
fi
echo "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597  $model" | sha256sum --check
echo "c802158d8e14a35c5ea9283627ffef40bcbcb52e5bb67a0584050f3eaa81877e  $server" | sha256sum --check
mkdir "$dir/bin"
tar -xzf "$server" -C "$dir/bin" --strip-components=1
openssl rand -hex 32 > "$dir/token"
openssl req -new -newkey rsa:2048 -nodes -x509 -days 1 -subj /CN=localhost \
  -addext subjectAltName=IP:127.0.0.1 -keyout "$dir/key" -out "$dir/cert" 2>/dev/null
port=$(.venv/bin/python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
url="https://127.0.0.1:$port"
LD_LIBRARY_PATH="$dir/bin" "$dir/bin/llama-server" --host 127.0.0.1 --port "$port" \
  --model "$model" --alias qwen-ci --threads 2 --parallel 1 --ctx-size 4096 \
  --api-key-file "$dir/token" --ssl-key-file "$dir/key" --ssl-cert-file "$dir/cert" \
  > "$dir/server.log" 2>&1 &
pid=$!
ready=false
for _ in $(seq 1 120); do
  kill -0 "$pid" 2>/dev/null || break
  if curl -fs --max-time 3 --cacert "$dir/cert" "$url/health" >/dev/null; then
    ready=true
    break
  fi
  sleep 1
done
if ! "$ready"; then
  echo "The isolated TLS inference server did not start." >&2
  exit 1
fi
export NAMINSIGHT_MODE=cloud NAMINSIGHT_MODEL=qwen-ci NAMINSIGHT_BASE_URL="$url/v1"
export NAMINSIGHT_API_KEY_FILE="$dir/token" NAMINSIGHT_MODEL_CA_FILE="$dir/cert"
unset NAMINSIGHT_API_KEY NAMINSIGHT_DSN NAMINSIGHT_DSN_FILE
.venv/bin/python -m evals.https_smoke
