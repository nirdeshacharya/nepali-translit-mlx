#!/usr/bin/env bash
# Share the local transliteration server over HTTPS with a free Cloudflare quick tunnel
# (no Cloudflare account needed). Your Mac does the work; the tunnel only forwards requests.
#
#   ./tunnel.sh            # start (and the server too, if it is not running) and print your link
#   ./tunnel.sh --new-key  # replace the access key (old links stop working)
#
# Remote requests need the access key stored in .nepali_token. The printed link carries the key
# after "#", which browsers never send to a server; the web page saves it on your phone.
# Quick-tunnel URLs change every time this script starts. Stop with Ctrl-C.
set -euo pipefail
cd "$(dirname "$0")"

PORT="${NEPALI_PORT:-8765}"
LOCAL="http://127.0.0.1:$PORT"
TOKEN_FILE=".nepali_token"
PY=".venv/bin/python"
[[ -x "$PY" ]] || PY="python3"

if ! command -v cloudflared >/dev/null 2>&1; then
  echo "error: cloudflared is not installed. Install it with: brew install cloudflared" >&2
  exit 1
fi

if [[ "${1:-}" == "--new-key" ]]; then
  rm -f "$TOKEN_FILE"
fi
if [[ ! -s "$TOKEN_FILE" ]]; then
  ( umask 077; openssl rand -hex 16 > "$TOKEN_FILE" )
  echo "==> Created a new access key in $TOKEN_FILE"
fi
TOKEN="$(tr -d '[:space:]' < "$TOKEN_FILE")"

started_server=""
cleanup() {
  [[ -n "${cf_pid:-}" ]] && kill "$cf_pid" 2>/dev/null || true
  if [[ -n "$started_server" ]]; then
    echo "==> Stopping the server this script started"
    kill "$started_server" 2>/dev/null || true
  fi
  rm -f "${cf_log:-}"
}
trap cleanup EXIT INT TERM

health="$(curl -s --max-time 2 "$LOCAL/health" || true)"
if [[ -z "$health" ]]; then
  echo "==> Starting the server (log: server.log)"
  nohup "$PY" server.py --port "$PORT" > server.log 2>&1 &
  started_server=$!
  for _ in $(seq 1 60); do
    health="$(curl -s --max-time 1 "$LOCAL/health" || true)"
    [[ "$health" == *'"ok"'* ]] && break
    if ! kill -0 "$started_server" 2>/dev/null; then
      echo "error: the server exited. Last lines of server.log:" >&2
      tail -5 server.log >&2
      exit 1
    fi
    sleep 0.5
  done
  [[ "$health" == *'"ok"'* ]] || { echo "error: server did not become ready in 30 s" >&2; exit 1; }
elif [[ "$health" != *'"remote_key":true'* ]]; then
  echo "error: a server is already running on port $PORT without the access key." >&2
  echo "Stop it (Ctrl-C in its terminal), then run ./tunnel.sh again; it starts the server for you." >&2
  exit 1
fi

echo "==> Opening Cloudflare quick tunnel"
cf_log="$(mktemp -t nepali-tunnel)"
cloudflared tunnel --no-autoupdate --url "$LOCAL" > "$cf_log" 2>&1 &
cf_pid=$!

url=""
for _ in $(seq 1 60); do
  url="$(grep -Eo 'https://[a-z0-9-]+\.trycloudflare\.com' "$cf_log" | head -1 || true)"
  [[ -n "$url" ]] && break
  if ! kill -0 "$cf_pid" 2>/dev/null; then
    echo "error: cloudflared exited:" >&2
    tail -5 "$cf_log" >&2
    exit 1
  fi
  sleep 0.5
done
[[ -n "$url" ]] || { echo "error: no tunnel URL after 30 s:" >&2; tail -5 "$cf_log" >&2; exit 1; }

# A new hostname takes a few seconds to appear in DNS. Ask a public resolver instead of
# fetching the URL: an early lookup through the Mac's resolver caches "not found" for minutes.
host="${url#https://}"
for _ in $(seq 1 30); do
  [[ -n "$(dig +short "$host" @1.1.1.1 2>/dev/null | head -1)" ]] && break
  sleep 1
done
sleep 2

cat <<EOF

  Open this on your phone (it saves the key, then bookmark or "Add to Home Screen"):

    $url/#key=$TOKEN

  From scripts or other computers:

    curl -s -X POST $url/transliterate/plain -H "X-Api-Key: $TOKEN" --data-binary "k cha?"

  Keep this terminal open. The link changes every time you restart ./tunnel.sh.
  Anyone with the key can use it: ./tunnel.sh --new-key replaces it.
  Press Ctrl-C to stop.

EOF

wait "$cf_pid"
