#!/usr/bin/env bash
# Convert Romanized Nepali to Devanagari via the local daemon (server.py).
#
# Modes
#   macos_shortcut.sh               (default) copy the current selection with Cmd+C,
#                                   convert it, paste the result over the selection,
#                                   then restore your previous clipboard.
#                                   Use from Raycast / Karabiner / Shortcuts / skhd.
#   macos_shortcut.sh --stdin       read stdin, write Devanagari to stdout.
#                                   Use from an Automator Quick Action with
#                                   "Output replaces selected text".
#   macos_shortcut.sh --clipboard   convert the clipboard contents in place (no keystrokes).
#
# Environment
#   NEPALI_TRANSLIT_URL      daemon URL           (default http://127.0.0.1:8765)
#   NEPALI_SOCKET            Unix socket path; if set, used instead of the URL
#   NEPALI_AUTOSTART=0       don't start server.py automatically when it is down
#   NEPALI_KEEP_RESULT=1     leave the Devanagari on the clipboard after pasting
#
# Raycast Script Command metadata:
# @raycast.schemaVersion 1
# @raycast.title Nepali: Roman to Devanagari
# @raycast.mode silent
# @raycast.packageName Nepali Transliteration
# @raycast.icon 🔤
# @raycast.description Replace the selected Romanized Nepali with Devanagari.

set -uo pipefail

# Automator, Karabiner and launchd start us with a bare environment: without a UTF-8
# locale pbcopy/pbpaste mangle Devanagari.
export LANG="${LANG:-en_US.UTF-8}"
export LC_ALL="${LC_ALL:-en_US.UTF-8}"
export PATH="/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:${PATH:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
URL="${NEPALI_TRANSLIT_URL:-http://127.0.0.1:8765}"
SOCKET="${NEPALI_SOCKET:-}"
AUTOSTART="${NEPALI_AUTOSTART:-1}"
LOG_FILE="${TMPDIR:-/tmp}/nepali-translit-daemon.log"

curl_daemon() {
  # curl_daemon <path> [extra curl args...]
  local path="$1"; shift
  if [[ -n "$SOCKET" ]]; then
    curl -sS --fail --unix-socket "$SOCKET" "$@" "http://localhost${path}"
  else
    curl -sS --fail "$@" "${URL}${path}"
  fi
}

notify() {
  local msg="${1//\\/\\\\}"
  msg="${msg//\"/\\\"}"
  osascript -e "display notification \"${msg}\" with title \"Nepali transliteration\"" >/dev/null 2>&1 || true
}

daemon_up() {
  curl_daemon /health --max-time 1 2>/dev/null | grep -q '"ok"'
}

ensure_daemon() {
  daemon_up && return 0
  if [[ "$AUTOSTART" != "1" ]]; then
    notify "Daemon is not running. Start it with: python server.py"
    return 1
  fi
  local py="$SCRIPT_DIR/.venv/bin/python"
  [[ -x "$py" ]] || py="python3"
  local args=()
  [[ -n "$SOCKET" ]] && args=(--uds "$SOCKET")
  (cd "$SCRIPT_DIR" && nohup "$py" server.py ${args[@]+"${args[@]}"} >>"$LOG_FILE" 2>&1 &)
  notify "Starting the transliteration daemon..."
  for _ in $(seq 1 120); do          # up to ~30 s for the first model load
    sleep 0.25
    daemon_up && return 0
  done
  notify "Daemon failed to start; see $LOG_FILE"
  return 1
}

transliterate() {
  # stdin -> stdout
  curl_daemon /transliterate/plain --max-time 15 \
    -H 'Content-Type: text/plain; charset=utf-8' --data-binary @-
}

mode="${1:---selection}"

case "$mode" in
  --stdin)
    input="$(cat)"
    [[ -z "${input//[[:space:]]/}" ]] && { printf '%s' "$input"; exit 0; }
    if ensure_daemon && out="$(printf '%s' "$input" | transliterate)"; then
      printf '%s' "$out"
    else
      printf '%s' "$input"   # never destroy the user's text on failure
      exit 1
    fi
    ;;

  --clipboard)
    input="$(pbpaste)"
    [[ -z "${input//[[:space:]]/}" ]] && { notify "Clipboard is empty"; exit 1; }
    ensure_daemon || exit 1
    if out="$(printf '%s' "$input" | transliterate)"; then
      printf '%s' "$out" | pbcopy
      notify "$out"
    else
      notify "Conversion failed"
      exit 1
    fi
    ;;

  --selection)
    ensure_daemon || exit 1
    saved="$(pbpaste 2>/dev/null || true)"
    # Clear the clipboard so we can tell whether Cmd+C actually copied something.
    printf '' | pbcopy
    osascript -e 'tell application "System Events" to keystroke "c" using command down' >/dev/null 2>&1
    input=""
    for _ in $(seq 1 20); do         # wait up to ~0.5 s for the copy to land
      sleep 0.025
      input="$(pbpaste)"
      [[ -n "$input" ]] && break
    done
    if [[ -z "${input//[[:space:]]/}" ]]; then
      printf '%s' "$saved" | pbcopy
      notify "No text selected"
      exit 1
    fi
    if ! out="$(printf '%s' "$input" | transliterate)"; then
      printf '%s' "$saved" | pbcopy
      notify "Conversion failed"
      exit 1
    fi
    printf '%s' "$out" | pbcopy
    osascript -e 'tell application "System Events" to keystroke "v" using command down' >/dev/null 2>&1
    if [[ "${NEPALI_KEEP_RESULT:-0}" != "1" ]]; then
      sleep 0.3                      # let the target app read the clipboard first
      printf '%s' "$saved" | pbcopy
    fi
    ;;

  -h|--help)
    sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
    ;;

  *)
    echo "usage: $0 [--selection|--stdin|--clipboard]" >&2
    exit 2
    ;;
esac
