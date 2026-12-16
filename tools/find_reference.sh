#!/bin/bash
# Find a llama.cpp-compatible reference engine on this Mac (used only as a black box to produce
# reference numbers and token ids; none of its code is in the engine). Prints two lines:
#   server <path or empty>
#   perplexity <path or empty>
# REF_BIN_DIR overrides the search. Original script.
set -u
find_bin() {
  local name=$1 p=""
  if [ -n "${REF_BIN_DIR:-}" ] && [ -x "$REF_BIN_DIR/$name" ]; then echo "$REF_BIN_DIR/$name"; return; fi
  p=$(command -v "$name" 2>/dev/null) && [ -n "$p" ] && { echo "$p"; return; }
  for d in /opt/homebrew/bin /usr/local/bin "$HOME/llama.cpp/build/bin" "$HOME/LLMinference" "$HOME/MoEShift" "$HOME/moeshift" \
           "$HOME/Developer" "$HOME/Projects" "$HOME/src" "$HOME/code" "$HOME/Desktop" "$HOME/Downloads"; do
    [ -d "$d" ] || continue
    p=$(perl -e 'alarm 60; exec @ARGV' find "$d" -maxdepth 6 -type f -name "$name" -perm -u+x -not -path "*/Library/*" -not -path "*/.Trash/*" 2>/dev/null | head -1)
    [ -n "$p" ] && { echo "$p"; return; }
  done
  echo ""
}
if [ "${REF_ALL:-0}" = 1 ]; then
  # every llama-server found (several builds may be installed; an older one may not know this model)
  { command -v llama-server 2>/dev/null
    for d in /opt/homebrew/bin /usr/local/bin "$HOME/llama.cpp" "$HOME/LLMinference" "$HOME/MoEShift" "$HOME/moeshift" \
             "$HOME/Developer" "$HOME/Projects" "$HOME/src" "$HOME/code" "$HOME/Desktop" "$HOME/Downloads"; do
      [ -d "$d" ] || continue
      perl -e 'alarm 60; exec @ARGV' find "$d" -maxdepth 7 -type f -name llama-server -perm -u+x -not -path "*/Library/*" -not -path "*/.Trash/*" 2>/dev/null
    done; } | awk '!seen[$0]++' | head -6 | while read -r p; do [ -n "$p" ] && echo "server $p"; done
else
echo "server $(find_bin llama-server)"
fi
echo "perplexity $(find_bin llama-perplexity)"
