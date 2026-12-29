#!/usr/bin/env bash
# Puts this folder on Hugging Face as a Space (a free, static page).
#
#   ./space/publish.sh
#
# The first run signs you in, in your own browser, and creates <your username>/model-terrarium.
# Every later run updates it.
set -euo pipefail
cd "$(dirname "$0")"
hf() {
  if command -v uvx >/dev/null; then uvx --quiet --python 3.11 --from 'huggingface_hub>=2.8,<3' hf "$@"
  else [ -x ~/.cache/hf-cli/bin/hf ] || { python3 -m venv ~/.cache/hf-cli && ~/.cache/hf-cli/bin/pip -q install 'huggingface_hub>=2.8,<3'; }; ~/.cache/hf-cli/bin/hf "$@"; fi
}
export HF_HUB_DISABLE_TELEMETRY=1
echo "Checking the Hugging Face sign-in (the first time, this also downloads their tool)..."
if ! hf auth whoami >/dev/null 2>&1; then
  echo "Not signed in yet. Choose the browser, open the address it prints, and enter the code."
  hf auth login
fi
ME=$(hf auth whoami --quiet | tail -1 | tr -d '[:space:]')
[ -n "$ME" ] || { echo "Could not read your username. Try again."; exit 1; }
SPACE="$ME/model-terrarium"
echo "Publishing to $SPACE ..."
hf repos create "$SPACE" --type space --sdk static --public --exist-ok --quiet >/dev/null
hf upload "$SPACE" . . --type space --exclude build_data.py --exclude publish.sh --exclude '*.DS_Store' --commit-message "model-terrarium demo ($(git rev-parse --short HEAD))" --quiet >/dev/null
HOST="https://$(echo "$SPACE" | tr '/_.' '---' | tr '[:upper:]' '[:lower:]').static.hf.space"
for _ in 1 2 3 4 5 6 7 8 9 10 11 12; do
  if curl -fsSL "$HOST/index.html" 2>/dev/null | grep -q "GPT-2"; then echo "LIVE: https://huggingface.co/spaces/$SPACE"; exit 0; fi
  sleep 5
done
echo "Uploaded. Hugging Face is still building the page. Look at https://huggingface.co/spaces/$SPACE in a minute."
