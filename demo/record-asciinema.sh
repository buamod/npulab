#!/usr/bin/env bash
# Alternative demo recording for systems without VHS.
# Install asciinema: brew install asciinema   (or pipx install asciinema)
# Record:  asciinema rec npulab-demo.cast --overwrite -c "bash demo/record-asciinema.sh"
# Convert to GIF: agg npulab-demo.cast assets/npulab-demo.gif
set -euo pipefail

if ! command -v npulab >/dev/null 2>&1; then
    echo "npulab not found on PATH. Install it first:" >&2
    echo "  curl -fsSL https://raw.githubusercontent.com/buamod/npulab/main/install.sh | sh" >&2
    exit 1
fi

IMAGE="${NPULAB_DEMO_IMAGE:-}"
if [ -z "$IMAGE" ]; then
    for candidate in "$HOME/Downloads/IMG_5636.JPG" "$PWD/assets/npu-lab-icon.png"; do
        if [ -f "$candidate" ]; then
            IMAGE="$candidate"
            break
        fi
    done
fi

step() {
    printf '\n\033[36m$ %s\033[0m\n' "$*"
    sleep 0.4
}

step "npulab --version"
npulab --version
sleep 1

clear
step "npulab system"
npulab system
sleep 2.5

clear
if [ -n "$IMAGE" ]; then
    step "npulab run fastvit-t8-coreml --input $IMAGE"
    npulab run fastvit-t8-coreml --input "$IMAGE" || true
    sleep 3
fi

clear
step "npulab bench-npu fastvit-t8-coreml --auto-path"
npulab bench-npu fastvit-t8-coreml --auto-path
sleep 5

clear
step "npulab stack --profile cyber"
npulab stack --profile cyber
sleep 4

clear
step "npulab search \"whisper\" --npu"
npulab search "whisper" --npu -n 5
sleep 3

clear
step "npulab  # interactive TUI — press x, f, c, w, S"
npulab
