#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 3 ]]; then
    echo "usage: $0 ROOT MODE MODEL [ARGS...]" >&2
    exit 2
fi

cd "$(dirname "$0")/.."
export PATH="/opt/homebrew/bin:$PATH"
export PYTORCH_ENABLE_MPS_FALLBACK=1
case "$3" in
    whisper) python=.venv/bin/python; device=metal ;;
    cohere|cohere-nano) python=envs/cohere/bin/python; device=metal ;;
    qwen06|qwen17) python=envs/qwen_asr/bin/python; device=mps ;;
    kotoba) python=.venv/bin/python; device=mps ;;
    pyannote31) python=envs/pyannote3/bin/python; device=cpu ;;
    parakeet|reazon|sortformer|nemotron-asr) python=envs/nemo/bin/python; device=cpu ;;
    nemotron-diar) python=envs/nemotron/bin/python; device=cpu ;;
    *) python=.venv/bin/python; device=cpu ;;
esac
exec "$python" -u -m bench.run_benchmark --device "$device" "$@"
