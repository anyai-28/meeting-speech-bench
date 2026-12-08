#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="/opt/homebrew/bin:$PATH"
export PYTORCH_ENABLE_MPS_FALLBACK=1
case "${2:?モデル名が必要です}" in
    cohere|cohere-nano) python=envs/cohere/bin/python ;;
    qwen06|qwen17) python=envs/qwen_asr/bin/python ;;
    pyannote31) python=envs/pyannote3/bin/python ;;
    sherpa-a|sherpa-b) python=envs/sherpa/bin/python ;;
    nemotron-diar) python=envs/nemotron/bin/python ;;
    parakeet|reazon|nemotron-asr|sortformer)
        python=envs/nemo/bin/python ;;
    *) python=.venv/bin/python ;;
esac
exec "$python" -u -m bench.load_benchmark "$@"
