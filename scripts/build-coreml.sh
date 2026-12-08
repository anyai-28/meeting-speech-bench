#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root="${1:-outputs/benchmark}"
assets="$root/stack-assets"
mkdir -p "$assets"

for spec in 'FluidAudio FluidInference/FluidAudio v0.18.5' 'Argmax argmaxinc/argmax-oss-swift v1.1.1'; do
    read -r directory repository version <<< "$spec"
    if [[ ! -s "$assets/$directory/Package.swift" ]]; then
        mkdir -p "$assets/$directory"
        curl -fL "https://api.github.com/repos/$repository/tarball/$version" -o "$assets/$directory.tar.gz"
        tar -xzf "$assets/$directory.tar.gz" -C "$assets/$directory" --strip-components 1
    fi
done

mkdir -p "$assets/fluid-run/Sources/"{CompareSortformer,CompareParakeet} "$assets/whisper-run/Sources/CompareWhisper"
ln -sfn "$PWD/scripts/coreml_sortformer.swift" "$assets/fluid-run/Sources/CompareSortformer/Compare.swift"
ln -sfn "$PWD/scripts/coreml_parakeet.swift" "$assets/fluid-run/Sources/CompareParakeet/Compare.swift"
ln -sfn "$PWD/scripts/coreml_whisper.swift" "$assets/whisper-run/Sources/CompareWhisper/Compare.swift"
ln -sfn "$PWD/scripts/metal_peak.swift" "$assets/fluid-run/Sources/CompareSortformer/MetalPeak.swift"
ln -sfn "$PWD/scripts/metal_peak.swift" "$assets/whisper-run/Sources/CompareWhisper/MetalPeak.swift"
cat > "$assets/fluid-run/Package.swift" <<'SWIFT'
// swift-tools-version: 6.2
import PackageDescription
let library: Target.Dependency = .product(name: "FluidAudio", package: "FluidAudio")
let package = Package(
    name: "CompareFluidAudio",
    platforms: [.macOS(.v14)],
    dependencies: [.package(path: "../FluidAudio", traits: ["Diarizer"])],
    targets: [
        .executableTarget(name: "CompareSortformer", dependencies: [library]),
        .executableTarget(name: "CompareParakeet", dependencies: [library]),
    ]
)
SWIFT
cat > "$assets/whisper-run/Package.swift" <<'SWIFT'
// swift-tools-version: 6.2
import PackageDescription
let package = Package(
    name: "CompareWhisperKit",
    platforms: [.macOS(.v14)],
    dependencies: [.package(path: "../Argmax")],
    targets: [.executableTarget(name: "CompareWhisper", dependencies: [
        .product(name: "WhisperKit", package: "Argmax")
    ])]
)
SWIFT
for target in fluid-run whisper-run; do
    swift build -c release --disable-keychain --disable-netrc --package-path "$assets/$target"
done

env -u HF_HUB_OFFLINE HF_HUB_DISABLE_TELEMETRY=1 .venv/bin/python - "$assets" <<'PY'
from pathlib import Path
import shutil
import sys

from huggingface_hub import snapshot_download

assets = Path(sys.argv[1])
specifications = (
    ("sortformer", "FluidInference/diar-streaming-sortformer-coreml",
     "ae9a27ab45dc0aa3abede7d2d6bad2b7a69aa6d1",
     ["v3/fp16/SortformerNvidiaHigh_v2.mlmodelc/*", "v3/fp16/Sortformer_v2.mlmodelc/*"], ""),
    ("parakeet", "FluidInference/parakeet-0.6b-ja-coreml", "2952296ff1da4a6d6a7aec545e226367db80c612",
     ["*.mlmodelc/*", "*.json"], ""),
    ("whisperkit", "argmaxinc/whisperkit-coreml", "0f63a7800b00dd0226abd051b906c246e1907482",
     ["openai_whisper-large-v3_turbo/*"], "openai_whisper-large-v3_turbo"),
    ("whisperkit-tokenizer", "openai/whisper-large-v3-turbo", "41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
     ["*.json", "*.txt", "*.model"], ""),
)
for name, repo, revision, patterns, variant in specifications:
    if shutil.disk_usage(assets).free < 14 * 2**30:
        raise OSError("モデル取得後の空きを10 GiB残せるだけの容量が必要")
    checkpoint = Path(snapshot_download(repo, revision=revision, allow_patterns=patterns, max_workers=4))
    filename = f"{name}-cache-path.txt" if name != "whisperkit-tokenizer" else "whisperkit-tokenizer-path.txt"
    (assets / filename).write_text(str(checkpoint / variant))
PY
mkdir -p "$assets/parakeet-local"
ln -sfn "$(cat "$assets/parakeet-cache-path.txt")" "$assets/parakeet-local/parakeet-ja"
