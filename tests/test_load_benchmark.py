from pathlib import Path

from bench.load_benchmark import apple_asset_paths


def test_apple_asset_size_excludes_unrelated_files_and_deduplicates_model_assets():
    asset = "/System/Library/AssetsV2/com_apple_MobileAsset_UAF_Speech_AutomaticSpeechRecognition/purpose_auto/demo.asset"
    output = "\n".join([
        f"n{asset}/.AssetData/decoder.mlmodelc/file",
        f"n{asset}/.AssetData/encoder.mlmodelc/file",
        f"n{asset}/Info.plist",
        "n/private/var/example.asset/.AssetData/other",
    ])
    assert apple_asset_paths(output) == [Path(asset) / ".AssetData"]
