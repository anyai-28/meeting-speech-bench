# 第三者のモデル・データ・ライブラリ

以下は、合成、推論、採点、作図に使った主な直接依存と、それぞれの配布元です。重み、音声、実行ライブラリは各配布元の条件に従って取得してください。実行環境の依存バージョンは [uv.lock](uv.lock)、モデルのリビジョンと個別環境の設定は[フィージビリティ報告](docs/feasibility-report.md#使用したモデルソフトウェアの版とライセンス)と[本計測報告](docs/benchmark-report.md#再現手順)にあります。

## CC BY 4.0の帰属表示

以下の重みと評価データは [Creative Commons 表示 4.0 国際（CC BY 4.0）](https://creativecommons.org/licenses/by/4.0/deed.ja)です。

| 名称 | 作者・配布元 | この実験での利用 |
| --- | --- | --- |
| FLEURS（Few-shot Learning Evaluation of Universal Representations of Speech） | Google Research、Conneauほか。[データセット](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd)、[論文](https://arxiv.org/abs/2205.12446) | 日本語のtestから100発話を抽出して評価。転記の正規化は採点時に実施 |
| pyannote Speaker Diarization Community-1 | pyannoteAI・pyannote.audio開発者。[配布カード](https://huggingface.co/pyannote/speaker-diarization-community-1/tree/3533c8cf8e369892e6b79ff1bf80f7b0286a54ee) | 話者分離 |
| WeSpeaker VoxCeleb ResNet34-LM | WeSpeaker開発者。pyannoteによる配布。[配布カード](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM/tree/837717ddb9ff5507820346191109dc79c958d614) | 合成した参照音声の話者埋め込み |
| Parakeet TDT CTC 0.6B Japanese | NVIDIA。[配布カード](https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja/tree/44edb27eea9317daf89333e75eb830db4b1cc298) | 音声認識 |
| Streaming Sortformer 4spk v2 | NVIDIA。[配布カード](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2/tree/84edd514b8ef68004c10086918cd62f2148cbd59) | 話者分離 |
| Sortformer v2（Core ML） | NVIDIAの重み、FluidInferenceによる変換。fp16のv2を使用。[変換版](https://huggingface.co/FluidInference/diar-streaming-sortformer-coreml/tree/ae9a27ab45dc0aa3abede7d2d6bad2b7a69aa6d1) | 話者分離 |
| Parakeet TDT CTC 0.6B Japanese（Core ML） | NVIDIAの重み、FluidInferenceによる変換。[変換版](https://huggingface.co/FluidInference/parakeet-0.6b-ja-coreml/tree/2952296ff1da4a6d6a7aec545e226367db80c612) | 音声認識 |

## その他のモデル

| 名称 | ライセンス | 作者・配布元 |
| --- | --- | --- |
| VoxCPM2 | Apache-2.0 | OpenBMB。第3版では日本語の声の設計と発話の合成に使用。[重みとモデルカード](https://huggingface.co/openbmb/VoxCPM2/tree/7936080b41163874f38610f46f438e2c0757f9fd)、[ライセンス原文](https://github.com/OpenBMB/VoxCPM/blob/main/LICENSE) |
| Qwen3-TTS 1.7B VoiceDesign、1.7B Base、Tokenizer 12Hz | Apache-2.0 | Qwen Team。[VoiceDesign](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign)、[Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base)、[Tokenizer](https://huggingface.co/Qwen/Qwen3-TTS-Tokenizer-12Hz) |
| Irodori-TTS v4.1-Small、Semantic-DACVAE-Japanese-32dim | MIT | Aratako。[Irodori-TTS](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small)、[Semantic-DACVAE](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim) |
| ModernBERT-Ja-310Mのトークナイザ | MIT | SB Intuitions。[配布元のライセンス](https://huggingface.co/sbintuitions/modernbert-ja-310m/blob/77675fc96a7e445e982e2ba90246b816efc74ec6/LICENSE) |
| Whisper large-v3-turbo | MIT | OpenAI。MLX変換版はclementrahulaが配布。[オリジナル](https://huggingface.co/openai/whisper-large-v3-turbo)、[MLX変換版](https://huggingface.co/clementrahula/whisper-large-v3-turbo-mlx/tree/31f946e8ad85fd44da5e504a1c29852f59e09b45) |
| Cohere Transcribe 2（2B） | Apache-2.0 | Cohere Labs。公式の重みをMLXで使用。[モデルカード](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/blob/48365bd792a8542f8a833ee468c261106a9dc80d/README.md) |
| Cohere Transcribe 2 Nano（450M） | Apache-2.0 | Cohere Labs。公式の重みをMLXで使用。[モデルカード](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/blob/5c711e69110b7a9759876fe2e1ad4d831ab7bdc8/README.md) |
| Whisper large-v3-turbo（Core ML） | MIT | OpenAIの重み、Argmaxによる変換。非圧縮版を使用。[変換版](https://huggingface.co/argmaxinc/whisperkit-coreml/tree/0f63a7800b00dd0226abd051b906c246e1907482/openai_whisper-large-v3_turbo) |
| Kotoba Whisper v2.2 | Apache-2.0 | Kotoba Technologies。[配布カード](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.2/tree/9d33482a0eb9b57f1ad80708e8ac5538246d8355) |
| Qwen3-ASR 0.6B、1.7B | Apache-2.0 | Qwen Team。[0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B)、[1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) |
| ReazonSpeech NeMo v2 | Apache-2.0 | Reazon Human Interaction Lab。[配布カード](https://huggingface.co/reazon-research/reazonspeech-nemo-v2/tree/33693408be76b7cba9fd4a7546a0a8772430211b) |
| pyannote Speaker Diarization 3.1、segmentation-3.0 | MIT | pyannote.audio開発者。[話者分離](https://huggingface.co/pyannote/speaker-diarization-3.1)、[区間検出](https://huggingface.co/pyannote/segmentation-3.0) |
| pyannote segmentation-3.0・ONNX | MIT（元モデル） | pyannote.audio開発者。sherpa-onnxがONNX版を配布。[元モデル](https://huggingface.co/pyannote/segmentation-3.0)、[ONNX版](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-segmentation-models) |
| 3D-Speaker ERes2Net base・ONNX | Apache-2.0 | ModelScope 3D-Speaker。sherpa-onnx配布の `3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx` を使用。[原文](https://github.com/modelscope/3D-Speaker/blob/main/LICENSE)、[ONNX版](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) |
| WeSpeaker VoxCeleb ResNet34-LM・ONNX | Apache-2.0 | ChengDong Liang・WeSpeaker開発者。sherpa-onnx配布の `wespeaker_en_voxceleb_resnet34_LM.onnx` を使用。[モデルの著作権とライセンス](https://huggingface.co/hbredin/wespeaker-voxceleb-resnet34-LM)、[ONNX版](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) |
| Nemotron-3-Diarization | [OpenMDW 1.1](https://openmdw.ai/license/1-1/) | NVIDIA。[配布カード](https://huggingface.co/nvidia/Nemotron-3-Diarization) |
| Nemotron 3.5 ASR Streaming 0.6B | [OpenMDW 1.1](https://openmdw.ai/license/1-1/) | NVIDIA。[配布カード](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) |
| Nemotron 3.5 Transcribe 30B-A4B、IQ4_NLとF16エンコーダー | [OpenMDW 1.1](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF/blob/cbd72f20b96fab06e8106dba70408210fd789794/LICENSE) | NVIDIA。[GGUF配布元](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF/tree/cbd72f20b96fab06e8106dba70408210fd789794) |
| Haas-ja-v1.0 | Apache-2.0 | Third Intelligence。Macでのロード確認に使用。[Haas](https://huggingface.co/third-intelligence/Haas-ja-v1.0) |

## ソフトウェア

| 名称 | ライセンスと出典 |
| --- | --- |
| CPython、uv | [PSF License](https://github.com/python/cpython/blob/v3.12.9/LICENSE)、[MITまたはApache-2.0](https://github.com/astral-sh/uv#license) |
| voxcpm 2.0.3 | Apache-2.0。[配布パッケージ](https://pypi.org/project/voxcpm/2.0.3/)、[ライセンス原文](https://github.com/OpenBMB/VoxCPM/blob/main/LICENSE) |
| einops、Pydantic、tqdm | [MIT](https://github.com/arogozhnikov/einops/blob/main/LICENSE)、[MIT](https://github.com/pydantic/pydantic/blob/main/LICENSE)、[MITおよびMPL-2.0](https://github.com/tqdm/tqdm/blob/master/LICENCE) |
| qwen-tts、qwen-asr | Apache-2.0。[TTS](https://github.com/QwenLM/Qwen3-TTS/blob/main/LICENSE)、[ASR](https://github.com/QwenLM/Qwen3-ASR/blob/main/LICENSE) |
| irodori-tts、dacvae | [MIT](https://github.com/Aratako/Irodori-TTS/blob/f01c08cd40c0afa62a862439a5de12f6dcf62054/LICENSE)、[Apache-2.0](https://github.com/facebookresearch/dacvae/blob/414c20785fc3a28373073ea8ef7a1316eeeaca6e/LICENSE) |
| Descript AudioTools、ArgBind | MIT。[AudioTools](https://github.com/descriptinc/audiotools/blob/master/LICENSE)、[ArgBind](https://github.com/pseeth/argbind/blob/main/LICENSE.md) |
| PyTorch、TorchAudio、TorchCodec | [BSD-3-Clause](https://github.com/pytorch/pytorch/blob/main/LICENSE)、[BSD-2-Clause](https://github.com/pytorch/audio/blob/main/LICENSE)、[BSD-3-Clause](https://github.com/pytorch/torchcodec/blob/main/LICENSE) |
| MLX・mlx-metal、mlx-whisper | MIT。[MLX](https://github.com/ml-explore/mlx/blob/main/LICENSE)、[mlx-whisper](https://github.com/ml-explore/mlx-examples/blob/main/LICENSE) |
| mlx-audio 0.6.10 | MIT。[計測に使ったリビジョンのライセンス](https://github.com/Blaizzy/mlx-audio/blob/602f00a469c025b8f48d6d95565f593aa49e12b6/LICENSE) |
| Transformers、Accelerate | Apache-2.0。[Transformers](https://github.com/huggingface/transformers/blob/main/LICENSE)、[Accelerate](https://github.com/huggingface/accelerate/blob/main/LICENSE) |
| Hugging Face Hub、hf-xet、safetensors | Apache-2.0。[Hub](https://github.com/huggingface/huggingface_hub/blob/main/LICENSE)、[Xet](https://github.com/huggingface/xet-core/blob/main/LICENSE)、[safetensors](https://github.com/huggingface/safetensors/blob/main/LICENSE) |
| pyannote.audio、pyannote.core、pyannote.metrics | MIT。[audio](https://github.com/pyannote/pyannote-audio/blob/main/LICENSE)、[core](https://github.com/pyannote/pyannote-core/blob/main/LICENSE)、[metrics](https://github.com/pyannote/pyannote-metrics/blob/main/LICENSE) |
| sherpa-onnx / sherpa-onnx-core 2.0.3 | Apache-2.0。[ライセンス](https://github.com/k2-fsa/sherpa-onnx/blob/master/LICENSE)、[Pythonの話者分離例](https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/offline-speaker-diarization.py) |
| SpeechAnalyzer / SpeechTranscriber | macOSに含まれるAppleのフレームワークと日本語アセット。[API](https://developer.apple.com/documentation/speech/speechtranscriber)、[アセットの管理](https://developer.apple.com/documentation/speech/assetinventory) |
| FluidAudio v0.18.5、text-processing-rs v0.3.4のビルド用アセット | Apache-2.0。[FluidAudio](https://github.com/FluidInference/FluidAudio/blob/v0.18.5/LICENSE)、[text-processing-rs](https://github.com/FluidInference/text-processing-rs/blob/v0.3.4/LICENSE) |
| WhisperKit（Argmax OSS v1.1.1） | MIT。[ライセンス](https://github.com/argmaxinc/argmax-oss-swift/blob/v1.1.1/LICENSE) |
| NeMo Toolkit、reazonspeech-nemo-asr、Lhotse | Apache-2.0。[NeMo](https://github.com/NVIDIA-NeMo/Speech/blob/085f576a789000f2d0e4de5a71677080c46979f4/LICENSE)、[ReazonSpeech](https://github.com/reazon-research/ReazonSpeech/blob/2d4d4762e7ee294ac8e47a177ac2e9b0e8d0d43f/LICENSE)、[Lhotse](https://github.com/lhotse-speech/lhotse/blob/master/LICENSE) |
| NeMo-Speech.cpp、llama.cpp、SentencePiece | [Apache-2.0](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/v0.3.0/LICENSE)、[MIT](https://github.com/ggml-org/llama.cpp/blob/bd4f514db14d87fded667787a7a963bfbaa98e89/LICENSE)、[Apache-2.0](https://github.com/google/sentencepiece/blob/31646a467d2051eb904e0b45de3a73e91fe1c1e3/LICENSE) |
| OmegaConf、nagisa、DyNet38 | [BSD-3-Clause](https://github.com/omry/omegaconf/blob/master/LICENSE)、[MIT](https://github.com/taishi-i/nagisa/blob/master/LICENSE.txt)、[Apache-2.0](https://github.com/taishi-i/dynet/blob/master/LICENSE.txt) |
| librosa、Python SoXラッパー | [ISC](https://github.com/librosa/librosa/blob/main/LICENSE.md)、[BSD-3-Clause](https://github.com/rabitt/pysox/blob/master/LICENSE) |
| SoundFile、libsndfile | [BSD-3-Clause](https://github.com/bastibe/python-soundfile/blob/master/LICENSE)、[LGPL-2.1-or-later](https://github.com/libsndfile/libsndfile/blob/1.2.2/COPYING) |
| NumPy、SciPy、psutil | BSD-3-Clause。[NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt)、[SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt)、[psutil](https://github.com/giampaolo/psutil/blob/release-7.2.2/LICENSE) |
| pyroomacoustics、MeetEval、pytest | MIT。[pyroomacoustics](https://github.com/LCAV/pyroomacoustics/blob/master/LICENSE)、[MeetEval](https://github.com/fgnt/meeteval/blob/main/LICENSE)、[pytest](https://github.com/pytest-dev/pytest/blob/main/LICENSE) |
| FFmpeg、libopus、GNU coreutils | [GPL-3.0-or-later（使用したHomebrew版FFmpeg）](https://github.com/FFmpeg/FFmpeg/blob/n8.0.1/COPYING.GPLv3)、[BSD-3-Clause](https://github.com/xiph/opus/blob/v1.5.2/COPYING)、[GPL-3.0-or-later](https://www.gnu.org/software/coreutils/) |
| Matplotlib、Pillow | [Matplotlib License](https://github.com/matplotlib/matplotlib/blob/v3.11.2/LICENSE/LICENSE)、[MIT-CMU](https://github.com/python-pillow/Pillow/blob/main/LICENSE) |

図の作成には、macOSに搭載されたヒラギノ角ゴシック（Hiragino Sans）を使いました。[AppleのmacOS 27フォント一覧](https://support.apple.com/ja-jp/127491)
