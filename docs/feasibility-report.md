# 日本語の合成会議音声によるローカル評価の動作確認

2026年11月29日、M4 Pro・メモリ48 GiB・macOS 27.2.1で実施。Python 3.12.9を `uv` で固定し、推論はキャッシュ済みの重みで実行した。合成の参照音声は、年齢と声質を指定する文章から生成した。男女2人ずつの想定で、30代女性2人を似た声の組にした。音声・モデル・推論結果はローカルに保存した。

## 1. 音声合成

| モデル・実行方法 | 参照4発話の音声長／処理時間 | 参照を使った20発話の音声長／処理時間 | 秒／音声秒（参照生成／再利用） | プロセスのピーク（参照生成／再利用） |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-TTS 1.7B VoiceDesign → 1.7B Base、`qwen-tts` 0.1.1、MPS FP32 | 31.44秒／77.81秒 | 93.44秒／232.11秒 | 2.475／2.484 | 9.86／10.98 GiB |
| Irodori-TTS v4.1-Small、`irodori-tts` 0.1.0、MPS FP32・DACVAEはCPU、透かしなし | 32.12秒／34.29秒 | 99.48秒／98.08秒 | 1.067／0.986 | 10.39／11.10 GiB |

処理時間は発話ごとの推論からWAV保存までの合計。モデル読込とQwenの参照プロンプト作成は表の処理時間の外にあり、ピークには含む。ピークは macOS の `/usr/bin/time -l` が出す `peak memory footprint`。再利用時に各発話直後に観測したMPSドライバ割り当ての最大値はQwen 10.25 GiB、Irodori 5.80 GiB。別の計測でGPU・CPUを共用した区間があるため、速度はこの実行時の値。

両モデルとも、4つの参照を使い回し、各話者に同じ5文を読ませた。`pyannote/wespeaker-voxceleb-resnet34-LM` で各発話を埋め込み、異なる発話の組を1回ずつ比較した。数値はコサイン類似度の平均と最小–最大。

| モデル | 同じ話者 40組 | 別の話者 150組 | 似た設定の話者2人 25組（別話者に含む） |
| --- | ---: | ---: | ---: |
| Qwen3-TTS | 0.820（0.762–0.884） | 0.297（0.014–0.750） | 0.686（0.618–0.750） |
| Irodori-TTS | 0.829（0.740–0.904） | 0.300（0.123–0.709） | 0.585（0.513–0.709） |

この20発話では、両モデルで同じ話者の最小値が別話者の最大値を上回った。声の設定が近い2人の類似度は別話者全体より高かった。年齢・性別・声質が指示どおりに聞こえるかは、人による評価が必要。

各モデルで10発話ずつをWhisperとKotobaで文字起こしし、台本と比較した。どちらの合成でも「一万二千五百円」をWhisperは「12,500円」、Kotobaは「1万2500円」と起こした。これは表記差。架空名「春凪公園」はQwenのある発話を両ASRが「春緑公園」と起こし、読み違いの候補になった。Irodoriでは同じ語に「春薙」「春渚」「春なぎ」が出た。正規化後の差はQwenがWhisper 30/192文字・Kotoba 27/192文字、Irodoriが29/192文字・25/192文字。固有名詞の同音異表記と実際の発音の誤りはASR出力だけでは判別できないため、これらを合成の誤読率とは扱わない。

合成済み30分を上の20発話と同じ速度で生成する単純換算は、Qwenが約75分、Irodoriが約30分。再利用の実測秒数／実測音声秒数に1,800秒を掛けた。新しい声の参照生成、モデル読込、無音・重なりを含む会議への編集は別。どちらもMac上で動作し、今回の範囲でColabは不要だった。

Irodoriは標準構成でSilentCipherを呼ぶ。Sonyの配布ページはコードのMIT表記を確認できたが、配布重みを対象にした商用利用の許諾は確認できなかった。今回は公開実装のオプション依存なしで動く経路で、透かしなしの音声をローカル測定した。透かし付き構成の速度・メモリ・音質は未測定。通し実行にはQwen3-TTSを使った。[SilentCipherの配布元](https://huggingface.co/Sony/SilentCipher#license)

## 2. Mac上の評価モデル

入力は同じ日本語音声1本（8.72秒、16 kHz、モノラル）。認識は文字列、話者分離は区間が返れば動作確認成功とした。16 GB欄は単体実行時のピークからの見立てで、16 GB機での実測はしていない。話者分離にも同じ単一話者の短い入力を用いたため、複数人への分離精度はこの表からは判断できない。

| 種別・モデル | 結果・実行方法 | 秒／音声秒 | ピーク GiB | 16 GB Mac | 重みの版・ライセンス |
| --- | --- | ---: | ---: | --- | --- |
| ASR・Whisper large-v3-turbo | 成功、mlx-whisper 0.4.3・MLX Metal・語時刻あり | 0.634 | 2.67 | 収まりそう | [`31f946e`、MIT](https://huggingface.co/clementrahula/whisper-large-v3-turbo-mlx/tree/31f946e8ad85fd44da5e504a1c29852f59e09b45) |
| ASR・Kotoba Whisper v2.2 | 成功、Transformers 5.24.1・MPS | 0.507 | 3.68 | 収まりそう | [`9d33482`、Apache-2.0](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.2/tree/9d33482a0eb9b57f1ad80708e8ac5538246d8355) |
| ASR・Qwen3-ASR-0.6B | 成功、qwen-asr 0.0.6・MPS FP32 | 0.253 | 5.83 | 収まりそう | [`5eb1441`、Apache-2.0](https://huggingface.co/Qwen/Qwen3-ASR-0.6B/tree/5eb144179a02acc5e5ba31e748d22b0cf3e303b0) |
| ASR・Qwen3-ASR-1.7B | 成功、qwen-asr 0.0.6・MPS FP32 | 0.183 | 11.53 | 要実機確認 | [`7278e1e`、Apache-2.0](https://huggingface.co/Qwen/Qwen3-ASR-1.7B/tree/7278e1e70fe206f11671096ffdd38061171dd6e5) |
| ASR・Parakeet TDT CTC 0.6B JA | 成功、NeMo 3.0.0・CPU | 0.122 | 5.25 | 収まりそう | [`44edb27`、CC BY 4.0](https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja/tree/44edb27eea9317daf89333e75eb830db4b1cc298) |
| ASR・Haas-ja-v1.0 | 失敗、NeMo 3.0.0が専用デコーダのロードを拒否。公式の実行経路はTriton/CUDA必須 | — | — | — | [`660728d`、Apache-2.0](https://huggingface.co/third-intelligence/Haas-ja-v1.0/tree/660728d39019e5e065046154beca44ac9a66a540)、[公式の要件](https://github.com/third-intelligence/Haas-ASR#requirements) |
| ASR・ReazonSpeech NeMo v2 | 成功、NeMo 3.0.0・CPU | 0.168 | 5.15 | 収まりそう | [`3369340`、Apache-2.0](https://huggingface.co/reazon-research/reazonspeech-nemo-v2/tree/33693408be76b7cba9fd4a7546a0a8772430211b) |
| 話者分離・pyannote Community-1 | 成功、pyannote.audio 4.1.1・CPU | 0.038 | 1.21 | 収まりそう | [`3533c8c`、CC BY 4.0](https://huggingface.co/pyannote/speaker-diarization-community-1/tree/3533c8cf8e369892e6b79ff1bf80f7b0286a54ee) |
| 話者分離・pyannote 3.1 | 成功、pyannote.audio 3.4.0・Torch/TorchAudio 2.8.0・CPU | 0.037 | 1.14 | 収まりそう | [`84fd259`、MIT](https://huggingface.co/pyannote/speaker-diarization-3.1/tree/84fd25912480287da0247647c3d2b4853cb3ee5d) |
| 話者分離・Streaming Sortformer 4spk v2 | 成功、NeMo 3.0.0・CPU | 0.045 | 1.44 | 収まりそう | [`84edd51`、CC BY 4.0](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2/tree/84edd514b8ef68004c10086918cd62f2148cbd59) |

処理時間はモデルを準備した後の初回API呼び出しを計測した。mlx-whisperは初回呼び出し内で重みを読み込む。短い音声1本の値で、別の測定とCPUやGPUを共用した区間がある。モデルの速度順位には使わない。Qwen3-ASRはTransformers 5.24.1の組み込みクラスで配布重みのキーが一致せず、公式 `qwen-asr` とTransformers 4.57.6で成功した。pyannote 3.1はHugging Faceのキャッシュを明示し、旧チェックポイントが使う4型だけをPyTorchの `safe_globals` で許可して読み込んだ。

## 3. 会議1本の通し実行

`bench/meeting_script.py` に架空の展示会を題材にした3人・21発話の台本を書いた。Qwen3-TTSで発話ごとに生成し、相手の発話末尾に相づちを4か所重ねた。3条件とも169.58秒。正解の重なりは計2.45秒で、話者ごとの正解区間の合計は153.32秒だった。

| 条件 | CER（誤り数／正解文字数） | DER | cpCER（誤り数／正解文字数） | Whisper処理秒 | Community-1処理秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 雑音なし | 4.50%（34/755） | 46.77% | 64.64%（488/755） | 9.20 | 69.37 |
| 会議室 | 5.70%（43/755） | 47.32% | 64.11%（484/755） | 8.15 | 69.14 |
| オンライン会議 | 4.64%（35/755） | 45.91% | 64.11%（484/755） | 8.08 | 69.26 |

3条件を同じプロセスで順に処理したピークはWhisperが5.76 GiB、Community-1が3.86 GiB。Community-1は全条件で3人を2話者と推定した。雑音なしでは設定が近い2人の発話が同じ推定話者とそれぞれ43.62秒、43.05秒重なった。全条件でDERの最大の内訳は話者の取り違え（43.05–44.37話者秒）だった。文字起こしのCERが4.50–5.70%でも、話者を付けたcpCERは64%を超えた。この会議1本から条件間の優劣は判断できない。

- 文字の正解は台本。音声の正解は、雑音や残響を加える前の発話を16 kHzにそろえ、10 ms枠のRMSが最大枠から−35 dB以内かつ−60 dBFS以上になる最初・最後の枠を求めた。配置先のオフセットに足し、RTTMにミリ秒単位で出力した。前後の無音や別話者との重なりを残したまま、発話の時刻だけを正解にできる。発話内の休止も1区間に入る。音量の小さい語末、呼吸音、合成音に残る余韻で境界は動き得る。
- 雑音なしはドライなモノラルミックス。会議室は `pyroomacoustics` の6 × 4.5 × 2.8 mの直方体に3音源・マイク1本を置き、反射次数8・吸音率0.35のインパルス応答を畳み込んだ。合成ピンクノイズを全区間RMS比で15 dBのSNRになるよう加えた。MUSANの取得は省略した。残響の遅れは補正せず、ドライ音声と同じ長さに切った。オンラインはドライ音声を300–3,400 Hzで帯域制限し、FFmpegのlibopusで目標12 kbps・voip設定に圧縮した。
- CERは時間順の台本とWhisperの認識全文を比較した。DERは `pyannote.metrics` で録音全区間を採点し、重なりを含め、collarは0。話者付き文字はWhisperの語時刻とCommunity-1の排他的な区間を重ね、共通部分が最長の話者に割り当てた。区間のない文字は `UNASSIGNED` に残した。話者ごとに連結し、正規化した文字を空白区切りで `meeteval` のcpWERに渡してcpCERを得た。cpCERでは話者名の最適な対応を取り、帰属や文字の誤りをまとめて数える。同時発話から単一ASRが拾えなかった文字も削除誤りになる。

無音と判定した先頭の長さは発話ごとに異なり、中央値0.46秒、最大0.95秒だった。末尾は中央値0.08秒、最大0.91秒。相対しきい値を−30 dBと−40 dBで比べると、同じ波形でも開始・終了境界の差は中央値0.02秒、最大0.18秒になった。特に短い相づちに対して無視できない。波形の置き始めを正解にすると、ここで観測した前後の無音まで発話に含めてしまう。

参照を準備済みの状態から21発話を生成するプロセスに435.47秒、3条件のミックスと正解の書き出しに2.96秒かかった。21発話を生成したプロセスのピークは13.00 GiB。これを169.58秒の会議から30分にそのまま伸ばすと、Qwenの合成・ミックスは約78分。第1節の短文からの単純換算とは入力と区間の定義が異なる。

正規化はUnicode NFKCと英字小文字化、句読点・空白・記号の除去。長音符と数字に挟まれた小数点は残し、桁区切りのコンマは落とす。今回の採点は漢数字と算用数字の相互変換を含まない。本計測で表記差の影響を見るなら、元のCERを残したうえで、文脈上の数詞だけを標準化したCERも併記する。「三千円」と「3,000円」は同一にできるが、名称中の数字や日付・時刻の表記はそれぞれ規則を明示する必要がある。

## 4. 本計測の時間見込みと未確認事項

今回と同じ169.58秒の会議が3本あり、各3条件を表で成功した9モデルで直列に処理すると仮定した。WhisperとCommunity-1には会議3条件の実測比、それ以外の7モデルには短音声の実測比を使った。処理秒／音声秒の合計1.775に9条件分の音声長を掛け、プロセスごとに測ったモデル準備時間の合計約83秒を足すと、推論は約47分になる。同じ方法で合成とミックスを3本分行う換算は約22分で、合わせて約68分。各会議を2〜3分とした場合の推論だけの換算は約33〜49分。台本作成、聞き直し、再生成、採点・集計の時間はこの式の外にある。

この見込みは実測からの換算で、本計測の所要時間は未測定。Community-1の処理比は短い単一話者音声で0.038、会議では0.408だった。短音声しか試していないモデルでは、話者数や発話の長さ、デコーダの処理で比が変わり得る。16 GB機での動作、話者属性の聞き取り、合成時の固有名詞の読み、透かし付きIrodoriも未確認。

先行処理のWhisper変換版と今回使用した変換版には同じ重みがあり、Haasは重みを取得してからMacでの実行経路が使えないと判明した。ネットワークの実転送量は未計測。

## 使用したモデル・ソフトウェアの版とライセンス

評価モデルの重みは第2節の表に記載した。合成と埋め込みに使った重みは以下のとおり。重みの版は Hugging Face のコミットを示す。

| モデル／付属モデル | 版 | ライセンスと配布元 |
| --- | --- | --- |
| Qwen3-TTS-12Hz-1.7B-VoiceDesign | `5ecdb67` | [Apache-2.0](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign/tree/5ecdb67327fd37bb2e042aab12ff7391903235d3) |
| Qwen3-TTS-12Hz-1.7B-Base | `fd4b254` | [Apache-2.0](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base/tree/fd4b254389122332181a7c3db7f27e918eec64e3) |
| Qwen3-TTS-Tokenizer-12Hz | 上記2スナップショットに付属 | [Apache-2.0](https://huggingface.co/Qwen/Qwen3-TTS-Tokenizer-12Hz) |
| Irodori-TTS-v4.1-Small | `2b28324` | [MIT、モデルカードに利用上の注意あり](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small/blob/2b28324dc263ed5e6638b3cf3dd94c82ead07b4b/README.md#-license--ethical-restrictions) |
| Semantic-DACVAE-Japanese-32dim | `47376ee` | [MIT](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim/blob/47376ee24834d7a05a48ebabfe3cde29b3c5e214/README.md) |
| ModernBERT-Ja-310Mのトークナイザ | `77675fc` | [MIT](https://huggingface.co/sbintuitions/modernbert-ja-310m/blob/77675fc96a7e445e982e2ba90246b816efc74ec6/LICENSE) |
| WeSpeaker VoxCeleb ResNet34-LM | `837717d` | [CC BY 4.0](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM) |
| pyannote/segmentation-3.0 | `e66f3d3`、3.1の構成要素 | [MIT](https://huggingface.co/api/models/pyannote/segmentation-3.0/revision/e66f3d3b9eb0873085418a7b813d3b369bf160bb) |

データはこのリポジトリで作成した架空の台本・声の指示文、そこから生成した音声、NumPyで合成したピンクノイズを使った。評価用に外部データセットを取得していない。表には実験から直接利用したソフトウェア、主要な実行時依存、補助ツールを記載した。主環境の推移依存の版は `uv.lock` にある。

| ソフトウェア | 実行時の版 | ライセンスの原文 |
| --- | --- | --- |
| CPython / uv | 3.12.9 / 0.11.31 | [PSF](https://github.com/python/cpython/blob/v3.12.9/LICENSE)、[MIT または Apache-2.0](https://github.com/astral-sh/uv#license) |
| `qwen-tts` / `qwen-asr` | 0.1.1 / 0.0.6 | [Apache-2.0（TTS）](https://github.com/QwenLM/Qwen3-TTS/blob/main/LICENSE)、[Apache-2.0（ASR）](https://github.com/QwenLM/Qwen3-ASR/blob/main/LICENSE) |
| `irodori-tts` / `dacvae` | 0.1.0 `f01c08c` / 1.0.0 `414c207` | [MIT](https://github.com/Aratako/Irodori-TTS/blob/f01c08cd40c0afa62a862439a5de12f6dcf62054/LICENSE)、[Apache-2.0](https://github.com/facebookresearch/dacvae/blob/414c20785fc3a28373073ea8ef7a1316eeeaca6e/LICENSE) |
| Descript AudioTools / ArgBind | 0.7.2 / 0.3.9 | [MIT](https://github.com/descriptinc/audiotools/blob/master/LICENSE)、[MIT](https://github.com/pseeth/argbind/blob/main/LICENSE.md) |
| Transformers / Accelerate | 5.24.1（主環境・Irodori・NeMo）、4.57.3（Qwen TTS）、4.57.6（Qwen ASR） / 1.12.0 | [Apache-2.0](https://github.com/huggingface/transformers/blob/main/LICENSE)、[Apache-2.0](https://github.com/huggingface/accelerate/blob/main/LICENSE) |
| PyTorch / TorchAudio / TorchCodec | 2.15.0・2.10.0・2.8.0 / 2.11.1・2.10.0・2.8.0 / 0.17.0・0.10.0 | [BSD-3-Clause、同梱物のライセンスは配布物に記載](https://github.com/pytorch/pytorch/blob/main/LICENSE)、[BSD-2-Clause](https://github.com/pytorch/audio/blob/main/LICENSE)、[BSD-3-Clause](https://github.com/pytorch/torchcodec/blob/main/LICENSE) |
| `mlx-whisper` / MLX・mlx-metal | 0.4.3 / 0.32.5 | [MIT](https://github.com/ml-explore/mlx-examples/blob/main/LICENSE)、[MIT](https://github.com/ml-explore/mlx/blob/main/LICENSE) |
| `pyannote.audio` / `pyannote.metrics` / `pyannote.core` | 4.1.1・3.4.0 / 4.2.0 / 6.1.0 | [MIT（audio）](https://github.com/pyannote/pyannote-audio/blob/main/LICENSE)、[MIT（metrics）](https://github.com/pyannote/pyannote-metrics/blob/main/LICENSE)、[MIT（core）](https://github.com/pyannote/pyannote-core/blob/main/LICENSE) |
| NeMo Toolkit / Lhotse / OmegaConf | 3.0.0 / 1.33.0 / 2.3.0 | [Apache-2.0](https://github.com/NVIDIA-NeMo/NeMo/blob/main/LICENSE)、[Apache-2.0](https://github.com/lhotse-speech/lhotse/blob/master/LICENSE)、[BSD-3-Clause](https://github.com/omry/omegaconf/blob/master/LICENSE) |
| SentencePiece / nagisa / DyNet38 | 0.1.99・0.2.3 / 0.2.11 / 2.2 | [Apache-2.0](https://github.com/google/sentencepiece/blob/master/LICENSE)、[MIT](https://github.com/taishi-i/nagisa/blob/master/LICENSE.txt)、[Apache-2.0](https://github.com/taishi-i/dynet/blob/master/LICENSE.txt) |
| librosa / Python SoXラッパー | 1.0.1 / 1.5.0 | [ISC](https://github.com/librosa/librosa/blob/main/LICENSE.md)、[BSD-3-Clause](https://github.com/rabitt/pysox/blob/master/LICENSE) |
| Hugging Face Hub / hf-xet / safetensors | 2.5.0・0.36.2 / 1.8.0 / 0.8.0 | [Apache-2.0](https://github.com/huggingface/huggingface_hub/blob/main/LICENSE)、[Apache-2.0](https://github.com/huggingface/xet-core/blob/main/LICENSE)、[Apache-2.0](https://github.com/huggingface/safetensors/blob/main/LICENSE) |
| `soundfile` / libsndfile | 0.14.0 / 1.2.2 | [BSD-3-Clause](https://github.com/bastibe/python-soundfile/blob/master/LICENSE)、[LGPL-2.1-or-later](https://github.com/libsndfile/libsndfile/blob/1.2.2/COPYING) |
| NumPy / SciPy | 2.5.5 / 1.18.1 | [BSD-3-Clause、同梱物のライセンスは配布物に記載](https://github.com/numpy/numpy/blob/main/LICENSE.txt)、[BSD-3-Clause](https://github.com/scipy/scipy/blob/main/LICENSE.txt) |
| pyroomacoustics / MeetEval | 0.10.1 / 0.4.3 | [MIT](https://github.com/LCAV/pyroomacoustics/blob/master/LICENSE)、[MIT](https://github.com/fgnt/meeteval/blob/main/LICENSE) |
| FFmpeg / libopus | 8.0.1（Homebrewビルド） / 1.5.2 | [GPL-3.0-or-later](https://github.com/FFmpeg/FFmpeg/blob/n8.0.1/COPYING.GPLv3)、[BSD-3-Clause](https://github.com/xiph/opus/blob/v1.5.2/COPYING) |
| pytest | 9.2.0 | [MIT](https://github.com/pytest-dev/pytest/blob/main/LICENSE) |
| GNU coreutils `timeout` | 9.7 | [GPL-3.0-or-later](https://www.gnu.org/licenses/gpl-3.0.html) |

## 再現手順

実験は既定の Hugging Face キャッシュに重みを保存してからオフラインで実行した。モデルのアクセス条件がある場合は、公式の配布ページで承認済みのキャッシュが必要。以下はキャッシュが揃った状態からの実行手順。

```sh
uv sync --locked
uv run --locked pytest

uv venv --python 3.12.9 envs/qwentts
uv pip install --python envs/qwentts/bin/python \
  'qwen-tts==0.1.1' 'torch==2.15.0' 'torchaudio==2.11.1'

export PATH=/opt/homebrew/bin:$PATH
export PYTORCH_ENABLE_MPS_FALLBACK=1
envs/qwentts/bin/python -m bench.synthesize qwen design --out outputs/qwen
envs/qwentts/bin/python -m bench.synthesize qwen probes --out outputs/qwen
uv run --locked python -m bench.similarity outputs/qwen
envs/qwentts/bin/python -m bench.synthesize qwen meeting --out outputs/qwen
uv run --locked python -m bench.meeting outputs/qwen outputs/meeting

uv run --locked python -m bench.evaluate whisper \
  outputs/meeting/clean.wav outputs/meeting/room.wav outputs/meeting/online.wav \
  --output outputs/meeting/whisper
uv run --locked python -m bench.evaluate community \
  outputs/meeting/clean.wav outputs/meeting/room.wav outputs/meeting/online.wav \
  --output outputs/meeting/community
for condition in clean room online; do
  uv run --locked python -m bench.score outputs/meeting \
    "outputs/meeting/whisper/$condition.json" "outputs/meeting/community/$condition.json"
done
```

Irodoriは別環境に上表のIrodori・DACVAEとTorch 2.10.0系を入れ、`bench.synthesize irodori design` と `irodori probes` を `--out outputs/irodori` で実行した。短い動作確認は `bench.evaluate` の第1引数でモデルを選び、第2引数に `ref-a.wav` を16 kHzに変換した音声を渡した。NeMo、Qwen ASR、pyannote 3.1にはそれぞれ専用の環境を使った。
