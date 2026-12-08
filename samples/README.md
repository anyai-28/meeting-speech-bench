# 合成した会議音声のサンプル

評価に使った合成音声の一部です。
すべて架空の会議で、声は音声合成モデルが文章の指示から作ったものです（実在の人の声ではありません）。

| ファイル | 内容 |
| --- | --- |
| [voxcpm-01-progress-clean.mp3](voxcpm-01-progress-clean.mp3) | 週次の進捗定例（3人・区別しやすい声）、雑音なし |
| [voxcpm-01-progress-room.mp3](voxcpm-01-progress-room.mp3) | 同じ会議、会議室（残響と雑音） |
| [voxcpm-01-progress-online.mp3](voxcpm-01-progress-online.mp3) | 同じ会議、オンライン会議（電話帯域・Opus 12kbps） |
| [voxcpm-04-proposal-clean.mp3](voxcpm-04-proposal-clean.mp3) | 顧客提案の作戦会議（4人・似た声を含む）、雑音なし |
| [voxcpm-10-board-room.mp3](voxcpm-10-board-room.mp3) | 経営会議の事前すり合わせ（6人・似た声を含む）、会議室 |
| [qwen-01-progress-clean.mp3](qwen-01-progress-clean.mp3) | 週次の進捗定例を Qwen3-TTS で合成したもの（比較用） |
| [qwen-04-proposal-clean.mp3](qwen-04-proposal-clean.mp3) | 顧客提案の作戦会議を Qwen3-TTS で合成したもの（比較用） |
| 各話者の参照音声：[a](voxcpm-ref-a.mp3) [b](voxcpm-ref-b.mp3) [c](voxcpm-ref-c.mp3) [d](voxcpm-ref-d.mp3) [e](voxcpm-ref-e.mp3) [f](voxcpm-ref-f.mp3) [g](voxcpm-ref-g.mp3) | VoxCPM2 の Voice Design で作った各話者の参照音声 |

台本（表記と読み）は `corpus/v3/` にあります。音声はモノラル 48kbps の MP3 です。ファイル名をクリックすると GitHub のファイル画面が開き、「View raw」からブラウザで再生できます。合成には VoxCPM2（Apache 2.0）と Qwen3-TTS（Apache 2.0）を使いました。
