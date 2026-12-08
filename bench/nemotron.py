"""NemotronのNeMo推論を会議ベンチマーク用に設定する。"""


def diarization_runner(model):
    settings = model.sortformer_modules
    settings.spkcache_len = 264
    settings.fifo_len = 40
    settings.chunk_len = 340
    settings.chunk_right_context = 40
    settings.spkcache_update_period = 300
    model._check_streaming_parameters()

    def infer(path):
        result = model.diarize(audio=[str(path)], batch_size=1, verbose=False)[0]
        segments = []
        for row in result:
            start, end, speaker = row.split()
            segments.append((speaker, float(start), float(end)))
        return {"segments": segments}

    return infer


def streaming_asr_runner(model, audio_buffer):
    import torch

    encoder = model.encoder
    encoder.set_default_att_context_size([56, 6])
    model.set_inference_prompt("ja-JP")
    model.decoding.set_strip_lang_tags(True)

    @torch.inference_mode()
    def infer(path):
        stream = audio_buffer(model=model, online_normalization=False, pad_and_drop_preencoded=False)
        stream.append_audio_file(str(path))
        channel, time, length = encoder.get_initial_cache_state(batch_size=1)
        hypotheses = None
        text = ""
        for step, (features, feature_lengths) in enumerate(stream):
            _, decoded, channel, time, length, hypotheses = model.conformer_stream_step(
                processed_signal=features,
                processed_signal_length=feature_lengths,
                cache_last_channel=channel,
                cache_last_time=time,
                cache_last_channel_len=length,
                previous_hypotheses=hypotheses,
                keep_all_outputs=stream.is_buffer_empty(),
                drop_extra_pre_encoded=encoder.streaming_cfg.drop_extra_pre_encoded if step else 0,
            )
            text = decoded[0].text
        return {"text": text}

    return infer
