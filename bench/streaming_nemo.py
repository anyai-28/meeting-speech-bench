"""到着済みの入力だけを使い、NeMoのネイティブな推論状態を引き継ぐ。"""

from math import ceil
from time import perf_counter, sleep

import numpy as np

from bench.streaming import PACKET, RATE, stable_events
from bench.textnorm import normalize


def packet_end(samples, total):
    return min(ceil(samples / PACKET) * PACKET, total)


def native_asr_runner(model, audio_buffer):
    import torch

    encoder = model.encoder
    encoder.set_default_att_context_size([56, 6])
    model.set_inference_prompt("ja-JP")
    model.decoding.set_strip_lang_tags(True)
    hop = round(model.cfg.preprocessor.window_stride * RATE)
    frontend_context = round(0.032 * RATE)

    @torch.inference_mode()
    def infer(wave):
        buffer = audio_buffer(model=model, online_normalization=False, pad_and_drop_preencoded=False)
        channel, time, length = encoder.get_initial_cache_state(batch_size=1)
        hypotheses, offset = None, 0
        partials = []
        processing = 0.0
        origin = perf_counter()
        while True:
            chunk = encoder.streaming_cfg.chunk_size
            chunk = chunk[int(offset > 0)] if not isinstance(chunk, int) else chunk
            received = packet_end((offset + chunk) * hop + frontend_context, len(wave))
            sleep(max(0, origin + received / RATE - perf_counter()))
            started = perf_counter()
            buffer.reset_buffer()
            buffer.append_audio(wave[:received])
            buffer.buffer_idx = offset
            inputs = next(iter(buffer), None)
            if inputs is None:
                processing += perf_counter() - started
                break
            feature, feature_length = inputs
            eof = received == len(wave) and buffer.is_buffer_empty()
            _, decoded, channel, time, length, hypotheses = model.conformer_stream_step(
                processed_signal=feature, processed_signal_length=feature_length,
                cache_last_channel=channel, cache_last_time=time, cache_last_channel_len=length,
                previous_hypotheses=hypotheses, keep_all_outputs=eof,
                drop_extra_pre_encoded=encoder.streaming_cfg.drop_extra_pre_encoded if offset else 0,
            )
            offset = buffer.buffer_idx
            elapsed = perf_counter()
            processing += elapsed - started
            partials.append({"text": decoded[0].text, "audio_end_s": received / RATE, "display_s": elapsed - origin})
            if eof:
                break
        displayed = [(normalize(a["text"]), normalize(b["text"])) for a, b in zip(partials, partials[1:])]
        return {
            "events": stable_events(partials), "native_partials": partials,
            "processing_s": processing, "audio_s": len(wave) / RATE,
            "rewrites": sum(bool(a) and not b.startswith(a) for a, b in displayed),
            "partial_transitions": sum(bool(a) for a, _ in displayed),
        }

    return infer


def activity_segments(probabilities, released, frame_seconds, duration, threshold):
    events = []
    for speaker in range(probabilities.shape[1]):
        active = probabilities[:, speaker] >= threshold
        boundaries = np.flatnonzero(np.diff(np.r_[False, active, False]))
        for start, end in zip(boundaries[::2], boundaries[1::2], strict=True):
            left, right = start * frame_seconds, min(end * frame_seconds, duration)
            if left < right:
                events.append({
                    "speaker": f"speaker_{speaker}", "start": left, "end": right,
                    "released_s": released[min(end, len(released) - 1)],
                })
    return sorted(events, key=lambda event: (event["start"], event["speaker"]))


def native_diar_runner(model, name):
    import torch

    modules = model.sortformer_modules
    cache = 264 if name == "nemotron-diar" else 188
    modules.chunk_len = 3
    modules.chunk_right_context = 1
    modules.fifo_len = cache
    modules.spkcache_len = cache
    modules.spkcache_update_period = 222 if name == "nemotron-diar" else 144
    if hasattr(model, "_check_streaming_parameters"):
        model._check_streaming_parameters()
    else:
        modules._check_streaming_parameters()
    factor = modules.subsampling_factor
    stride = modules.chunk_len * factor
    lookahead = modules.chunk_right_context * factor
    history = modules.chunk_left_context * factor
    hop = round(model.cfg.preprocessor.window_stride * RATE)
    frame_seconds = hop / RATE * (1 if getattr(model, "high_resolution", False) else factor)

    @torch.inference_mode()
    def infer(wave):
        state = modules.init_streaming_state(batch_size=1, async_streaming=model.async_streaming,
                                             device=model.device)
        probabilities = torch.zeros((1, 0, modules.n_spk), device=model.device)
        position, released = 0, []
        processing = 0.0
        origin = perf_counter()
        source = torch.from_numpy(wave).unsqueeze(0)
        while True:
            received = packet_end((position + stride + lookahead) * hop + 2 * hop, len(wave))
            sleep(max(0, origin + received / RATE - perf_counter()))
            started = perf_counter()
            features, count = model.process_signal(source[:, :received], torch.tensor([received]))
            count = int(count[0])
            if position >= count:
                processing += perf_counter() - started
                break
            stop = min(position + stride, count)
            left = min(history, position)
            right = min(lookahead, count - stop)
            clip = features[:, :, position - left:stop + right].transpose(1, 2)
            state, probabilities = model.forward_streaming_step(
                processed_signal=clip, processed_signal_length=torch.tensor([clip.shape[1]], device=model.device),
                streaming_state=state, total_preds=probabilities, left_offset=left, right_offset=right,
            )
            if model.device.type == "mps":
                torch.mps.synchronize()
            elapsed = perf_counter()
            processing += elapsed - started
            released.extend([elapsed - origin] * (probabilities.shape[1] - len(released)))
            position = stop
            if received == len(wave) and position == count:
                break
        duration = len(wave) / RATE
        events = activity_segments(probabilities[0].cpu().numpy(), released, frame_seconds, duration, 0.5)
        return {"events": events, "processing_s": processing, "audio_s": duration,
                "output_frame_s": frame_seconds}

    return infer
