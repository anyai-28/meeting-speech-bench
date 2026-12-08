"""キャプションから参照を合成し、同じ声で各発話を合成する。"""

import argparse
import gc
import json
import math
import os
import shutil
from pathlib import Path
from time import perf_counter

from bench.voices import CAPTIONS, PROBES, REFERENCE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["qwen", "irodori", "voxcpm"])
    parser.add_argument("stage", choices=["design", "probes", "meeting"])
    parser.add_argument("--device", default="mps")
    parser.add_argument("--qwen-base", choices=["1.7B", "0.6B"], default="1.7B")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", type=Path, help="参照のキャプションと発話ジョブを定義するJSON")
    parser.add_argument("--only", nargs="*", help="指定したジョブを新しいシードで再生成する")
    parser.add_argument("--seed", type=int, default=192)
    parser.add_argument("--irodori-seconds", type=float, help="Irodoriの指定発話だけ生成長を固定する")
    args = parser.parse_args()
    if args.irodori_seconds is not None:
        if args.engine != "irodori" or not args.only or not math.isfinite(args.irodori_seconds) or args.irodori_seconds <= 0:
            parser.error("--irodori-seconds は Irodori の --only と組み合わせて有限の正数を指定")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    import numpy as np
    import soundfile as sf
    import torch

    torch.manual_seed(args.seed)
    torch.set_num_threads(6)
    args.out.mkdir(parents=True, exist_ok=True)
    design = args.stage == "design"
    plan = json.loads(args.plan.read_text()) if args.plan else None
    captions = plan["captions"] if plan else CAPTIONS
    started = perf_counter()

    if args.engine == "qwen":
        from huggingface_hub import snapshot_download
        from qwen_tts import Qwen3TTSModel

        size, kind = ("1.7B", "VoiceDesign") if design else (args.qwen_base, "Base")
        checkpoint = snapshot_download(f"Qwen/Qwen3-TTS-12Hz-{size}-{kind}", local_files_only=True)
        model = Qwen3TTSModel.from_pretrained(
            checkpoint,
            device_map=args.device,
            dtype=torch.float32,
            attn_implementation="eager",
            local_files_only=True,
        )
    elif args.engine == "voxcpm":
        from huggingface_hub import snapshot_download
        from voxcpm import VoxCPM

        checkpoint = snapshot_download(
            "openbmb/VoxCPM2", revision="7936080b41163874f38610f46f438e2c0757f9fd",
            local_files_only=True,
        )
        model = VoxCPM.from_pretrained(
            checkpoint, load_denoiser=False, optimize=False, device=args.device,
        )
    else:
        from huggingface_hub import hf_hub_download
        from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest

        model = InferenceRuntime.from_key(RuntimeKey(
            checkpoint=hf_hub_download("Aratako/Irodori-TTS-v4.1-Small", "model.safetensors", local_files_only=True),
            model_device=args.device,
            codec_device="cpu",
        ))

    print(json.dumps({"load_s": perf_counter() - started}), flush=True)
    if design:
        jobs = [(f"ref-{s}", s, REFERENCE) for s in captions]
    elif plan:
        jobs = plan["jobs"]
    elif args.stage == "probes":
        jobs = [(f"{s}-{i}", s, t) for s in CAPTIONS for i, t in enumerate(PROBES)]
    else:
        from bench.meeting_script import TURNS

        jobs = [(f"turn-{i:02}", s, t) for i, (s, t, _) in enumerate(TURNS)]

    if args.only is not None:
        jobs = [job for job in jobs if job[0] in args.only]

    prompts = {}
    if args.engine == "qwen" and not design:
        started = perf_counter()
        for speaker in dict.fromkeys(s for _, s, _ in jobs):
            prompts[speaker] = model.create_voice_clone_prompt(
                ref_audio=str(args.out / f"ref-{speaker}.wav"), ref_text=REFERENCE,
            )
        if args.device == "mps":
            torch.mps.synchronize()
        print(json.dumps({"prompt_s": perf_counter() - started}), flush=True)

    for i, (name, speaker, utterance) in enumerate(jobs):
        if plan and args.only is None and (args.out / f"{name}.wav").exists():
            continue
        if plan:
            if shutil.disk_usage(args.out).free < 10 * 2**30:
                raise OSError("空きディスクが10 GiBを下回りました")
        seed = (plan.get("design_seeds", {}).get(speaker, args.seed + i)
                if plan and design else args.seed + i)
        if plan:
            torch.manual_seed(seed)
        started = perf_counter()
        if args.engine == "qwen" and design:
            waves, rate = model.generate_voice_design(
                text=utterance, language="Japanese", instruct=captions[speaker],
            )
            wave = waves[0]
        elif args.engine == "qwen":
            waves, rate = model.generate_voice_clone(
                text=utterance, language="Japanese", voice_clone_prompt=prompts[speaker],
            )
            wave = waves[0]
        elif args.engine == "voxcpm":
            if design:
                wave = model.generate(text=f"({captions[speaker]}){utterance}")
            else:
                reference = args.out / f"ref-{speaker}.wav"
                wave = model.generate(text=utterance, reference_wav_path=str(reference))
            rate = model.tts_model.sample_rate
            if args.device == "mps":
                torch.mps.synchronize()
        else:
            result = model.synthesize(SamplingRequest(
                text=utterance,
                caption=captions[speaker] if design else None,
                ref_wav=None if design else str(args.out / f"ref-{speaker}.wav"),
                no_ref=design,
                seed=seed,
                seconds=args.irodori_seconds,
            ))
            wave, rate = result.audio.squeeze().numpy(), result.sample_rate
            print(json.dumps({"name": name, "messages": result.messages}, ensure_ascii=False), flush=True)

        wave = np.asarray(wave).squeeze()
        if wave.ndim != 1 or not np.isfinite(wave).all() or not np.any(wave):
            raise ValueError(f"無効な波形: {name}")
        path = args.out / f"{name}.wav"
        temporary = path.with_suffix(".tmp")
        sf.write(temporary, wave, rate, format="WAV")
        temporary.replace(path)
        memory = torch.mps.driver_allocated_memory() if args.device == "mps" else None
        print(json.dumps({
            "name": name, "audio_s": len(wave) / rate,
            "elapsed_s": perf_counter() - started, "mps_driver_bytes": memory,
        }), flush=True)
        if args.engine == "voxcpm" and args.device == "mps":
            torch.mps.empty_cache()
    del model
    gc.collect()


if __name__ == "__main__":
    main()
