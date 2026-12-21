"""Render controlled LivePortrait comparisons from one portrait and WAV."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--portrait', type=Path, required=True)
    parser.add_argument('--audio', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ffmpeg', default='ffmpeg')
    args = parser.parse_args()
    root, portrait, audio, output = (p.resolve() for p in (args.local_root, args.portrait, args.audio, args.output))
    output.mkdir(parents=True, exist_ok=True)
    faster = root / 'local_models/repos/avatar_animation/FasterLivePortrait'
    sys.path[:0] = [str(root), str(faster)]
    os.chdir(faster)
    os.environ['HF_HUB_OFFLINE'] = '1'

    import soundfile
    import torch
    from omegaconf import OmegaConf
    from src.pipelines import gradio_live_portrait_pipeline as liveportrait
    from src.pipelines import joyvasa_audio_to_motion_pipeline as joyvasa
    from integrations.liveportrait.motion_controls import control_motion
    from integrations.liveportrait.torch_renderer import TorchWarpingSpade

    def load_wav(path):
        samples, rate = soundfile.read(path, dtype='float32', always_2d=True)
        return torch.from_numpy(samples.T.copy()), rate

    joyvasa.torchaudio = SimpleNamespace(load=load_wav, functional=joyvasa.torchaudio.functional)
    config = OmegaConf.load(root / 'integrations/liveportrait/onnx_infer_opset20.yaml')
    config.infer_params.flag_pasteback = True
    config.infer_params.flag_relative_motion = False
    config.models.pop('warping_spade')
    renderer = TorchWarpingSpade(root / 'local_models/repos/avatar_animation/LivePortrait')
    pipeline = liveportrait.GradioLivePortraitPipeline(config)
    pipeline.model_dict['warping_spade'] = renderer
    if not pipeline.prepare_source(str(portrait)):
        raise RuntimeError('Could not prepare portrait')
    safe_globals = getattr(torch.serialization, 'safe_globals', None)
    with (safe_globals([argparse.Namespace, (type(portrait), 'pathlib.PosixPath')]) if safe_globals else nullcontext()):
        motion = joyvasa.JoyVASAAudio2MotionPipeline(
            motion_model_path=config.joyvasa_models.motion_model_path,
            audio_model_path=config.joyvasa_models.audio_model_path,
            motion_template_path=config.joyvasa_models.motion_template_path,
            cfg_mode=config.infer_params.cfg_mode, cfg_scale=config.infer_params.cfg_scale)
    sequence = motion.gen_motion_sequence(str(audio))
    source = pipeline.src_infos[0][0]
    profiles = {
        'baseline': {},
        'eyes_locked': {'eye_lock': True},
        'lips_1_8': {'lip_gain': 1.8},
        'adjusted': {'eye_lock': True, 'lip_gain': 1.8, 'pose_weight': 0.35},
    }
    for name, options in profiles.items():
        folder = output / name
        folder.mkdir(exist_ok=True)
        driving = folder / 'motion.pkl'
        with driving.open('wb') as stream:
            pickle.dump(control_motion(sequence, source[0], source[2], **options), stream)
        video, _, _ = pipeline.run_pickle_driving(str(driving), str(portrait), save_dir=str(folder))
        subprocess.run([args.ffmpeg, '-y', '-loglevel', 'error', '-i', str(video), '-i', str(audio),
                        '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'libx264', '-threads', '4',
                        '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p', '-c:a', 'aac',
                        '-shortest', '-movflags', '+faststart', str(output / (name + '.mp4'))], check=True)
        print(f'Rendered {name}', flush=True)
    (output / 'profiles.json').write_text(json.dumps(profiles, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
