#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :   compute_melspecs_peter_features.py
@Time    :   2024/12/06 11:51:01
@Author  :   Oriol Nieto
@Contact :   onieto@adobe.com
@License :   (C)Copyright 2024, Adobe Research
@Desc    :   Log mel-spectrograms at 44.1 kHz, 100 frames per second
"""

import argparse
import os

import librosa
import numpy as np
import pandas as pd
import torch
import torchaudio
from tqdm import tqdm

DATASET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../dataset")
SAMPLE_RATE = 44100


class LogMelSpectrogram(torch.nn.Module):
    def __init__(
        self,
        sample_rate=SAMPLE_RATE,
        n_fft=1024,
        hop_length=441,
        f_min=30,
        f_max=11000,
        n_mels=128,
        mel_scale="slaney",
        normalized="frame_length",
        power=1,
        log_multiplier=1000,
        device="cpu",
    ):
        super().__init__()
        self.spect_class = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            f_min=f_min,
            f_max=f_max,
            n_mels=n_mels,
            mel_scale=mel_scale,
            normalized=normalized,
            power=power,
        ).to(device)
        self.log_multiplier = log_multiplier

    def forward(self, x):
        return torch.log1p(self.log_multiplier * self.spect_class(x).T)


def generate_spectograms(id, audio_path, specs_path, preprocessor, device):
    spectogram_path_full = f"{specs_path}/{id}_full.npy"
    if os.path.exists(spectogram_path_full):
        return True

    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    waveform = torch.FloatTensor(y).to(device)
    spec = preprocessor(waveform)

    np.save(spectogram_path_full, spec.cpu().numpy())

    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Computes log mel-spectrograms for the Harmonix set.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-i", "--input_dir", default=os.path.join(DATASET, "audio"))
    parser.add_argument("-o", "--output_dir", default="./out_peter")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    preprocessor = LogMelSpectrogram(device=args.device).to(args.device)
    metadata = pd.read_csv(os.path.join(DATASET, "metadata.csv"))
    for id in tqdm(metadata["File"], desc="Processing"):
        audio_path = os.path.join(args.input_dir, f"{id}.mp3")
        generate_spectograms(id, audio_path, args.output_dir, preprocessor, args.device)
