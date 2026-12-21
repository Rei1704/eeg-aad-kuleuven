"""Loading and preprocessing for the KU Leuven auditory attention detection dataset.

Follows the authors' reference pipeline (preprocess_data.m on Zenodo) as closely as
is practical in Python:

* Speech envelope: resample audio to 8 kHz, gammatone filterbank with centre
  frequencies spaced 1.5 ERB apart between 150 and 4000 Hz, power law (|x|^0.6)
  on each subband, sum over subbands, resample to 128 Hz.
* EEG: re-reference to Cz (channel 48), as in the reference script.
* Linear model branch: EEG and envelope band passed 1 to 9 Hz, then 32 Hz.
* CNN branch: EEG band passed 1 to 31 Hz, then 64 Hz.

Differences from the reference script: scipy's gammatone filters are used instead
of AMToolbox (bandwidth is the standard 1 ERB instead of 1.5 ERB), and filtering
uses zero phase Butterworth filters instead of the original FIR design.

Envelopes are always taken from the "dry" version of each stimulus, as the
dataset README recommends, also for trials presented in the HRTF condition.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import scipy.io as sio
from scipy.io import wavfile
from scipy.signal import butter, gammatone, lfilter, resample_poly, sosfiltfilt

EEG_FS = 128
CZ_INDEX = 47  # channel 48 in 1 based MATLAB indexing


@dataclass
class Trial:
    subject: int
    trial_id: int
    part: int  # story part 1..4; repetition trials reuse audio from the same part
    experiment: int
    condition: str  # 'hrtf' or 'dry'
    attended_ear: str  # 'L' or 'R'
    eeg_lin: np.ndarray  # (T32, 64) EEG for the linear model, 1-9 Hz, 32 Hz
    env_att: np.ndarray  # (T32,) attended envelope, 1-9 Hz, 32 Hz
    env_unatt: np.ndarray  # (T32,) unattended envelope
    eeg_cnn: np.ndarray  # (T64, 64) EEG for the CNN, 1-31 Hz, 64 Hz


def erb_number(f):
    return 21.4 * np.log10(1 + 0.00437 * f)


def erb_number_inv(e):
    return (10 ** (e / 21.4) - 1) / 0.00437


def gammatone_centres(fmin=150.0, fmax=4000.0, spacing=1.5):
    e = np.arange(erb_number(fmin), erb_number(fmax) + 1e-9, spacing)
    return erb_number_inv(e)


def powerlaw_envelope(audio: np.ndarray, fs: int, out_fs: int = EEG_FS) -> np.ndarray:
    """Subband power law envelope (Biesmans et al. 2016) at out_fs."""
    audio = audio.astype(np.float64)
    audio = resample_poly(audio, 8000, fs)
    env = np.zeros_like(audio)
    for fc in gammatone_centres():
        b, a = gammatone(fc, "iir", fs=8000)
        env += np.abs(lfilter(b, a, audio)) ** 0.6
    return resample_poly(env, out_fs, 8000)


def bandpass(x, lo, hi, fs, order=4):
    sos = butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=0)


class EnvelopeCache:
    def __init__(self, stim_dir: str):
        self.stim_dir = stim_dir
        self._cache: dict[str, np.ndarray] = {}

    def get(self, wav_name: str) -> np.ndarray:
        # always use the dry version of the stimulus
        name = wav_name.replace("_hrtf", "_dry")
        if name not in self._cache:
            fs, audio = wavfile.read(os.path.join(self.stim_dir, name))
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            self._cache[name] = powerlaw_envelope(audio, fs)
        return self._cache[name]


def preprocess_subject(mat_path: str, envs: EnvelopeCache, subject: int) -> list[Trial]:
    m = sio.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    out = []
    for t in m["trials"]:
        assert int(t.FileHeader.SampleRate) == EEG_FS
        eeg = np.asarray(t.RawData.EegData, dtype=np.float64)
        eeg = eeg - eeg[:, [CZ_INDEX]]
        n = eeg.shape[0]

        left = envs.get(t.stimuli[0])[:n]
        right = envs.get(t.stimuli[1])[:n]
        assert len(left) == n and len(right) == n, "audio shorter than EEG"
        att, unatt = (left, right) if t.attended_ear == "L" else (right, left)

        # linear branch: 1-9 Hz, 32 Hz
        eeg_lin = bandpass(eeg, 1, 9, EEG_FS)[::4]
        env_a = bandpass(att, 1, 9, EEG_FS)[::4]
        env_u = bandpass(unatt, 1, 9, EEG_FS)[::4]
        # CNN branch: 1-31 Hz, 64 Hz
        eeg_cnn = bandpass(eeg, 1, 31, EEG_FS)[::2]

        out.append(
            Trial(
                subject=subject,
                trial_id=int(t.TrialID),
                part=(int(t.part) - 1) % 4 + 1,
                experiment=int(t.experiment),
                condition=str(t.condition),
                attended_ear=str(t.attended_ear),
                eeg_lin=eeg_lin.astype(np.float32),
                env_att=env_a.astype(np.float32),
                env_unatt=env_u.astype(np.float32),
                eeg_cnn=eeg_cnn.astype(np.float32),
            )
        )
    return out


def save_subject(trials: list[Trial], path: str):
    d = {}
    for i, t in enumerate(trials):
        for k, v in t.__dict__.items():
            d[f"{i}__{k}"] = v
    np.savez(path, n=len(trials), **d)


def load_subject(path: str) -> list[Trial]:
    z = np.load(path, allow_pickle=False)
    trials = []
    for i in range(int(z["n"])):
        kw = {}
        for k in Trial.__dataclass_fields__:
            v = z[f"{i}__{k}"]
            kw[k] = v.item() if v.ndim == 0 else v
        trials.append(Trial(**kw))
    return trials


def load_all(cache_dir: str, subjects=range(1, 17)) -> dict[int, list[Trial]]:
    return {s: load_subject(os.path.join(cache_dir, f"S{s}.npz")) for s in subjects}
