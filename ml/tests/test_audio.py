"""Front-end locks. These do not measure emotion accuracy."""
import json

import numpy as np
import pandas as pd
import soundfile as sf

from ser import audio_features as af
from ser.datasets import build_manifest, speaker_split
from ser.features import STATS_VERSION, build_cache, feature_stamp


def test_logmel_regression_lock():
    """Fixed input -> fixed log-mel. This is the front-end the exported BiLSTM saw."""
    rng = np.random.default_rng(0)
    wave = (rng.standard_normal(22050) * 0.05).astype(np.float32)
    feat = af.logmel_features(af.preprocess_waveform(wave, 22050))
    assert feat.shape == (1, af.N_MELS, af.N_FRAMES)
    assert abs(float(feat.mean())) < 1e-4
    assert abs(float(feat.std()) - 1.0) < 1e-4
    assert abs(float(feat[0, 0, 0]) - -0.7175748) < 1e-4
    assert abs(float(feat[0, 32, 150]) - 1.5377643) < 1e-4
    assert abs(float(feat.min()) - -0.7175748) < 1e-4
    assert abs(float(feat.max()) - 1.7019621) < 1e-4


def test_short_clip_inference_matches_training_preprocess():
    rng = np.random.default_rng(1)
    audio = (rng.standard_normal(16000) * 0.05).astype(np.float32)
    train = af.preprocess_waveform(audio, 16000)
    windows = af.split_into_clips(audio, 16000)
    assert len(windows) == 1
    assert np.allclose(train, windows[0])


def test_speaker_split_keeps_actors_apart():
    rows = []
    for actor in range(24):
        for clip in range(3):
            rows.append({
                "path": f"{actor}_{clip}.wav",
                "emotion": "happy",
                "speaker": f"ravdess_{actor:02d}",
                "dataset": "ravdess",
            })
    out = speaker_split(pd.DataFrame(rows), seed=42)
    assert (out.groupby("speaker")["split"].nunique() == 1).all()
    counts = out.groupby("split")["speaker"].nunique()
    assert set(counts.index) == {"train", "val", "test"}
    assert int(counts.sum()) == 24
    assert int(counts["test"]) == 4 and int(counts["val"]) == 4


def test_cache_key_records_feature_stamp(tmp_path):
    sr = 16000
    tone = (0.1 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)).astype(np.float32)
    folder = tmp_path / "cremad"
    folder.mkdir()
    sf.write(folder / "1001_DFA_HAP_XX.wav", tone, sr)
    df = build_manifest(cremad_dir=folder)
    build_cache(df, tmp_path / "cache", n_jobs=1)
    cache_dir = next((tmp_path / "cache").iterdir())
    assert feature_stamp() in cache_dir.name
    info = json.loads((cache_dir / "info.json").read_text())
    assert info["feature_stamp"] == feature_stamp()
    assert info["stats_dim"] == 208
    assert "mfcc40" in STATS_VERSION
