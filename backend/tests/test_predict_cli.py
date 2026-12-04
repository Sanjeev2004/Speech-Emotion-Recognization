"""CLI tests. The synthetic tone has no emotion label, so the emotion itself is not asserted."""
import io
import json

import numpy as np
import pytest
import soundfile as sf

from app.predict import main


EMOTIONS = ["neutral", "happy", "sad", "angry", "fear", "disgust"]


def _wav(seconds=1.0, sr=16000) -> bytes:
    buf = io.BytesIO()
    t = np.arange(int(sr * seconds)) / sr
    sf.write(buf, (0.2 * np.sin(2 * np.pi * 330 * t)).astype(np.float32), sr, format="WAV")
    return buf.getvalue()


def _assert_distribution(body: dict):
    assert body["emotion"] in EMOTIONS
    probs = body["probabilities"]
    assert set(probs) == set(EMOTIONS)
    assert all(v >= 0 for v in probs.values())
    assert abs(sum(probs.values()) - 1) < 1e-4
    assert body["label"] is None


def test_check_on_shipped_model(capsys):
    assert main(["--check", "--json"]) == 0
    body = json.loads(capsys.readouterr().out)
    assert body["model"] == "bilstm__cremad"
    assert body["synthetic_check"] is True
    _assert_distribution(body)
    assert "test_uar" not in body  # a single file must not be reported as the test score


def test_check_text_mentions_it_is_not_a_score(capsys):
    assert main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "no emotion label" in out
    assert "not the test set" in out
    assert "UAR" in out


def test_file_roundtrip(tmp_path, capsys):
    path = tmp_path / "tone.wav"
    path.write_bytes(_wav())
    assert main([str(path), "--json"]) == 0
    body = json.loads(capsys.readouterr().out)
    assert not body.get("synthetic_check")
    assert body["emotion"] in EMOTIONS
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-4


def test_missing_file():
    assert main(["/tmp/does-not-exist-ser.wav"]) == 2


def test_too_short(tmp_path, capsys):
    path = tmp_path / "short.wav"
    path.write_bytes(_wav(seconds=0.1))
    assert main([str(path)]) == 3
    assert "too short" in capsys.readouterr().err.lower()


def test_requires_one_input():
    with pytest.raises(SystemExit):
        main([])
    with pytest.raises(SystemExit):
        main(["--check", "also-a-file.wav"])
