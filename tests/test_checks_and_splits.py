"""Quality checks."""
import numpy as np
import pytest
from sqlalchemy import select

from audiopipe import features, simulate
from audiopipe.db import Clip, get_session
from audiopipe.pipeline import run

SR, N = 16000, 1600


def good_clip(n_mics=4, n=N):
    return np.random.default_rng(0).normal(0, 0.1, (n_mics, n)).astype(np.float32)


# ---------- quality checks ----------

def test_a_good_clip_passes():
    assert features.quality_checks(good_clip(), SR, N, 4) == []


@pytest.mark.parametrize("shape", [(3, N), (5, N), (1, N), (0, N), (4, N - 1), (4, N + 1), (4, 0), (N,)],
                         ids=["missing channel", "extra channel", "mono", "no channels", "too short", "too long",
                              "empty", "not multichannel"])
def test_wrong_shape_is_reported(shape):
    x = np.random.default_rng(0).normal(0, 0.1, shape).astype(np.float32)
    assert any("shape" in p for p in features.quality_checks(x, SR, N, 4))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_non_finite_audio_is_reported(value):
    x = good_clip()
    x[2, 100] = value
    assert features.quality_checks(x, SR, N, 4) == ["non-finite samples"]


def test_dead_channel_clipping_and_silence_are_reported():
    dead, loud = good_clip(), good_clip()
    dead[1] = 0
    loud[0, 0] = 1.0
    assert features.quality_checks(dead, SR, N, 4) == ["dead channel"]
    assert features.quality_checks(loud, SR, N, 4) == ["clipping"]
    assert "near-silent" in features.quality_checks(good_clip() * 1e-4, SR, N, 4)


@pytest.mark.parametrize("array_type", ["circular4", "linear4"])
def test_every_array_has_the_microphones_it_is_listed_with(array_type):
    spec = simulate.RoomSpec((5.0, 4.0, 3.0), 0.3, (2.0, 2.0, 1.0), (4.0, 3.0, 1.5), array_type)
    assert simulate.mic_positions(spec).shape == (3, spec.n_mics)


def break_the_simulator(monkeypatch, damage):
    """Make the simulation return damaged audio, as a bug or a changed library might."""
    real = simulate.simulate

    def broken(*args, **kwargs):
        wet, rt60 = real(*args, **kwargs)
        return damage(wet), rt60
    monkeypatch.setattr(simulate, "simulate", broken)


@pytest.mark.parametrize("damage", [lambda x: x[:3], lambda x: np.vstack([x, x[:1]]), lambda x: x[:, :-10]],
                         ids=["missing channel", "extra channel", "too short"])
def test_the_pipeline_fails_a_clip_that_does_not_match_its_array(monkeypatch, tmp_path, damage):
    break_the_simulator(monkeypatch, damage)
    s = run(out_dir=str(tmp_path), n_rooms=1, clips_per_room=1, seed=7)
    assert s["passed_qc"] == 0
    clip = get_session(s["db_url"]).scalars(select(Clip)).one()
    assert clip.qc_issues[0].startswith("shape")


def test_the_pipeline_records_non_finite_audio_instead_of_crashing(monkeypatch, tmp_path):
    def damage(x):
        x = x.copy()
        x[0, 5] = np.nan
        return x
    break_the_simulator(monkeypatch, damage)
    s = run(out_dir=str(tmp_path), n_rooms=1, clips_per_room=2, seed=7)
    assert s["clips"] == 2 and s["passed_qc"] == 0
    clip = get_session(s["db_url"]).scalars(select(Clip)).first()
    assert clip.qc_issues == ["non-finite samples"] and clip.features_path is None
