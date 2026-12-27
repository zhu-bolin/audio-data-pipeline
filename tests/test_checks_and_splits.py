"""Quality checks, the reflection limit, and keeping recordings apart."""
import json

import numpy as np
import pytest
import soundfile as sf
from sqlalchemy import select

from audiopipe import features, pipeline, simulate, sources
from audiopipe.db import Clip, Run, get_session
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


# ---------- reflection limit ----------

LIVELY = simulate.RoomSpec((3.0, 3.0, 2.5), 0.6, (1.0, 1.0, 1.0), (2.2, 2.2, 1.5), "circular4")


def test_the_limit_cuts_the_echo_short_and_lifting_it_does_not():
    click = np.zeros(N, dtype=np.float32)
    click[0] = 1.0
    needed = simulate.reflections_needed(LIVELY.rt60_target, LIVELY.dims)
    assert needed > simulate.DEFAULT_MAX_ORDER
    limited = simulate.simulate(click, SR, LIVELY)[1]
    full = simulate.simulate(click, SR, LIVELY, max_order=None)[1]
    beyond = simulate.simulate(click, SR, LIVELY, max_order=needed)[1]
    assert limited < full - 0.05
    assert beyond == full


def test_a_run_says_how_it_was_made(tmp_path):
    s = run(out_dir=str(tmp_path), n_rooms=2, clips_per_room=1, seed=1, max_order=12)
    manifest = json.loads((tmp_path / "run001.json").read_text())
    stored = get_session(s["db_url"]).scalars(select(Run)).one()
    assert manifest["config"] == stored.config and manifest["seed"] == stored.seed == 1
    assert stored.config["max_order"] == 12
    assert stored.config["simulation_version"] == simulate.SIMULATION_VERSION
    assert {"audiopipe", "pyroomacoustics", "numpy"} <= set(stored.config["versions"])
    assert manifest["summary"]["rooms_cut_short"] == s["rooms_cut_short"] == 2


def test_the_default_run_is_the_same_dataset_as_before(tmp_path):
    """These values come from version 0.1.0. If they move, raise SIMULATION_VERSION."""
    s = run(out_dir=str(tmp_path), n_rooms=2, clips_per_room=2, seed=3)
    clips = get_session(s["db_url"]).scalars(select(Clip).order_by(Clip.id)).all()
    assert [c.source.name for c in clips] == ["noise_bursts", "speechlike", "speechlike", "harmonic"]
    assert [c.azimuth_deg for c in clips] == [345.72, 267.4, 84.19, 322.55]
    assert [c.rt60_measured for c in clips] == pytest.approx([0.531, 0.538, 0.762, 0.741], abs=0.02)


# ---------- keeping recordings apart ----------

@pytest.fixture
def esc50_like(tmp_path):
    """20 files cut from 12 recordings, named the way ESC-50 names them."""
    folder = tmp_path / "audio"
    folder.mkdir()
    rng = np.random.default_rng(0)
    for r in range(12):
        for take in "ABC"[: 1 + (r % 3 == 0) + (r % 3 == 1)]:
            sf.write(folder / f"{1 + r % 5}-{1000 + r}-{take}-{r % 4}.wav", rng.normal(0, 0.1, SR), SR)
    return folder


def test_files_cut_from_one_recording_are_recognized():
    assert sources.recording_id("1-100210-A-36") == sources.recording_id("1-100210-B-36") == "100210"
    assert sources.recording_id("my_door_slam") == "my_door_slam"


def test_no_recording_is_heard_in_two_splits(esc50_like, tmp_path):
    s = run(out_dir=str(tmp_path / "out"), input_dir=str(esc50_like), n_rooms=16, clips_per_room=3, seed=0)
    assert set(s["splits"]) == {"train", "val", "test"}
    heard_in = {}
    for clip in get_session(s["db_url"]).scalars(select(Clip)):
        recording = clip.source.name.split("-")[1]
        heard_in.setdefault(recording, set()).add(clip.split)
    assert all(len(splits) == 1 for splits in heard_in.values()), heard_in
    assert s["shared_recordings"] == 0


def test_separating_recordings_drops_no_file(esc50_like):
    srcs = sources.load_directory(esc50_like, SR, 1.0)
    pools = pipeline.split_recordings(srcs, seed=0)
    assert sorted(i for pool in pools.values() for i in pool) == list(range(len(srcs)))


def test_too_few_recordings_is_an_error_not_an_empty_split(tmp_path):
    with pytest.raises(SystemExit, match="--split-by room"):
        run(out_dir=str(tmp_path), n_rooms=2, clips_per_room=1, split_by="room+recording")
