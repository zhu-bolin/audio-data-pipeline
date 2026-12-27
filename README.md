# audio-data-pipeline

A reproducible pipeline that turns dry audio into a labeled, multichannel training set for audio ML experiments: it simulates rooms and microphone arrays, augments the results, extracts features, runs quality checks, and catalogs everything in a relational database.

```
dry sources ──► room simulation ──► augmentation ──► QC + features ──► catalog (PostgreSQL / SQLite)
 (files or        (pyroomacoustics,     (colored noise at     (log-mel, MFCC,       runs, sources,
  synthetic)       4-mic arrays)         target SNR, gain,     clipping/silence/     rooms, clips
                                         peak limiting)        dead-channel checks)  + .wav / .npy files
```

## What it does

- **Sources.** Loads any folder of recordings (ESC-50, UrbanSound8K, LibriSpeech), or generates four synthetic test signals (harmonic tone, log sweep, noise bursts, speech-like modulated noise) so it runs with no downloads.
- **Room simulation.** Samples box-shaped rooms (3–10 m by 3–8 m, 2.5–3.5 m high, target RT60 0.2–0.8 s), places a 4-mic circular or linear array at table height and a talker at least 1 m away, and simulates reverberant multichannel audio with the image source method.
- **Labels.** Each clip records direction of arrival (azimuth), source distance, and **measured** RT60, which are the targets for tasks like source localization, dereverberation, and room-acoustics estimation.
- **Augmentation.** Adds white, pink, or brown noise scaled to an exact target SNR (0–30 dB), applies random gain, and peak-limits to prevent clipping. Every parameter is stored.
- **Quality control.** Flags clips with a missing or extra channel, the wrong length, non-finite samples, clipping, near-silence, or a dead channel. The number of channels to expect comes from the microphone array. A clip that fails is still cataloged, with the reasons.
- **Catalog.** SQLAlchemy models (`runs`, `sources`, `rooms`, `clips`) work unchanged on PostgreSQL or SQLite, so you can query the dataset ("train clips with SNR < 10 dB in rooms with RT60 > 0.5 s").
- **Splits by room and by recording.** Train/val/test is assigned **per room**, not per clip, so test rooms are acoustic environments the model never saw. With your own recordings, each recording also belongs to one split, so test sounds are new too. The four synthetic signals can't be divided that way, so they're split by room only. `--split-by` changes it.
- **Reproducibility.** One seed drives everything. The settings, the simulation version and the library versions are stored with each run in the catalog, and in a `run001.json` next to the audio. The simulation version goes up whenever the same seed would give different clips. It's at 2, because adding `--workers` changed the order of the random draws.

## Run it

Python 3.11 or newer.

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m audiopipe.pipeline --out data --n-rooms 20 --clips-per-room 3
pytest -q
```

In PowerShell, set `$env:PYTHONPATH = "src"` first and leave out the `PYTHONPATH=src` prefix. `requirements.txt` has minimum versions; `requirements-lock.txt` has the exact ones behind the December results (Python 3.13).

With your own recordings and PostgreSQL:

```bash
PYTHONPATH=src python -m audiopipe.pipeline --input-dir ~/datasets/ESC-50/audio \
  --db-url postgresql+psycopg2://user:password@localhost/audio --n-rooms 200 --workers 4
```

Keep the `+psycopg2` part. `requirements.txt` installs psycopg2, but SQLAlchemy 2.1 looks for psycopg 3 without it. `--workers` simulates rooms in several processes, and the same seed gives the same clips with any number of them.

The early history holds generated audio, so a full clone is about 250 MB. `git clone --depth 1` skips it.

Example output (60 clips, 20 rooms, about 12 s on a laptop-class CPU):

```
             clips: 60
             rooms: 20
         passed_qc: 60
            splits: {'test': 12, 'train': 42, 'val': 6}
        recordings: 4
 shared_recordings: 4
   rooms_cut_short: 18
  max_snr_error_db: 0.0
 mean_rt60_error_s: 0.159
```

`shared_recordings` counts recordings used in more than one split, `rooms_cut_short` counts rooms that needed more reflections than the limit allows, and `mean_rt60_error_s` is a mean absolute error.

## A finding worth knowing

Rooms are configured with Sabine's formula to hit a target RT60, but the RT60 measured from the simulated impulse responses misses it. In the original ESC-50 run below, the mean absolute error was 0.165 s, and 42 of the 50 rooms measured above the target and 8 below. Two things pull in opposite directions:

- **The formula makes the echoes too long.** Sabine assumes a perfectly diffuse sound field, which shoebox image-source simulation doesn't produce.
- **The simulation makes some of them too short.** By default it stops after 40 reflections, and 38 of the 50 rooms need more than that to fade out. That includes six of the eight rooms below the target. The other two miss by 0.01 s or less.

The limit mostly hides the formula's error. `--max-order auto` simulates as many reflections as each room needs, and with it the mean absolute error doubles to 0.32 s, with 49 of 50 rooms above the target.

**It changes the label more than the sound.** With the same rooms, positions, recordings and noise, what the limit removes is about 41 dB quieter than the clip (median), and in 190 of 200 clips the added noise is louder than that. But RT60 is read from the full 60 dB of decay, so the measured value moves in 37 of the 50 rooms, by 0.26 s on average.

That's why the catalog stores both values and uses the **measured** RT60 as the label. Training on the target value would teach a model the wrong thing. To train on RT60 itself, use `--max-order auto` as well, so that no label depends on where the simulation stopped.

## Ideas to extend

- Snowflake or S3 backends for the catalog and audio files
- Real room impulse responses (e.g. from public RIR datasets) alongside simulated ones
- A small baseline model: predict azimuth from the log-mel features of the 4 channels

## Results on ESC-50

Three runs on the ESC-50 environmental sound dataset (2,000 clips, 50 classes). Each one makes 50 rooms × 4 clips = 200 four-channel clips, 2 s each at 16 kHz. All 200 passed the checks every time, with 140 clips in train, 24 in val and 36 in test.

| Run | Code | Reflections | Mean absolute RT60 error | Rooms above / below target | Recordings in more than one split | Results |
|---|---|---|---:|---:|---:|---|
| Oct 25, 2026 (original) | 0.1.0 | up to 40 | 0.165 s | 42 / 8 | 9 of 187 | [file](results/esc50-2026-10-25-original.json) |
| Dec 27, 2026 | 0.2.0 | up to 40 | 0.157 s | 42 / 8 | 0 of 183 | [file](results/esc50-limit-40.json) |
| Dec 27, 2026 | 0.2.0 | as many as needed | 0.318 s | 49 / 1 | 0 of 183 | [file](results/esc50-no-limit.json) |

- **The original run stays as it was, shared recordings included.** Its rooms never cross the splits, but its recordings do, so it isn't free of train-test leakage. It can be reproduced: the first version of the code with seed 0 gives the same 200 clips, labels and RT60 values.
- **The error isn't a quality score.** It says how far Sabine's formula lands from the simulated room.
- **The two December runs differ only in the reflection limit.** They took 11 s and 37 s with two workers.

**What separating the recordings changes.** ESC-50 cuts several clips from some recordings, so "a different file" isn't always a different recording. In the original run, 9 of the 187 recordings were used in more than one split, and 4 of the 36 test clips came from a recording that was also in training. Now each recording belongs to one split. No file is dropped: training rooms draw from 1,377 files, validation rooms from 322 and test rooms from 298, and every split still has at least 49 of the 50 sound classes. The test is a slightly harder one, because both the room and the sound are new to the model.

To repeat the December runs:

```bash
git clone --depth 1 https://github.com/karolpiczak/ESC-50     # 770 MB of audio
PYTHONPATH=src python -m audiopipe.pipeline --input-dir ESC-50/audio --out data_esc50 --n-rooms 50 --clips-per-room 4 --workers 2
PYTHONPATH=src python scripts/summarize_run.py data_esc50/catalog.db
```

Add `--max-order auto` for the third row. For the original run, check out `d48b65e` and leave out `--workers`.

[ESC-50](https://github.com/karolpiczak/ESC-50) is by Karol J. Piczak, CC BY-NC 3.0. The repo doesn't include it, but early commits hold clips made from it.
