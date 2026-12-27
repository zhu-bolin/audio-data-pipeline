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
- **Quality control.** Flags clips with the wrong length, non-finite samples, clipping, near-silence, or a dead channel. It wouldn't notice a missing channel, because it compares the channel count with the clip itself.
- **Catalog.** SQLAlchemy models (`runs`, `sources`, `rooms`, `clips`) work unchanged on PostgreSQL or SQLite, so you can query the dataset ("train clips with SNR < 10 dB in rooms with RT60 > 0.5 s").
- **Splits by room.** Train/val/test is assigned **per room**, not per clip, so test rooms are acoustic environments the model never saw. Recordings aren't kept apart, so one can turn up in two splits, in different rooms.
- **Reproducibility.** One seed drives everything, and the run's config is stored with its clips. This holds within one version of the code: adding `--workers` changed the order of the random draws, so the same seed gives different rooms than it did before.

## Run it

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m audiopipe.pipeline --out data --n-rooms 20 --clips-per-room 3
PYTHONPATH=src python -m pytest -q
```

With your own recordings and PostgreSQL:

```bash
PYTHONPATH=src python -m audiopipe.pipeline --input-dir ~/datasets/ESC-50/audio \
  --db-url postgresql+psycopg2://user:password@localhost/audio --n-rooms 200 --workers 4
```

Keep the `+psycopg2` part. `requirements.txt` installs psycopg2, but SQLAlchemy 2.1 looks for psycopg 3 without it. `--workers` simulates rooms in several processes, and the same seed gives the same clips with any number of them.

The early history holds generated audio, so a full clone is about 250 MB. `git clone --depth 1` skips it.

Example output (60 clips, 20 rooms, about 12 s on a laptop-class CPU):

```
 clips: 60   rooms: 20   passed_qc: 60
splits: {'train': 42, 'val': 6, 'test': 12}
max_snr_error_db: 0.0
mean_rt60_error_s: 0.159
```

## A finding worth knowing

Rooms are configured with Sabine's formula to hit a target RT60, but the RT60 measured from the simulated impulse responses misses the target, by about 0.16 s on average (mean absolute error). In the ESC-50 run below, 42 of the 50 rooms measured above the target and 8 below. Two things pull in opposite directions:

- **The formula makes the echoes too long.** Sabine assumes a perfectly diffuse sound field, which shoebox image-source simulation doesn't produce.
- **The simulation makes some of them too short.** It stops after 40 reflections (`max_order` in `simulate.py`), and 38 of the 50 rooms need more than that to fade out. That includes 7 of the 8 rooms below the target. The eighth misses by 0.01 s.

Rebuilding the same 50 rooms without that limit puts 48 above the target and 1 below, and the average miss grows to 0.30 s.

The labels still match the audio, because each RT60 is measured from the impulse response that made the clip. That's why the catalog stores both values and uses the **measured** RT60 as the label. Training on the target value would teach a model the wrong thing. The clips themselves do fade sooner than they should in those 38 rooms, by 0.2 s on average.

## Ideas to extend

- Snowflake or S3 backends for the catalog and audio files
- Real room impulse responses (e.g. from public RIR datasets) alongside simulated ones
- A small baseline model: predict azimuth from the log-mel features of the 4 channels

## Results on ESC-50

Ran on the ESC-50 environmental sound dataset (2,000 clips, 50 classes) with the first version of the code, on Oct 25, 2026:
50 rooms × 4 clips = 200 multichannel clips, 2 s each at 16 kHz, in 30.5 s on a Windows laptop.

- 200/200 clips passed QC
- SNR error: 0.0 dB (noise scaled exactly to target)
- Mean absolute RT60 error: 0.165 s, close to the 0.155 s that version gave on synthetic sources
- Room-level splits: 140 train / 24 val / 36 test
- 6 of the 192 recordings used ended up in more than one split

The current version draws different rooms from the same seed, with a 0.157 s error.

[ESC-50](https://github.com/karolpiczak/ESC-50) is by Karol J. Piczak, CC BY-NC 3.0. The repo doesn't include it, but early commits hold clips made from it.
