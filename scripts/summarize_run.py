"""Summarize one run from its catalog, room by room. The files in results/ come from here.

    PYTHONPATH=src python scripts/summarize_run.py data/catalog.db > summary.json

The October 2026 catalog was committed once and can still be read from the history:

    git show 28ded84:data_esc50/catalog.db > october.db
"""
import argparse
import json
import sqlite3

from audiopipe import simulate
from audiopipe.sources import recording_id


def summarize(db: str, run_id: int) -> dict:
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    run = con.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    config = json.loads(run["config"])
    config.pop("input_dir", None)  # a path on someone's computer
    limit = config.get("max_order", 40)  # version 0.1.0 always stopped at 40 and didn't record it

    rooms, miss = [], []
    for r in con.execute("""SELECT r.*, c.split, COUNT(*) AS clips, AVG(c.rt60_measured) AS measured
                            FROM rooms r JOIN clips c ON c.room_id = r.id
                            WHERE r.run_id = ? GROUP BY r.id ORDER BY r.id""", (run_id,)):
        dims = (r["dim_x"], r["dim_y"], r["dim_z"])
        needed = simulate.reflections_needed(r["rt60_target"], dims)
        miss.append(r["measured"] - r["rt60_target"])
        rooms.append({"dims_m": dims, "split": r["split"], "clips": r["clips"], "reflections_needed": needed,
                      "cut_short": limit is not None and needed > limit,
                      "rt60_target_s": r["rt60_target"], "rt60_measured_s": round(r["measured"], 3)})

    files, recordings = {}, {}
    clips = con.execute("""SELECT s.name, c.split, c.passed_qc FROM clips c JOIN sources s ON s.id = c.source_id
                           WHERE c.run_id = ?""", (run_id,)).fetchall()
    for c in clips:
        files.setdefault(c["name"], set()).add(c["split"])
        recordings.setdefault(recording_id(c["name"]), set()).add(c["split"])
    in_training = {r for r, splits in recordings.items() if "train" in splits}
    return {
        "started_at": run["started_at"][:19], "seed": run["seed"], "config": config,
        "clips": len(clips), "passed_qc": sum(c["passed_qc"] for c in clips),
        "splits": {s: sum(c["split"] == s for c in clips) for s in ("train", "val", "test")},
        "rt60_mean_absolute_error_s": round(sum(map(abs, miss)) / len(miss), 3),
        "rooms_longer_than_target": sum(m > 0 for m in miss),
        "rooms_shorter_than_target": sum(m < 0 for m in miss),
        "rooms_cut_short": sum(r["cut_short"] for r in rooms),
        "files_used": len(files), "files_in_two_splits": sum(len(s) > 1 for s in files.values()),
        "recordings_used": len(recordings),
        "recordings_in_two_splits": sum(len(s) > 1 for s in recordings.values()),
        "test_clips_with_a_training_recording": sum(
            c["split"] == "test" and recording_id(c["name"]) in in_training for c in clips),
        "rooms": rooms,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("db")
    parser.add_argument("--run", type=int, default=1)
    args = parser.parse_args()
    text = json.dumps(summarize(args.db, args.run), indent=2)
    # One room per line keeps the file readable
    head, rooms = text.split('"rooms": [')
    lines = [json.dumps(r) for r in json.loads("[" + rooms.rsplit("]", 1)[0] + "]")]
    print(head + '"rooms": [\n    ' + ",\n    ".join(lines) + "\n  ]\n}")
