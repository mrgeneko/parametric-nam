"""Build a fixed set of equal-window comparison references for the 7-knob JCM900 dataset.

Writes y_NNN.wav (the reference audio for combo idx NNN) and data.json with PASSES random windows
per combo, for tools/compare_grid.py. Pairing is by params.csv idx: outputs.npy row i is the audio
for idx i, and params.csv is in completion order, so rows are sorted by idx before use. (An earlier
version paired knobs with CSV position and scored ~0.8 against models that score ~0.02 on the
trainer's own windows.)

Paths are scratch locations on the training machine; edit SRC/REF/INPUT for another dataset.
"""
import csv, json, os
import numpy as np, soundfile as sf
SRC = os.path.expanduser("~/work/tmp/jcm900_7k/dataset")
REF = os.path.expanduser("~/work/tmp/jcm900_7k/7knob_compare_windows")
INPUT = os.path.expanduser("~/work/tmp/jcm900_6k/refdir/input.wav")
KNOBS = ["Preamp Volume","Gain Sensitivity","Master Volume B","Treble","Bass","Presence","Middle"]
WIN, PRE, PASSES, SR = 1.5, 0.5, 4, 48000
os.makedirs(REF, exist_ok=True)
rows = sorted(csv.DictReader(open(os.path.join(SRC, "params.csv"))), key=lambda r: int(r["idx"]))
# params.csv is in completion order; outputs.npy row i is the audio for idx i (combine() sorts by path).
assert all(int(r["idx"]) == i for i, r in enumerate(rows)), "params.csv idx must be 0..N-1 in row order after sorting"
out = np.load(os.path.join(SRC, "outputs.npy"), mmap_mode="r")
assert out.shape[0] == len(rows) == 729, (out.shape, len(rows))
T = out.shape[1] / SR
rng = np.random.default_rng(60)
entries = []
for i, r in enumerate(rows):
    name = f"y_{i:03d}.wav"
    sf.write(os.path.join(REF, name), np.asarray(out[i], dtype=np.float32), SR, subtype="FLOAT")
    for _ in range(PASSES):
        start = float(rng.uniform(PRE, T - WIN))
        entries.append({"y_path": name, "params": {k: float(r[k]) for k in KNOBS},
                        "start_seconds": start, "stop_seconds": start + WIN,
                        "ny": None, "require_input_pre_silence": None})
    print("wrote", name, flush=True)
data = {"_notes": "7-knob validation windows from the jcm900_7k dataset; fixed-seed windows (not the trainer split)",
        "type": "parametric-validation", "common": {"x_path": "input.wav", "delay": 0},
        "train": [], "validation": entries, "allow_variable_validation_lengths": False}
json.dump(data, open(os.path.join(REF, "data.json"), "w"))
sf.write(os.path.join(REF, "input.wav"), sf.read(INPUT)[0], SR, subtype="FLOAT")
print("done", len(entries), "entries", flush=True)
