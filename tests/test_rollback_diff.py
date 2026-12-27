import json
import struct

import numpy as np

import rollback_diff as rd


def _ckpt(path, w, epoch, v=None):
    n = len(w)
    header = json.dumps({"epoch": epoch, "widths": [8], "has_best_state": [False], "spectral_sizes": [],
                         "optimizer": {"lr": [1e-3, 1e-3]}}).encode()
    body = np.asarray(w, "<f4").tobytes() + np.zeros(n, "<f4").tobytes() + np.asarray(v if v is not None else np.ones(n), "<f4").tobytes()
    path.write_bytes(rd.MAGIC + struct.pack("<Q", len(header)) + header + body)


def test_the_change_is_found_where_it_was_made(tmp_path):
    rng = np.random.default_rng(0)
    w = rng.normal(size=1000).astype("f4")
    d = w.copy(); d[123] += 5.0; d[7] += 0.01
    _ckpt(tmp_path / "res.ckpt", w, 27); _ckpt(tmp_path / "div.ckpt", d, 33)
    r = rd.compare(rd.load(tmp_path / "div.ckpt"), rd.load(tmp_path / "res.ckpt"), top=2)
    assert (r["epoch_diverged"], r["epoch_restored"], r["n"]) == (33, 27, 1000)
    assert r["worst"][0]["index"] == 123 and abs(r["worst"][0]["change"] - 5.0) < 1e-5
    assert r["top1pct_share"] > 0.99 and r["nonfinite"] == 0


def test_a_nonfinite_weight_is_counted(tmp_path):
    w = np.ones(100, "f4"); d = w.copy(); d[3] = np.inf
    _ckpt(tmp_path / "res.ckpt", w, 1); _ckpt(tmp_path / "div.ckpt", d, 2)
    assert rd.compare(rd.load(tmp_path / "div.ckpt"), rd.load(tmp_path / "res.ckpt"))["nonfinite"] == 1
