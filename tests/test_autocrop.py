import numpy as np
import pandas as pd

from pupil_platform.autocrop import EYELID, PUPIL, crop_from_probe, low_confidence_frames

POS = {"leftpupil": (745, 305), "dorsalpupil": (756, 296), "rightpupil": (767, 305), "ventralpupil": (756, 313),
       "lefteyelid": (678, 308), "dorsaleyelid": (757, 272), "righteyelid": (823, 299), "ventraleyelid": (755, 348),
       "nose": (169, 443)}


def probe(n=64, lik=1.0, nose_lik=1.0, seed=0):
    rng = np.random.default_rng(seed)
    d = {}
    for p, (x, y) in POS.items():
        d[f"{p}_x"] = x + rng.normal(0, 1, n)
        d[f"{p}_y"] = y + rng.normal(0, 1, n)
        d[f"{p}_likelihood"] = np.full(n, nose_lik if p == "nose" else lik)
    return pd.DataFrame(d)


def test_crop_centres_on_pupil_and_fits_the_eye():
    r = crop_from_probe(probe(), 1280, 1024)
    x0, y0, w, h = r["crop"]
    assert (w, h) == (400, 320)
    assert abs(x0 + w / 2 - 756) <= 2 and abs(y0 + h / 2 - 305) <= 2
    for p in PUPIL + EYELID:
        x, y = POS[p]
        assert x0 <= x < x0 + w and y0 <= y < y0 + h
    assert not (x0 <= POS["nose"][0] < x0 + w)  # the nose is outside: expected for an eye camera


def test_crop_is_clamped_to_the_frame():
    p = probe()
    for c in p.columns:
        if c.endswith("_x"):
            p[c] -= 700  # eye near the left edge
    x0, y0, w, h = crop_from_probe(p, 1280, 1024)["crop"]
    assert x0 == 0 and w == 400


def test_crop_grows_for_a_large_eye():
    p = probe()
    p["lefteyelid_x"] -= 200
    p["righteyelid_x"] += 200
    x0, y0, w, h = crop_from_probe(p, 1280, 1024)["crop"]
    assert w > 400 and x0 <= POS["lefteyelid"][0] - 200 and x0 + w > POS["righteyelid"][0] + 200


def test_no_crop_when_pupil_not_found():
    r = crop_from_probe(probe(lik=0.3), 1280, 1024)
    assert r["crop"] is None and "full frame" in r["reason"]


def test_low_confidence_ignores_landmarks_outside_the_crop():
    lm = probe(n=100, nose_lik=0.02)
    lm.loc[5, "dorsalpupil_likelihood"] = 0.2
    crop = crop_from_probe(probe(), 1280, 1024)["crop"]
    with_crop = low_confidence_frames(lm, 0.6, crop)
    assert with_crop["frames"] == 1 and "nose" in with_crop["landmarks_ignored"]
    no_crop = low_confidence_frames(lm, 0.6, None)
    assert no_crop["frames"] == 100  # full frame: the nose counts
