import numpy as np
import pandas as pd

from pupil_platform.io_landmarks import read_landmarks
from pupil_platform.io_matlab import read_matlab
from pupil_platform.pupil import lab_measures
from pupil_platform.session import load_session
from pupil_platform.synthetic import make_demo_session
from pupil_platform.trials import aligned_matrix


def _circle(n=20, r=10.0):
    d = {"frame": np.arange(n)}
    for bp, (x, y) in {"leftpupil": (90, 100), "rightpupil": (110, 100),
                       "dorsalpupil": (100, 90), "ventralpupil": (100, 110)}.items():
        d[f"{bp}_x"], d[f"{bp}_y"], d[f"{bp}_likelihood"] = np.full(n, x, float), np.full(n, y, float), np.ones(n)
    return pd.DataFrame(d)


def test_lab_measures_circle_and_blink():
    df = _circle()
    df.loc[5, "leftpupil_likelihood"] = 0.1
    g = lab_measures(df)
    assert g.blink_lab.sum() == 1 and g.blink_lab[5]
    assert np.isnan(g.diameter_lab_px[5])
    assert np.allclose(g.diameter_lab_px.drop(5), 20)
    assert np.allclose(g.X_Position_lab.drop(5), 100) and np.allclose(g.Y_Position_lab.drop(5), 100)


def test_lab_height_spline_when_one_vertical_point_missing():
    df = _circle(40)
    df.loc[20, "ventralpupil_likelihood"] = 0.1  # not a blink (left/right fine)
    g = lab_measures(df, median_frames=1)
    assert not g.blink_lab[20] and g.vertical_spline_filled[20]
    assert abs(g.diameter_lab_px[20] - 20) < 1e-6 and abs(g.Y_Position_lab[20] - 100) < 1e-6


def test_aligned_matrix_no_interpolation_over_gaps():
    t = np.arange(100) / 10.0
    v = np.arange(100, dtype=float)
    v[52] = np.nan
    m = aligned_matrix(v, t, np.array([5.0]), np.array([-0.1, 0.0, 0.2, 0.3]))
    assert m[0, 0] == 49 and m[0, 1] == 50 and np.isnan(m[0, 2]) and m[0, 3] == 53


def test_demo_session_roundtrip(tmp_path):
    f = make_demo_session(tmp_path / "demo")
    s = load_session(f)
    assert set(s.eyes) == {"left", "right"}
    info = read_matlab(s.stimulus_file)
    assert len(info.trials) == 12 and info.eye_times is not None
    assert abs(info.timestamp_rate_hz - 30.03) < 0.1
    assert len(read_landmarks(s.eyes["left"].landmarks)) == len(info.eye_times)


def test_eye_assignment_from_file_names(tmp_path):
    for n in ("exp.mat", "cam_left.mj2", "Mouse_R_eye.avi", "Mouse_right_landmarks.csv"):
        (tmp_path / n).write_bytes(b"")
    s = load_session(tmp_path)
    assert s.eyes["left"].video.name == "cam_left.mj2"
    assert s.eyes["right"].video.name == "Mouse_R_eye.avi"
    assert s.eyes["right"].landmarks.name == "Mouse_right_landmarks.csv"


def test_dlc_native_csv(tmp_path):
    cols = pd.MultiIndex.from_product([["scorer"], ["leftpupil", "rightpupil"], ["x", "y", "likelihood"]],
                                      names=["scorer", "bodyparts", "coords"])
    pd.DataFrame(np.arange(12, dtype=float).reshape(2, 6), columns=cols).to_csv(tmp_path / "v_DLC.csv")
    flat = read_landmarks(tmp_path / "v_DLC.csv")
    assert flat.rightpupil_y.tolist() == [4.0, 10.0]
