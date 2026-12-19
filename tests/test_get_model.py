from pupil_platform.get_model import _wanted, SHUFFLE


def test_get_model_selects_only_the_needed_files():
    base = "MousePupil-SchroederLab-2023-08-02/MousePupil-SchroederLab-2023-08-02_upload/dlc-models/iteration-0/"
    keep = {
        base + SHUFFLE + "/test/pose_cfg.yaml": SHUFFLE + "/test/pose_cfg.yaml",
        base + SHUFFLE + "/train/snapshot-440000.index": SHUFFLE + "/train/snapshot-440000.index",
        base + SHUFFLE + "/train/snapshot-440000.meta": SHUFFLE + "/train/snapshot-440000.meta",
        base + SHUFFLE + "/train/snapshot-440000.data-00000-of-00001": SHUFFLE + "/train/snapshot-440000.data-00000-of-00001",
    }
    drop = [base + SHUFFLE + "/train/snapshot-430000.index", base + SHUFFLE + "/train/pose_cfg.yaml",
            base + "MousePupilAug2-trainset95shuffle12/test/pose_cfg.yaml", "x/config.yaml"]
    for k, v in keep.items():
        assert _wanted(k) == v
    for k in drop:
        assert _wanted(k) is None
