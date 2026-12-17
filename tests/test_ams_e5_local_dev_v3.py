import pytest

from observatory.ams_e5_local_dev import LocalE5, MODEL_FILE


def test_absent_or_altered_assets_cannot_silently_run_hash_fallback(tmp_path):
    with pytest.raises(FileNotFoundError):
        LocalE5(tmp_path)
    (tmp_path / MODEL_FILE).write_bytes(b"not the pinned artifact")
    with pytest.raises(ValueError, match="not the pinned asset"):
        LocalE5(tmp_path)
