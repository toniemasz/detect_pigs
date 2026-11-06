import json
import pytest

from configs import settings
from services.recordings import load_recordings, save_recordings


def test_recordings_json_is_readable_and_single_source(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    with pytest.raises(FileNotFoundError):
        load_recordings()
    records = {"REC_0001": {"recording_id": "REC_0001", "farm": "Gospodarstwo świń",
                            "extraction_roi": [10, 20, 300, 200], "extraction_completed": False}}
    save_recordings(records)
    text = (tmp_path / "metadata/recordings.json").read_text()
    assert "świń" in text
    assert json.loads(text)["rec_0001"]["legacy_recording_id"] == "REC_0001"
    assert load_recordings() == records
    records["REC_0001"]["extraction_roi"] = None
    save_recordings(records)
    assert load_recordings()["REC_0001"]["extraction_roi"] is None
    assert list(tmp_path.glob("*.tmp")) == []
