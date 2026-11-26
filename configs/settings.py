"""Lokalne ścieżki i wymagane metadane; bez usług zewnętrznych."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
CLOUD_VIDEOS = DATA / 'cloud_videos'
CLASS_NAME = 'pig'
# Opis jest opcjonalny. Zero świń jest poprawną znaną wartością.
REQUIRED_RECORDING_FIELDS = ('recording_date', 'farm', 'building', 'pen',
                             'camera', 'camera_position', 'recording_type', 'pig_count')

HF_AUTO_SYNC = (DATA / ".hf_auto_sync").exists()
