from pathlib import Path
from huggingface_hub import login, HfApi, logging
from huggingface_hub.utils import enable_progress_bars

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPO_ID = "toniemasz/pig_detect"

logging.set_verbosity_info()
enable_progress_bars()

print("Logowanie...", flush=True)
login()

api = HfApi()

print("Synchronizacja danych...", flush=True)

result = api.upload_folder(
    folder_path=DATA,
    repo_id=REPO_ID,
    repo_type="dataset",
    allow_patterns=[
        "frames/**",
        "metadata/*.json"
    ],
    ignore_patterns=[
        "*.lock",
        "*.tmp",
        ".DS_Store",
        "**/.DS_Store"
    ],
    commit_message="Synchronizacja danych i metadanych"
)

print("Synchronizacja zakończona!", flush=True)
print(result)