"""Synchronizacja przyrostowa. Bez --apply wyświetla tylko plan."""
import argparse
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.huggingface import sync


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true')
    print(sync(dry_run=not parser.parse_args().apply, push_only=True))
