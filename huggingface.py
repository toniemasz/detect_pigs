import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath

from huggingface_hub import CommitOperationAdd, HfApi, snapshot_download

REPO_ID = os.environ.get('HF_DATASET_REPO', 'toniemasz/pig_detect')
BRANCH = 'main'
ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'data' / 'hf_structure.json'
RESULT_FILES = {
    'best.pt', 'last.pt', 'results.csv', 'args.yaml', 'model.yaml',
    'config.yaml', 'dataset.yaml', 'experiment.yaml', 'experiment.json',
    'manifest.json', 'summary.json', 'parameters.json', 'metrics.yaml',
    'metrics.json', 'validation.json', 'test.json', 'completed.txt',
    'learning_curve.csv', 'model_comparison.csv', 'train.txt', 'val.txt',
    'test.txt', 'contacts.json', 'contacts.csv', 'predictions.json',
}


def remote_files(revision=BRANCH):
    api = HfApi()
    info = api.repo_info(REPO_ID, repo_type='dataset', revision=revision)
    files = {
        item.path: item
        for item in api.list_repo_tree(
            REPO_ID, repo_type='dataset', revision=info.sha, recursive=True
        )
        if hasattr(item, 'blob_id')
    }
    return info.sha, files


def inventory(output=REPORT):
    revision, files = remote_files()
    report = {
        'repo_id': REPO_ID,
        'revision': revision,
        'files': [
            {'path': path, 'size': item.size}
            for path, item in sorted(files.items())
        ],
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'{len(files)} plików, rewizja: {revision}')
    print(f'Raport: {output}')
    return report


def is_result(path):
    path = PurePosixPath(path)
    if path.name not in RESULT_FILES:
        return False
    if set(path.parts[:-1]) & {'cache', '.cache', 'images', 'labels', 'previous'}:
        return False
    if path.suffix == '.pt':
        return path.parent.name == 'weights'
    return True


def download(scope='data', *, experiment=None, revision=BRANCH, destination=None):
    sha, files = remote_files(revision)
    if scope == 'data':
        if experiment is not None:
            raise ValueError('Parametr experiment dotyczy wyłącznie wyników.')
        paths = [p for p in files if p.startswith(('frames/', 'metadata/'))]
    elif scope == 'results':
        prefix = 'results/'
        if experiment is not None:
            prefix += relative_path(experiment) + '/'
        paths = [p for p in files if p.startswith(prefix) and is_result(p)]
    else:
        raise ValueError('Wybierz data lub results.')
    if not paths:
        raise FileNotFoundError('Brak plików dla podanego zakresu.')
    base = Path(destination) if destination else ROOT / 'data' / '.hf_snapshot'
    target = base / sha / scope
    snapshot_download(
        repo_id=REPO_ID, repo_type='dataset', revision=sha,
        local_dir=target, allow_patterns=paths,
    )
    print(f'Pobrano do {target}')
    return target


def relative_path(value):
    raw = str(value)
    path = PurePosixPath(raw)
    if not path.parts or path.is_absolute() or '..' in path.parts or '\\' in raw or ':' in raw:
        raise ValueError(f'Nieprawidłowa ścieżka: {value}')
    return path.as_posix()


def same_file(path, remote):
    if path.stat().st_size != remote.size:
        return False
    if remote.lfs is not None:
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest() == remote.lfs.sha256
    checksum = hashlib.sha1(f'blob {remote.size}\0'.encode())
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest() == remote.blob_id


def upload_results(run, experiment, *, dry_run=True, expected_revision=None):
    run = Path(run).resolve(strict=True)
    if not run.is_dir():
        raise ValueError('Podaj katalog eksperymentu.')
    prefix = f'results/{relative_path(experiment)}'
    sha, remote = remote_files()
    if expected_revision is not None and expected_revision != sha:
        raise RuntimeError('Zdalne repozytorium zmieniło się. Ponów podgląd.')
    operations, conflicts = [], []
    for path in sorted(run.rglob('*')):
        relative = path.relative_to(run)
        if not path.is_file() or path.is_symlink() or not is_result(relative.as_posix()):
            continue
        if not path.resolve().is_relative_to(run):
            raise ValueError(f'Plik poza katalogiem eksperymentu: {path}')
        remote_path = f'{prefix}/{relative.as_posix()}'
        previous = remote.get(remote_path)
        if previous is not None:
            if same_file(path, previous):
                continue
            conflicts.append(remote_path)
            continue
        operations.append(CommitOperationAdd(path_in_repo=remote_path, path_or_fileobj=str(path)))
    print(f'Rewizja: {sha}')
    print(f'Nowe pliki: {len(operations)}, konflikty: {len(conflicts)}')
    for operation in operations:
        print(f'+ {operation.path_in_repo}')
    for path in conflicts:
        print(f'! {path}')
    if dry_run:
        return sha
    if expected_revision is None:
        raise ValueError('Najpierw wykonaj podgląd i podaj jego rewizję.')
    if conflicts:
        raise RuntimeError('Istnieją różniące się pliki. Nie wykonano zapisu.')
    if not operations:
        return sha
    commit = HfApi().create_commit(
        repo_id=REPO_ID, repo_type='dataset', revision=BRANCH,
        parent_commit=sha, operations=operations,
        commit_message=f'Upload results: {experiment}',
    )
    return commit.oid


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['inventory', 'download-data', 'download-results'])
    parser.add_argument('--experiment')
    parser.add_argument('--revision', default=BRANCH)
    args = parser.parse_args()
    if args.action == 'inventory':
        inventory()
    else:
        download('data' if args.action == 'download-data' else 'results',
                 experiment=args.experiment, revision=args.revision)
