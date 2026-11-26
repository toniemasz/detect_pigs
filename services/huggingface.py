"""Synchronizacja danych i wyników detect_pigs z prywatnym Hugging Face Dataset."""
import hashlib
import json
import os
import re
import shutil
import warnings
from collections import Counter
from tempfile import NamedTemporaryFile
from pathlib import Path, PurePosixPath

from huggingface_hub import CommitOperationAdd, HfApi, login as hf_login, snapshot_download
from huggingface_hub.utils import HfHubHTTPError
from filelock import FileLock

REPO_ID = os.environ.get('HF_DATASET_REPO', 'toniemasz/pig_detect')
BRANCH = 'main'
ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'data' / 'hf_structure.json'
STATUS_REPORT = ROOT / 'data' / 'hf_data_status.json'
RESULT_FILES = {
    'best.pt', 'last.pt', 'results.csv', 'args.yaml', 'model.yaml',
    'config.yaml', 'dataset.yaml', 'experiment.yaml', 'experiment.json',
    'manifest.json', 'summary.json', 'parameters.json', 'metrics.yaml',
    'metrics.json', 'validation.json', 'test.json', 'completed.txt',
    'learning_curve.csv', 'model_comparison.csv', 'train.txt', 'val.txt',
    'test.txt', 'contacts.json', 'contacts.csv', 'predictions.json',
    'cases.json', 'review.csv', 'index.json',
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


def login(token=None):
    return hf_login(token=token)


def is_result(value):
    path = PurePosixPath(value)
    if set(path.parts[:-1]) & {'cache', '.cache', 'images', 'labels', 'previous', 'pig_only', 'pig_feeder'}:
        return False
    if any(part.startswith('.') or part.lower() in {'secrets', 'credentials', 'tokens', 'backups'} for part in path.parts):
        return False
    if 'dataset' in path.parts[:-1] and path.name not in {'dataset.yaml', 'experiment.yaml', 'train.txt', 'val.txt', 'test.txt', 'manifest.json'}:
        return False
    if path.stem.lower() in {'token', 'tokens', 'credentials', 'secrets', 'secret', 'hf_token', 'api_key'}:
        return False
    if path.suffix == '.pt':
        return path.parent.name == 'weights' and path.name in {'best.pt', 'last.pt'}
    return path.name in RESULT_FILES or path.suffix in {'.csv', '.json', '.yaml', '.yml'}


def relative_path(value):
    raw = str(value)
    path = PurePosixPath(raw)
    if not path.parts or raw in {'.', 'results/'} or path.is_absolute() or '..' in path.parts or '\\' in raw or ':' in raw:
        raise ValueError(f'Nieprawidłowa ścieżka: {value}')
    return path.as_posix()


def same_file(path, remote):
    if path.stat().st_size != remote.size:
        return False
    lfs = getattr(remote, 'lfs', None)
    if lfs is not None:
        sha256 = lfs.get('sha256') if isinstance(lfs, dict) else lfs.sha256
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest() == sha256
    checksum = hashlib.sha1(f'blob {remote.size}\0'.encode())
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest() == remote.blob_id


def is_data(value):
    parts = PurePosixPath(value).parts
    if len(parts) < 2:
        return False
    if parts[0] == 'metadata':
        return len(parts) == 2 and parts[1] in {
            'recordings.json', 'datasets.json', 'migration.json',
        }
    if parts[0] == 'frames' and len(parts) >= 3:
        ident = parts[1]
        if not re.fullmatch(r'rec_[0-9]{4,}', ident):
            return False
        frame = rf'{ident}_F[0-9]{{8,}}'
        rest = parts[2:]
        if len(rest) == 1:
            return rest[0] == 'extraction.json' or bool(
                re.fullmatch(frame + r'\.(jpg|json)', rest[0])
            )
        if len(rest) == 2:
            return (rest[0] == 'labels' and bool(re.fullmatch(frame + r'\.txt', rest[1]))) or (
                rest[0] == 'feeder' and rest[1] in {'classes.txt', 'reference.json'}
            )
        if len(rest) == 3:
            return rest[:2] == ('feeder', 'labels') and bool(re.fullmatch(frame + r'\.txt', rest[2]))
        return False
    if parts[0] == "imports":
        return (
                len(parts) == 2
                and parts[1].startswith("ultralytics_")
                and parts[1].endswith(".json")
        )
    if parts[0] == "exports":
        return False
    return False


def local_data_files(data_root):
    root = Path(data_root).resolve(strict=True)
    files, excluded, archives = {}, [], []
    for name in ('frames', 'metadata', 'imports', 'exports'):
        folder = root / name
        if folder.is_symlink():
            raise ValueError(f'Dowiązanie w katalogu danych: {folder}')
        if not folder.exists():
            continue
        for path in sorted(folder.rglob('*')):
            relative = path.relative_to(root).as_posix()
            if path.is_symlink():
                excluded.append(relative)
                continue
            if not path.is_file():
                continue
            if path.resolve() != path:
                excluded.append(relative)
                continue
            if is_data(relative):
                files[relative] = path
            elif name == 'imports' and path.suffix.lower() == '.zip':
                archives.append(relative)
            else:
                excluded.append(relative)
    return files, excluded, archives


def data_status(data_root=None, *, output=None, revision=BRANCH):
    root = Path(data_root) if data_root is not None else ROOT / 'data'
    output = Path(output) if output is not None else root / 'hf_data_status.json'
    local, excluded, archives = local_data_files(root)
    sha, all_remote = remote_files(revision)
    remote = {path: item for path, item in all_remote.items() if is_data(path)}
    rows = []
    for path in sorted(local.keys() | remote.keys()):
        item = remote.get(path)
        source = local.get(path)
        if item is None:
            status = 'local_only'
        elif source is None:
            status = 'remote_only'
        else:
            status = 'identical' if same_file(source, item) else 'different'
        rows.append(dict(path=path, status=status,
                         local_size=source.stat().st_size if source is not None else None,
                         remote_size=item.size if item is not None else None))
    counts = Counter(row['status'] for row in rows)
    by_folder = {folder: dict(Counter(row['status'] for row in rows if row['path'].startswith(folder + '/')))
                 for folder in ('frames', 'metadata', 'imports', 'exports')}
    report = dict(repo_id=REPO_ID, revision=sha, counts={key: counts[key] for key in
                  ('identical', 'local_only', 'remote_only', 'different')}, by_folder=by_folder,
                  files=[row for row in rows if row['status'] != 'identical'],
                  import_archives_for_review=archives, excluded_local=excluded,
                  excluded_remote=sorted(path for path in all_remote if path.startswith(
                      ('frames/', 'metadata/', 'imports/', 'exports/')) and not is_data(path)))
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(report, stream, indent=2, ensure_ascii=False)
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f'Rewizja: {sha}')
    for key, count in report['counts'].items():
        print(f'{key}: {count}')
    print(f'Paczki ZIP importu do sprawdzenia: {len(archives)}')
    print(f'Raport: {output}')
    return report


def _result_prefix(experiment):
    name = relative_path(experiment)
    if name.startswith('results/'):
        name = name[len('results/'):]
    return f'results/{name}/'


def _matches(path, remote):
    return path.is_file() and not path.is_symlink() and same_file(path, remote)


def _destination(root, relative):
    root = Path(root).resolve()
    path = root.joinpath(*PurePosixPath(relative_path(relative)).parts)
    if path.resolve() != path:
        raise ValueError(f'Niedozwolone dowiązanie: {path}')
    if path.exists() and not path.is_file():
        raise ValueError(f'Oczekiwano pliku: {path}')
    return path


def _copy_atomic(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _download(files, sha, destination, *, prefix='', overwrite=False):
    if not files:
        raise FileNotFoundError('Brak plików do pobrania.')
    destination = Path(destination).resolve()
    pending, conflicts = {}, []
    for name, remote in files.items():
        target = _destination(destination, name[len(prefix):])
        if _matches(target, remote):
            continue
        if target.exists() and not overwrite:
            conflicts.append(name)
        else:
            pending[name] = target
    if conflicts:
        raise RuntimeError('Różniące się pliki lokalne (nic nie pobrano):\n' + '\n'.join(conflicts))
    if pending:
        snapshot = Path(snapshot_download(repo_id=REPO_ID, repo_type='dataset', revision=sha,
                                          allow_patterns=list(pending)))
        for name in pending:
            if not same_file(snapshot / name, files[name]):
                raise OSError(f'Niezgodna suma pobranego pliku: {name}')
        for name, target in pending.items():
            if target.exists() and not overwrite:
                if _matches(target, files[name]):
                    continue
                raise RuntimeError(f'Plik lokalny pojawił się podczas pobierania: {target}')
            _copy_atomic(snapshot / name, target)
    print(f'Pobrano {len(pending)} plików; pominięto {len(files) - len(pending)} identycznych.')
    return destination


def download_data(data_root=None, *, revision=BRANCH, recordings=None,
                  folders=('frames', 'metadata'), overwrite=False):
    """Pobierz wybrane katalogi danych i opcjonalnie wskazane nagrania."""
    root = Path(data_root) if data_root is not None else ROOT / 'data'
    if isinstance(folders, str):
        folders = (folders,)
    folders = set(folders)
    if not folders or folders - {'frames', 'metadata', 'imports'}:
        raise ValueError('Wybierz katalogi: frames, metadata, imports.')
    if isinstance(recordings, str):
        recordings = [recordings]
    selected = None if recordings is None else set(recordings)
    if selected is not None and any(not re.fullmatch(r'rec_[0-9]{4,}', x) for x in selected):
        raise ValueError('Nieprawidłowe ID nagrania.')
    sha, remote = remote_files(revision)
    files = {
        p: r for p, r in remote.items()
        if is_data(p)
        and p.split('/')[0] in folders
        and (selected is None or not p.startswith('frames/') or p.split('/')[1] in selected)
    }
    return _download(files, sha, root, overwrite=overwrite)


def download_results(experiment=None, *, results_root=None, revision=BRANCH, overwrite=False):
    """Pobierz wybrane wyniki do results/ z zachowaniem zdalnych ścieżek."""
    root = Path(results_root) if results_root is not None else ROOT / 'results'
    sha, remote = remote_files(revision)
    prefix = _result_prefix(experiment) if experiment is not None else 'results/'
    files = {p: r for p, r in remote.items() if p.startswith(prefix) and is_result(p)}
    return _download(files, sha, root, prefix='results/', overwrite=overwrite)


def download(scope='data', *, experiment=None, revision=BRANCH, destination=None, overwrite=False):
    if scope == 'data' and experiment is None:
        return download_data(destination, revision=revision, overwrite=overwrite)
    if scope == 'results':
        return download_results(experiment, results_root=destination, revision=revision, overwrite=overwrite)
    raise ValueError('Wybierz data lub results.')


def _publish(local, remote, sha, *, dry_run, replace, expected_revision, message, extra=None):
    replace = {replace} if isinstance(replace, str) else set(replace)
    unknown = replace - local.keys()
    if unknown:
        raise ValueError(f'Brak lokalnych plików do aktualizacji: {sorted(unknown)}')
    if expected_revision is not None and sha != expected_revision:
        raise RuntimeError('Rewizja repozytorium zmieniła się. Ponów podgląd.')
    operations, conflicts, unchanged = [], [], 0
    for name, path in sorted(local.items()):
        old = remote.get(name)
        if old is not None:
            if same_file(path, old):
                unchanged += 1
                continue
            if name not in replace:
                conflicts.append(name)
                continue
        operations.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path)))
    for name, content in (extra or {}).items():
        if name in remote:
            conflicts.append(name)
        else:
            operations.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=content))
    report = dict(revision=sha, unchanged=unchanged, conflicts=conflicts,
                  upload=[op.path_in_repo for op in operations])
    print(f'Do wysłania: {len(operations)}; identyczne: {unchanged}; konflikty: {len(conflicts)}')
    if dry_run:
        return report
    if conflicts:
        raise RuntimeError('Konflikty: nic nie wysłano.\n' + '\n'.join(conflicts))
    if replace and expected_revision is None:
        raise ValueError('Aktualizacja wymaga expected_revision z podglądu.')
    if not operations:
        return report
    commit = HfApi().create_commit(repo_id=REPO_ID, repo_type='dataset', revision=BRANCH,
                                 parent_commit=sha, operations=operations, commit_message=message)
    report['revision'] = commit.oid
    return report


def upload_data(data_root=None, *, dry_run=True, replace=(), expected_revision=None):
    """Wyślij nowe dane; zmienione pliki wyłącznie po wskazaniu ich ścieżek w replace."""
    root = Path(data_root) if data_root is not None else ROOT / 'data'
    local, _, archives = local_data_files(root)
    if not local:
        raise FileNotFoundError('Brak lokalnych danych do wysłania.')
    if archives:
        print(f'Pominięto {len(archives)} archiwów ZIP importu; zachowaj je lokalnie.')
    sha, remote = remote_files()
    return _publish(local, remote, sha, dry_run=dry_run, replace=replace,
                    expected_revision=expected_revision, message='Synchronizacja danych')


def _local_results(run, prefix):
    root = Path(run).resolve(strict=True)
    if not root.is_dir():
        raise ValueError('Podaj katalog wyników.')
    files = {}
    for path in sorted(root.rglob('*')):
        rel = path.relative_to(root).as_posix()
        if path.is_file() and not path.is_symlink() and path.resolve() == path and is_result(rel):
            if path.name != 'completed.txt':
                files[prefix + rel] = path
    return files


def upload_results(run, experiment, *, dry_run=True, replace=(), expected_revision=None):
    """Wyślij wyniki bez obrazów, cache i kopii zbiorów. replace: ścieżki w repozytorium."""
    prefix = _result_prefix(experiment)
    replace = {replace} if isinstance(replace, str) else set(replace)
    local = _local_results(run, prefix)
    if not local:
        raise FileNotFoundError('Brak wyników do wysłania.')
    sha, remote = remote_files()
    if any(p.startswith(prefix) and p.endswith('/completed.txt') and
           any(name.startswith(p.removesuffix('completed.txt')) for name in replace)
           for p in remote):
        raise RuntimeError('Zakończony trening: użyj nowej nazwy eksperymentu.')
    return _publish(local, remote, sha, dry_run=dry_run, replace=replace,
                    expected_revision=expected_revision, message=f'Wyniki: {experiment}')


def training_status(experiment, *, revision=BRANCH):
    prefix = _result_prefix(experiment)
    sha, remote = remote_files(revision)
    complete = prefix + 'completed.txt' in remote
    last = prefix + 'weights/last.pt' in remote
    required = ('weights/best.pt', 'weights/last.pt', 'results.csv', 'args.yaml')
    if complete and any(prefix + name not in remote for name in required):
        status = 'incomplete'
    else:
        status = 'completed' if complete else 'checkpoint' if last else 'new'
    return dict(status=status, revision=sha)


def upload_checkpoint(run, experiment, *, completed=False, dry_run=True, expected_revision=None):
    """Wyślij spójny checkpoint po zakończeniu zapisu przez YOLO. Jeden writer na trening."""
    prefix = _result_prefix(experiment)
    root = Path(run).resolve(strict=True)
    local = _local_results(root, prefix)
    required = ('weights/best.pt', 'weights/last.pt', 'results.csv', 'args.yaml')
    if any(prefix + name not in local for name in required):
        raise FileNotFoundError('Brak best.pt, last.pt, results.csv lub args.yaml.')
    if any(local[prefix + name].stat().st_size == 0 for name in required):
        raise ValueError('Pusty plik checkpointu lub wyników.')
    sha, remote = remote_files()
    if prefix + 'completed.txt' in remote:
        raise RuntimeError('Trening został już oznaczony jako zakończony.')
    allowed = {prefix + name for name in required}
    replace = allowed & local.keys() & remote.keys()
    extra = {prefix + 'completed.txt': b'OK\n'} if completed else None
    return _publish(local, remote, sha, dry_run=dry_run, replace=replace,
                    expected_revision=expected_revision, extra=extra,
                    message=f'Checkpoint: {experiment}')


def checkpoint_callback(experiment, *, every=5):
    """Callback Ultralytics: po pierwszej epoce i co every epok; synchronizuje blokująco."""
    if type(every) is not int or every < 1:
        raise ValueError('every musi być dodatnią liczbą całkowitą.')

    def callback(trainer):
        epoch = trainer.epoch + 1
        if epoch == 1 or epoch % every == 0:
            try:
                plan = upload_checkpoint(trainer.save_dir, experiment)
                upload_checkpoint(trainer.save_dir, experiment, dry_run=False,
                                  expected_revision=plan['revision'])
            except HfHubHTTPError as exc:
                code = getattr(exc.response, 'status_code', None)
                if code not in {408, 429, 500, 502, 503, 504}:
                    raise
                warnings.warn(f'Nie wysłano checkpointu z epoki {epoch} (HTTP {code}). Następna zaplanowana próba użyje aktualnego checkpointu.', RuntimeWarning)
            except (ConnectionError, TimeoutError) as exc:
                warnings.warn(f'Nie wysłano checkpointu z epoki {epoch}: {type(exc).__name__}.', RuntimeWarning)
    return callback

def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sync(data_root=None, *, dry_run=True, push_only=False):
    root = Path(data_root or ROOT / "data").resolve()
    root.mkdir(parents=True, exist_ok=True)

    state_path = root / ".hf_sync_state.json"

    with FileLock(str(state_path) + ".lock", timeout=30):
        state = (
            json.loads(state_path.read_text())
            if state_path.exists()
            else {"repo_id": REPO_ID, "files": {}}
        )

        if state["repo_id"] != REPO_ID:
            raise ValueError("Stan dotyczy innego repozytorium.")

        previous = state["files"]

        local, _, _ = local_data_files(root)
        revision, remote = remote_files()
        remote = {
            name: item
            for name, item in remote.items()
            if is_data(name)
        }

        upload = {}
        download = {}
        conflicts = []
        identical = 0

        for name in sorted(local.keys() | remote.keys()):
            source = local.get(name)
            target = remote.get(name)
            old = previous.get(name)

            if source is not None and target is not None:
                if same_file(source, target):
                    identical += 1
                    continue

                if old is None:
                    conflicts.append(name)
                    continue

                local_changed = file_hash(source) != old["local"]
                remote_changed = target.blob_id != old["remote"]

                if local_changed and not remote_changed:
                    upload[name] = source
                elif remote_changed and not local_changed:
                    download[name] = target
                else:
                    conflicts.append(name)

            elif old is not None:
                conflicts.append(name)

            elif source is not None:
                upload[name] = source

            elif target is not None:
                download[name] = target

        report = {
            "revision": revision,
            "identical": identical,
            "upload": sorted(upload),
            "download": sorted(download),
            "conflicts": conflicts,
        }

        if dry_run:
            return report

        if conflicts:
            raise RuntimeError(
                "Konflikty synchronizacji:\n" + "\n".join(conflicts)
            )

        if push_only and download:
            raise RuntimeError(
                'Wykryto zmiany zdalne. Najpierw sprawdź raport hf.sync().'
            )

        if upload:
            result = _publish(
                upload,
                remote,
                revision,
                dry_run=False,
                replace=set(upload) & remote.keys(),
                expected_revision=revision,
                message="Synchronizacja danych",
            )
            new_revision = result["revision"]
        else:
            new_revision = revision

        if download:
            _download(
                download,
                revision,
                root,
                overwrite=True,
            )

        _, verified = remote_files(new_revision)
        local, _, _ = local_data_files(root)

        new_state = {}

        for name, path in local.items():
            item = verified.get(name)

            if item is not None and same_file(path, item):
                new_state[name] = {
                    "local": file_hash(path),
                    "remote": item.blob_id,
                }

        temporary = state_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(
                {"repo_id": REPO_ID, "files": new_state},
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(temporary, state_path)

        return report

def auto_sync():
    from configs.settings import HF_AUTO_SYNC

    if not HF_AUTO_SYNC:
        return

    try:
        return sync(dry_run=False, push_only=True)
    except Exception as exc:
        warnings.warn(f"Nie zsynchronizowano danych: {exc}")
