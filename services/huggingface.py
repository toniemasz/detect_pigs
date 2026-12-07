"""Synchronizacja danych i wyników detect_pigs z prywatnym Hugging Face Dataset."""
from contextlib import contextmanager
from contextvars import ContextVar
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

from .io import digest, write_json

REPO_ID = os.environ.get('HF_DATASET_REPO', 'toniemasz/pig_detect')
BRANCH = 'main'
ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'data' / 'hf_structure.json'
STATUS_REPORT = ROOT / 'data' / 'hf_data_status.json'
_READ_ONLY_DATASETS = ContextVar('read_only_datasets', default=False)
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
    write_json(output, report)
    print(f'{len(files)} plików, rewizja: {revision}')
    print(f'Raport: {output}')
    return report


def login(token=None):
    return hf_login(token=token)


def is_result(value):
    path = PurePosixPath(value)
    if set(path.parts[:-1]) & {'cache', '.cache', 'images', 'labels', 'previous', 'wandb', 'datasets', 'crops'}:
        return False
    if set(path.parts[:-2]) & {'train', 'val', 'test'} and path.name not in {'metrics.yaml', 'metrics.json'}:
        return False
    if any(part.startswith('.') or part.lower() in {'secrets', 'credentials', 'tokens', 'backups'} for part in path.parts):
        return False
    if 'dataset' in path.parts[:-1] and path.name not in {'dataset.yaml', 'experiment.yaml', 'train.txt', 'val.txt', 'test.txt', 'manifest.json'}:
        return False
    if path.stem.lower() in {'token', 'tokens', 'credentials', 'secrets', 'secret', 'hf_token', 'api_key'}:
        return False
    if path.parent.name == 'artifacts':
        return True
    if re.fullmatch(r'(?:results|confusion_matrix(?:_normalized)?|(?:Box|Mask|Pose)?[FPR0-9]+_curve|labels(?:_correlogram)?)\.png'
                    r'|(?:labels(?:_correlogram)?|prediction_\d+|(?:train|val)_batch\d+(?:_labels|_pred)?)\.jpg', path.name):
        return True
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
    if path.name == 'dataset.yaml' and 'datasets' in path.parts:
        import yaml
        config = yaml.safe_load(path.read_text(encoding='utf-8'))
        if isinstance(config, dict):
            config['path'] = '.'
            content = yaml.safe_dump(config, sort_keys=False).encode()
            if len(content) == remote.size:
                lfs = getattr(remote, 'lfs', None)
                expected = (lfs.get('sha256') if isinstance(lfs, dict) else lfs.sha256) if lfs is not None else None
                checksum = (hashlib.sha256(content).hexdigest() if lfs is not None
                            else hashlib.sha1(f'blob {len(content)}\0'.encode() + content).hexdigest())
                if checksum == (expected if lfs is not None else remote.blob_id):
                    return True
    if path.stat().st_size != remote.size:
        return False
    lfs = getattr(remote, 'lfs', None)
    if lfs is not None:
        sha256 = lfs.get('sha256') if isinstance(lfs, dict) else lfs.sha256
        return digest(path) == sha256
    checksum = hashlib.sha1(f'blob {remote.size}\0'.encode())
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest() == remote.blob_id


def is_data(value):
    parts = PurePosixPath(value).parts
    if len(parts) < 2:
        return False
    if parts[0] == 'datasets':
        return len(parts) >= 3 and not any(p.startswith('.') for p in parts) and Path(value).suffix != '.cache'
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
    for name in ('frames', 'metadata', 'imports', 'exports', 'datasets'):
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
    write_json(output, report)
    print(f'Rewizja: {sha}')
    for key, count in report['counts'].items():
        print(f'{key}: {count}')
    print(f'Paczki ZIP importu do sprawdzenia: {len(archives)}')
    print(f'Raport: {output}')
    return report


def frozen_manifest_path(value):
    path = relative_path(value)
    if not re.fullmatch(r'frozen/eating/[\w.-]+/v[1-9][0-9]*\.json', path):
        raise ValueError(f'Nieprawidłowa ścieżka wersji przypadków: {value}')
    return path


def sequence_manifest_path(identity):
    path = relative_path(identity['sequence_manifest'])
    if not re.fullmatch(r'eating_classification/sequence_comparison/[0-9a-f]{16}/sequences\.csv', path):
        raise ValueError('Nieprawidłowa ścieżka manifestu sekwencji.')
    return path


def download_missing_data(root, names, revision):
    missing = {relative_path(name) for name in names if not (root / name).is_file()}
    if not missing:
        return
    sha, files = remote_files(revision)
    unavailable = [name for name in missing if not is_data(name) or name not in files]
    if unavailable:
        raise FileNotFoundError(f'Brak źródła dla checkpointu: {sorted(unavailable)[0]}')
    _download({name: files[name] for name in missing}, sha, root)


def restore_case_manifest(root, identity, revision, *, sources=True):
    reference = identity['manifest']
    if reference.startswith('data/datasets/'):
        name = relative_path(reference).removeprefix('data/')
        manifest = root / reference
        sha, files = remote_files(revision)
        _download({name: files[name]}, sha, root / 'data')
    else:
        path = frozen_manifest_path(reference)
        sha, files = remote_files(revision)
        name = 'results/' + path
        _download({name: files[name]}, sha, root / 'results', prefix='results/')
        manifest = root / name
    if digest(manifest) != identity['dataset_sha256']:
        raise ValueError('Zmieniony manifest klasyfikacji.')
    missing = {}
    for case in json.loads(manifest.read_text(encoding='utf-8'))['cases'] if sources else []:
        source = relative_path(case['source'])
        if (root / source).is_file():
            continue
        key = source.removeprefix('data/')
        if not source.startswith('data/') or not is_data(key) or key not in files:
            raise FileNotFoundError(f'{source}: potrzebne źródło jest niedostępne.')
        missing[key] = files[key]
    if missing:
        _download(missing, sha, root / 'data')
    if identity.get('sequence_manifest'):
        sequence = 'results/' + sequence_manifest_path(identity)
        _download({sequence: files[sequence]}, sha, root)
        if digest(root / sequence) != identity['sequence_sha256']:
            raise ValueError('Niezgodna lista sekwencji.')
    return manifest


def download_classifier_info(experiment, destination, revision):
    parent = PurePosixPath(_result_prefix(experiment)).parent
    name = (parent / 'experiment.json').as_posix()
    sha, files = remote_files(revision)
    if name not in files:
        return
    _download({name: files[name]}, sha, destination, prefix='results/')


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
    if not folders or folders - {'frames', 'metadata', 'imports', 'datasets'}:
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
    destination = _download(files, sha, root, overwrite=overwrite)
    if 'metadata/datasets.json' in files:
        _record_catalog(destination, sha)
    if 'datasets' in folders:
        for receipt in (root / 'datasets').glob('**/prepared.json'):
            _restore_dataset_files(receipt.parent, root, sha)
    return destination


def refresh_dataset_catalog(*, revision=BRANCH):
    """Odśwież katalog nawet w cache; pobierz definicje, bez zdjęć i eksportów."""
    from configs import settings
    sha, remote = remote_files(revision)
    definitions = {p: item for p, item in remote.items() if p.startswith('datasets/')
                   and Path(p).name in {'source.json', 'definition.json'}}
    metadata = {p: remote[p] for p in ('metadata/datasets.json', 'metadata/migration.json') if p in remote}
    if not definitions and not metadata:
        raise FileNotFoundError('Brak katalogu zbiorów na HF.')
    if definitions:
        _download(definitions, sha, settings.DATA)
    if metadata:
        _download(metadata, sha, settings.DATA, overwrite=True)
    if 'metadata/datasets.json' in metadata:
        _record_catalog(settings.DATA, sha)
    return sha


@contextmanager
def read_only_datasets():
    """Synchronizacja wyników tylko weryfikuje istniejące zbiory na HF."""
    token = _READ_ONLY_DATASETS.set(True)
    try:
        yield
    finally:
        _READ_ONLY_DATASETS.reset(token)


def download_results(experiment=None, *, results_root=None, revision=BRANCH, overwrite=False):
    """Pobierz wybrane wyniki do results/ z zachowaniem zdalnych ścieżek."""
    root = Path(results_root) if results_root is not None else ROOT / 'results'
    sha, remote = remote_files(revision)
    prefix = _result_prefix(experiment) if experiment is not None else 'results/'
    run_prefixes = sorted({p.rsplit('/', 1)[0] + '/' for p in remote
                           if p.startswith(prefix) and Path(p).name in {'model.yaml', 'args.yaml', 'result.json'}},
                          key=len, reverse=True) if experiment is None else [prefix]

    def selected(path):
        scope = next((base for base in run_prefixes if path.startswith(base)), 'results/')
        return is_result(path.removeprefix(scope))

    files = {p: r for p, r in remote.items()
             if p.startswith(prefix) and selected(p)}
    cards = {p: item for p, item in files.items() if p.endswith('/result/experiment.json') and '/experiments/' in p}
    if cards:
        _download(cards, sha, root, prefix='results/', overwrite=overwrite)
        for card in cards:
            manifest = json.loads((root / card.removeprefix('results/')).read_text(encoding='utf-8'))
            for relative in manifest.get('files', {}):
                key = card.rsplit('/', 1)[0] + '/' + relative_path(relative)
                if key in remote:
                    files[key] = remote[key]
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
    card = root / 'experiment.json'
    selected = set()
    if prefix.startswith('results/experiments/') and card.is_file():
        selected = set(json.loads(card.read_text(encoding='utf-8')).get('files') or {})
    for path in sorted(root.rglob('*')):
        rel = path.relative_to(root).as_posix()
        if path.is_file() and not path.is_symlink() and path.resolve() == path and (is_result(rel) or rel in selected):
            if path.name != 'completed.txt':
                files[prefix + rel] = path
    info = root / 'model.yaml'
    result = root / 'result.json'
    if info.is_file() or result.is_file():
        import yaml
        record = yaml.safe_load(info.read_text(encoding='utf-8')) if info.is_file() else json.loads(result.read_text(encoding='utf-8'))
        identity = (record or {}).get('data') or {}
        reference = identity.get('frozen') or identity.get('manifest')
        if reference and reference.startswith('data/datasets/'):
            manifest = ROOT / relative_path(reference)
            reference = None
        if reference:
            relative = frozen_manifest_path(reference)
            manifest = (ROOT / 'results' / relative).resolve()
            if not (manifest.is_relative_to(ROOT / 'results') or manifest.is_relative_to(ROOT / 'data/datasets')):
                raise ValueError('Nieprawidłowa ścieżka manifestu.')
            if digest(manifest) != (identity.get('frozen_sha256') or identity['dataset_sha256']):
                raise ValueError(f'{manifest}: niezgodna wersja przypadków.')
            files['results/' + relative] = manifest
        if identity.get('sequence_manifest'):
            relative = sequence_manifest_path(identity)
            path = _destination(ROOT / 'results', relative)
            if digest(path) != identity['sequence_sha256']:
                raise ValueError('Niezgodna lista sekwencji.')
            files['results/' + relative] = path
    return files


def upload_results(run, experiment, *, dry_run=True, replace=(), expected_revision=None, overwrite=False):
    """Wyślij wyniki bez obrazów, cache i kopii zbiorów. replace: ścieżki w repozytorium."""
    if not dry_run:
        _sync_result_dataset(run)
    prefix = _result_prefix(experiment)
    replace = {replace} if isinstance(replace, str) else set(replace)
    local = _local_results(run, prefix)
    if not local:
        raise FileNotFoundError('Brak wyników do wysłania.')
    sha, remote = remote_files()
    if not overwrite and prefix + 'result.json' in remote:
        raise FileExistsError(f'{experiment}: wynik już istnieje na Hugging Face. Użyj overwrite=True, aby świadomie nadpisać wynik lokalnie i na Hugging Face.')
    if overwrite:
        replace = {name for name in local.keys() & remote.keys() if name.startswith(prefix)}
        expected_revision = sha
    if not overwrite and any(p.startswith(prefix) and p.endswith('/completed.txt') and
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
    config = 'model.yaml' if prefix + 'model.yaml' in remote else 'args.yaml'
    required = ('weights/best.pt', 'weights/last.pt', 'results.csv', config)
    if complete and any(prefix + name not in remote for name in required):
        status = 'incomplete'
    else:
        status = 'completed' if complete else 'checkpoint' if last else 'new'
    return dict(status=status, revision=sha)


def upload_checkpoint(run, experiment, *, completed=False, dry_run=True, expected_revision=None,
                      previous_revision=None):
    """Wyślij spójny checkpoint po zakończeniu zapisu przez YOLO. Jeden writer na trening."""
    if not dry_run:
        _sync_result_dataset(run)
    prefix = _result_prefix(experiment)
    root = Path(run).resolve(strict=True)
    local = _local_results(root, prefix)
    if not completed:
        local = {k: v for k, v in local.items() if v.suffix.lower() not in {'.png', '.jpg', '.jpeg'}}
    config = 'args.yaml' if (root / 'args.yaml').exists() else 'model.yaml'
    required = ('weights/best.pt', 'weights/last.pt', 'results.csv', config)
    if any(prefix + name not in local for name in required):
        raise FileNotFoundError('Brak best.pt, last.pt, results.csv lub args.yaml.')
    if any(local[prefix + name].stat().st_size == 0 for name in required):
        raise ValueError('Pusty plik checkpointu lub wyników.')
    sha, remote = remote_files()
    if previous_revision is not None and expected_revision is None:
        expected_revision = sha
    if prefix + 'completed.txt' in remote:
        raise RuntimeError('Trening został już oznaczony jako zakończony.')
    if previous_revision and previous_revision != sha:
        _, previous = remote_files(previous_revision)
        for name in set(remote) | set(previous):
            if name.startswith(prefix) and getattr(remote.get(name), 'blob_id', None) != getattr(previous.get(name), 'blob_id', None):
                raise RuntimeError(f'Inny proces zmienił wyniki {experiment}.')
    if str(experiment).removeprefix('results/').startswith('eating_classification/training/'):
        parent = _destination(root.parent, 'experiment.json')
        if parent.is_file():
            local[str(PurePosixPath(prefix).parent / 'experiment.json')] = parent
    if (root / '.restored.json').exists() and prefix + 'dataset/dataset.yaml' in remote:
        local.pop(prefix + 'dataset/dataset.yaml', None)
    allowed = {prefix + name for name in ('weights/best.pt', 'weights/last.pt', 'results.csv', 'args.yaml', 'outcome.json')}
    replace = allowed & local.keys() & remote.keys()
    extra = {prefix + 'completed.txt': b'OK\n'} if completed else None
    report = _publish(local, remote, sha, dry_run=dry_run, replace=replace,
                      expected_revision=expected_revision, extra=extra, message=f'Checkpoint: {experiment}')
    if not dry_run:
        write_json(root / '.hf_checkpoint.json', dict(revision=report['revision'], status='completed' if completed else 'checkpoint',
                                                     url=result_url(experiment, report['revision'])))
    return report


def checkpoint_writer(experiment, *, every=5, previous_revision=None):
    if type(every) is not int or every < 1:
        raise ValueError('every musi być dodatnią liczbą całkowitą.')

    def publish(run, epoch, completed=False):
        nonlocal previous_revision
        if not completed and epoch != 1 and epoch % every:
            return
        from httpx import TransportError
        try:
            if previous_revision is None:
                previous_revision = training_status(experiment)['revision']
            report = upload_checkpoint(run, experiment, completed=completed, dry_run=False,
                                       previous_revision=previous_revision)
        except HfHubHTTPError as exc:
            if getattr(exc.response, 'status_code', None) not in {408, 429, 500, 502, 503, 504}:
                raise
            warnings.warn(f'Checkpoint pozostał lokalnie: {exc}')
            return
        except (ConnectionError, TimeoutError, TransportError) as exc:
            warnings.warn(f'Checkpoint pozostał lokalnie: {type(exc).__name__}')
            return
        previous_revision = report['revision']

    return publish


def training_writer(run, experiment, mode, every):
    if type(every) is not int or every < 1:
        raise ValueError('checkpoint_every musi być dodatnią liczbą całkowitą lub 0.')
    prefix = _result_prefix(experiment)
    revision, remote = remote_files()
    last = remote.get(prefix + 'weights/last.pt')
    if prefix + 'completed.txt' in remote or (mode != 'resume' and any(p.startswith(prefix) for p in remote)):
        raise FileExistsError(f'Zajęta nazwa treningu HF: {experiment}')
    receipt = run / '.hf_checkpoint.json'
    if mode == 'resume' and last and not same_file(run / 'weights/last.pt', last):
        saved = json.loads(receipt.read_text()) if receipt.exists() else {}
        if saved.get('revision') is None:
            raise RuntimeError('Lokalny i zdalny checkpoint różnią się.')
        revision = saved['revision']

    return checkpoint_writer(experiment, every=every, previous_revision=revision)


def checkpoint_callback(experiment, *, every=5, previous_revision=None):
    publish = checkpoint_writer(experiment, every=every, previous_revision=previous_revision)
    return lambda trainer, completed=False: publish(trainer.save_dir, trainer.epoch + 1, completed)


def attach_checkpoints(model, run, experiment, mode, every):
    publish = training_writer(run, experiment, mode, every)
    model.add_callback('on_model_save', lambda trainer: publish(run, trainer.epoch + 1))
    model.add_callback('on_train_end', lambda trainer: publish(run, trainer.epoch + 1, completed=True))


def result_url(experiment, revision):
    from urllib.parse import quote
    return f'https://huggingface.co/datasets/{REPO_ID}/tree/{revision}/' + quote(_result_prefix(experiment))


def _record_catalog(root, revision):
    write_json(root / '.hf_catalog.json', dict(repo_id=REPO_ID, revision=revision,
               sha256=digest(root / 'metadata/datasets.json')))


def catalog_revision(root, *, online=False):
    root = Path(root)
    receipt = root / '.hf_catalog.json'
    catalog = root / 'metadata/datasets.json'
    if receipt.is_file():
        item = json.loads(receipt.read_text(encoding='utf-8'))
        if item['repo_id'] == REPO_ID and catalog.is_file() and digest(catalog) == item['sha256']:
            return item['revision']
    if online and catalog.is_file():
        api = HfApi()
        sha = api.repo_info(REPO_ID, repo_type='dataset', revision=BRANCH).sha
        files = api.get_paths_info(REPO_ID, 'metadata/datasets.json', repo_type='dataset', revision=sha)
        if files and same_file(catalog, files[0]):
            return sha
    return None


def sync(data_root=None, *, dry_run=True, push_only=False):
    root = Path(data_root or ROOT / 'data').resolve()
    root.mkdir(parents=True, exist_ok=True)
    state_path = root / '.hf_sync_state.json'
    with FileLock(str(state_path) + '.lock', timeout=30):
        state = (json.loads(state_path.read_text()) if state_path.exists()
                 else {'repo_id': REPO_ID, 'files': {}})
        if state['repo_id'] != REPO_ID:
            raise ValueError('Stan dotyczy innego repozytorium.')
        previous = state['files']
        from .datasets import seal_dataset
        for receipt in (root / 'datasets').glob('**/prepared.json'):
            saved = json.loads(receipt.read_text(encoding='utf-8'))
            seal_dataset(receipt.parent, saved['identity'])
        local, _, _ = local_data_files(root)
        revision, remote = remote_files()
        remote = {name: item for name, item in remote.items() if is_data(name)}
        upload, download, conflicts = {}, {}, []
        identical = 0
        with _portable_data_files(local) as portable:
            for name in sorted(portable.keys() | remote.keys()):
                source, target, old = portable.get(name), remote.get(name), previous.get(name)
                if source is not None and target is not None:
                    if same_file(source, target):
                        identical += 1
                        continue
                    if name.startswith('datasets/') or old is None:
                        conflicts.append(name)
                        continue
                    local_changed = digest(source) != old['local']
                    remote_changed = target.blob_id != old['remote']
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
            report = dict(revision=revision, identical=identical, upload=sorted(upload),
                          download=sorted(download), conflicts=conflicts)
            if dry_run:
                return report
            if conflicts:
                raise RuntimeError('Konflikty synchronizacji:\n' + '\n'.join(conflicts))
            if push_only and download:
                raise RuntimeError('Wykryto zmiany zdalne. Najpierw sprawdź raport hf.sync().')
            new_revision = revision
            if upload:
                published = _publish(upload, remote, revision, dry_run=False,
                                     replace=set(upload) & remote.keys(), expected_revision=revision,
                                     message='Synchronizacja danych')
                new_revision = published['revision']
        if download:
            _download(download, revision, root, overwrite=True)
            folders = {root / name.removesuffix('/prepared.json') for name in download
                       if name.startswith('datasets/') and name.endswith('/prepared.json')}
            # Odbudowa jest wymagana także przy pobraniu pojedynczego brakującego pliku.
            for receipt in (root / 'datasets').glob('**/prepared.json'):
                prefix = receipt.parent.relative_to(root).as_posix() + '/'
                if any(name.startswith(prefix) for name in download):
                    folders.add(receipt.parent)
            for folder in sorted(folders):
                _restore_dataset_files(folder, root, revision)
        _, verified = remote_files(new_revision)
        local, _, _ = local_data_files(root)
        with _portable_data_files(local) as portable:
            new_state = {name: dict(local=digest(path), remote=verified[name].blob_id)
                         for name, path in portable.items() if name in verified and same_file(path, verified[name])}
        write_json(state_path, dict(repo_id=REPO_ID, files=new_state))
        if 'metadata/datasets.json' in new_state:
            _record_catalog(root, new_revision)
        return report


def auto_sync():
    from configs.settings import HF_AUTO_SYNC

    if not HF_AUTO_SYNC:
        return

    try:
        return sync(dry_run=False, push_only=True)
    except Exception as exc:
        warnings.warn(f"Nie zsynchronizowano danych: {exc}")


def download_snapshot(scope='data', *, experiment=None, revision=BRANCH, destination=None):
    sha, files = remote_files(revision)
    if scope == 'data' and experiment is None:
        selected = {p: item for p, item in files.items() if p.startswith(('frames/', 'metadata/'))}
    elif scope == 'results':
        prefix = _result_prefix(experiment) if experiment else 'results/'
        selected = {p: item for p, item in files.items() if p.startswith(prefix) and is_result(p)}
    else:
        raise ValueError('Wybierz data lub results.')
    base = Path(destination) if destination else ROOT / 'data/.hf_snapshot'
    return _download(selected, sha, base / sha / scope)


def verify_remote_sources(paths, data_root, revision=BRANCH):
    """Porównaj wskazane źródła z jedną rewizją bez modyfikowania repozytorium."""
    api = HfApi()
    sha = api.repo_info(REPO_ID, repo_type='dataset', revision=revision).sha
    local = {Path(p).relative_to(data_root).as_posix(): Path(p) for p in paths}
    names = sorted(local)
    remote = {}
    for start in range(0, len(names), 100):
        entries = api.get_paths_info(REPO_ID, names[start:start+100], repo_type='dataset', revision=sha)
        remote.update({entry.path: entry for entry in entries})
    return dict(revision=sha, checked=len(local), missing=sorted(local.keys() - remote.keys()),
                different=[n for n in names if n in remote and not same_file(local[n], remote[n])])


def sync_dataset(item):
    """Zgodność ze starszym wywołaniem bez zapisu kolejnych wersji katalogu."""
    folder = ROOT / 'data/datasets' / relative_path(item['name'])
    if not (folder / 'source.json').is_file():
        raise FileNotFoundError(f'{folder}: najpierw zapisz nazwany zbiór lub wykonaj migrację.')
    return sync_named_dataset(folder)


def remote_result_key(name, *, group=None, task=None):
    """Rozwiązuj nazwę w zakresie grupy/zadania, bez wybierania pierwszego trafienia."""
    name = relative_path(name)
    from .ml import ROOT as results_root, TRAINING_FOLDERS, _path_group, _read, _result_group
    group = _result_group(group)
    if task is not None and task not in TRAINING_FOLDERS:
        raise ValueError('Wybierz task: pig, feeder lub eating.')
    sha, files = remote_files()
    keys = {p.removeprefix('results/').rsplit('/', 1)[0] for p in files
            if p.startswith('results/') and Path(p).name in {'model.yaml', 'args.yaml', 'result.json'}}
    cards = {p.rsplit('/', 1)[0].removeprefix('results/') for p in files
             if p.startswith('results/experiments/') and p.endswith('/result/experiment.json')
             and (Path(p).parent.parent.name.startswith(name + '.v') or p == 'results/' + name + '/experiment.json')}

    candidates = {k for k in keys if k == name or Path(k).name == name} | cards
    matches = sorted(candidates)
    if group is not None or task is not None:
        # Stare runs/ i karty analiz nie kodują zadania w ścieżce. Czytamy tylko
        # metadane kandydatów, nigdy wagi ani dataset, również dla takich wyników.
        from tempfile import TemporaryDirectory
        metadata = {f'results/{key}/{marker}': files[f'results/{key}/{marker}']
                    for key in candidates for marker in ('result.json', 'experiment.json', 'model.yaml', 'checkpoint_config.json')
                    if f'results/{key}/{marker}' in files}
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            if metadata:
                _download(metadata, sha, folder, prefix='results/')
            matches = []
            for key in sorted(candidates):
                run = folder / key
                card = _read(run / 'result.json') or _read(run / 'experiment.json')
                config = _read(run / 'model.yaml')
                checkpoint = _read(run / 'checkpoint_config.json')
                stored_group = (card['group'] if 'group' in card else checkpoint['group'] if 'group' in checkpoint
                                else _path_group(results_root / key) or config.get('group'))
                stored_task = (card.get('data') or config.get('data') or {}).get('task') or config.get('task')
                if stored_task not in TRAINING_FOLDERS:
                    stored_task = next((t for t, base in TRAINING_FOLDERS.items() if key.startswith(base + '/')), None)
                if (group is None or stored_group == group) and (task is None or stored_task == task):
                    matches.append(key)
    if len(matches) != 1:
        raise ValueError(f'{name}: znalezione wyniki HF: {matches}')
    return matches[0]


def notebook_checkpoints(model, run, mode, every):
    """Próby ponowienia offline zaczynają się od sprawdzenia właściciela zdalnego runu."""
    key = run.relative_to(ROOT / 'results').as_posix()
    publish = None

    def initialize(_trainer):
        nonlocal publish
        try:
            publish = training_writer(run, key, mode, every)
        except Exception as exc:
            warnings.warn(f'Checkpoint lokalny. Błąd przygotowania synchronizacji HF: {exc}')

    def upload(trainer, completed=False):
        nonlocal publish
        epoch = trainer.epoch + 1
        if not completed and epoch != 1 and epoch % every:
            return
        try:
            if publish is None:
                publish = training_writer(run, key, mode, every)
            publish(run, epoch, completed)
        except Exception as exc:
            warnings.warn(f'Checkpoint zapisany lokalnie. Błąd synchronizacji HF: {exc}')

    model.add_callback('on_pretrain_routine_start', initialize)
    model.add_callback('on_model_save', upload)
    model.add_callback('on_train_end', lambda trainer: upload(trainer, completed=True))


def remote_dataset_version(name, version):
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        download_missing_data(folder, ['metadata/datasets.json'], BRANCH)
        versions = json.loads((folder / 'metadata/datasets.json').read_text(encoding='utf-8')).get(name, [])
        if versions and version is None:
            return versions[-1]
        for item in versions:
            if item['version'] == version:
                return item
    raise ValueError(f'Brak zbioru {name} w wersji {version}.')


def download_protocol(name):
    prefix = 'results/' + frozen_manifest_path(f'frozen/eating/{name}/v1.json').rsplit('/', 1)[0] + '/'
    sha, remote = remote_files()
    paths = [p for p in remote if p.startswith(prefix) and re.fullmatch(r'v[1-9][0-9]*\.json', p[len(prefix):])]
    if not paths:
        raise FileNotFoundError(prefix)
    path = max(paths, key=lambda p: int(Path(p).stem[1:]))
    _download({path: remote[path]}, sha, ROOT)
    manifest = ROOT / path
    return restore_case_manifest(ROOT, dict(manifest=path.removeprefix('results/'), dataset_sha256=digest(manifest)), sha)


def sync_protocol(manifest):
    key = 'results/' + frozen_manifest_path(manifest.relative_to(ROOT / 'results').as_posix())
    sha, remote = remote_files()
    return _publish({key: manifest}, remote, sha, dry_run=False, replace=(), expected_revision=sha,
                    message=f'Przypadki klasyfikacji: {manifest.parent.name}')


@contextmanager
def _portable_data_files(files):
    """Ścieżka YOLO jest lokalna. Repozytorium przechowuje przenośny YAML."""
    from tempfile import TemporaryDirectory
    import yaml
    with TemporaryDirectory() as tmp:
        portable = dict(files)
        for name, path in files.items():
            if name.startswith('datasets/') and path.name == 'dataset.yaml':
                config = yaml.safe_load(path.read_text(encoding='utf-8'))
                config['path'] = '.'
                target = Path(tmp) / (hashlib.sha256(name.encode()).hexdigest() + '.yaml')
                target.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
                portable[name] = target
        yield portable


def _named_dataset_files(folder):
    folder = Path(folder)
    prefix = 'datasets/' + relative_path(folder.relative_to(ROOT / 'data/datasets').as_posix()) + '/'
    receipt = folder / 'prepared.json'
    if receipt.is_file():
        from .datasets import seal_dataset
        saved = json.loads(receipt.read_text(encoding='utf-8'))
        seal_dataset(folder, saved['identity'])
        paths = [folder / relative_path(name) for name in saved['files']] + [receipt]
    else:
        paths = [path for path in folder.rglob('*')
                 if not any((folder / parent / 'prepared.json').is_file() or (folder / parent / 'source.json').is_file()
                            for parent in path.relative_to(folder).parents if parent != Path('.'))]
    local = {prefix + path.relative_to(folder).as_posix(): path for path in paths
             if path.is_file() and not path.is_symlink() and is_data(prefix + path.relative_to(folder).as_posix())}
    sources = folder / 'image_sources.json'
    if sources.is_file():
        for relative, source in json.loads(sources.read_text(encoding='utf-8')).items():
            source = relative_path(source)
            if not source.startswith('data/frames/'):
                raise ValueError(f'Nieprawidłowe źródło obrazu: {source}')
            local.pop(prefix + relative_path(relative), None)
            local[source.removeprefix('data/')] = ROOT / source
    source = folder / 'source.json'
    if source.is_file():
        for samples in json.loads(source.read_text(encoding='utf-8'))['samples'].values():
            for sample in samples:
                image = relative_path(sample['image'].replace('\\', '/'))
                if image.startswith('data/frames/'):
                    local[image.removeprefix('data/')] = ROOT / image
    return local


def sync_named_dataset(folder, *, dry_run=False):
    """Sprawdź i opublikuj wejście bez kopii zdjęć źródłowych ani podzbiorów."""
    folder = Path(folder)
    definition = folder / 'definition.json'
    saved = json.loads(definition.read_text(encoding='utf-8')) if definition.is_file() else {}
    if saved.get('prepare_splits') is not None:
        from .ml import load_dataset
        from .datasets import seal_dataset
        receipt = json.loads((folder / 'prepared.json').read_text(encoding='utf-8'))
        seal_dataset(folder, receipt['identity'])
        dataset = load_dataset(saved['item']['name'], task=saved['task'], version=saved['item'].get('version'),
                               identity=receipt['identity'])
        source = ROOT / 'data/datasets' / relative_path(dataset.name)
        manifest = next((source / name for name in ('source.json', 'definition.json') if (source / name).is_file()),
                        ROOT / 'data/metadata/datasets.json')
        paths = [manifest] + [path for part in saved['prepare_splits'] for path in dataset.get_images(part)]
        report = verify_remote_sources(paths, ROOT / 'data')
        if report['missing'] or report['different']:
            raise RuntimeError(f'{dataset.name}: źródła zbioru nie są zgodne z HF.')
        return dict(report, upload=[], conflicts=[])
    local = _named_dataset_files(folder)
    sha, remote = remote_files()
    with _portable_data_files(local) as portable:
        report = _publish(portable, remote, sha, dry_run=dry_run or _READ_ONLY_DATASETS.get(),
                          replace=(), expected_revision=sha, message=f'Zbiór: {folder.name}')
    if _READ_ONLY_DATASETS.get() and (report['upload'] or report['conflicts']):
        raise RuntimeError(f'{folder.name}: zbiór nie jest zgodny z HF; publikowanie danych jest wyłączone.')
    return report


def _restore_dataset_files(folder, data_root, revision):
    """Odbuduj lokalne ścieżki i dowiązania po pobraniu przenośnych plików."""
    import yaml
    from .io import atomic_write
    sources = folder / 'image_sources.json'
    if sources.is_file():
        mapping = json.loads(sources.read_text(encoding='utf-8'))
        names = [relative_path(source).removeprefix('data/') for source in mapping.values()]
        if any(not name.startswith('frames/') for name in names):
            raise ValueError('Nieprawidłowe źródła obrazów w zbiorze.')
        download_missing_data(data_root, names, revision)
        for relative, source in mapping.items():
            target = folder / relative_path(relative)
            original = data_root / relative_path(source).removeprefix('data/')
            if target.is_file():
                if digest(target) != digest(original):
                    raise ValueError(f'Zmieniony obraz: {target}')
                continue
            if target.is_symlink():
                target.unlink()
            target = _destination(folder, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                target.symlink_to(original)
            except OSError:
                try:
                    os.link(original, target)
                except OSError:
                    shutil.copyfile(original, target)
    config = folder / 'dataset/dataset.yaml'
    if config.is_file():
        data = yaml.safe_load(config.read_text(encoding='utf-8'))
        data['path'] = str(config.parent.resolve())
        atomic_write(config, yaml.safe_dump(data, sort_keys=False))
    receipt = folder / 'prepared.json'
    if receipt.is_file():
        from .datasets import seal_dataset
        saved = json.loads(receipt.read_text(encoding='utf-8'))
        seal_dataset(folder, saved['identity'])


def download_named_dataset(name, *, revision=BRANCH):
    name = relative_path(name)
    prefix = 'datasets/' + name + '/'
    sha, remote = remote_files(revision)
    # Każde zagnieżdżone wejście ma własny manifest i jest pobierane osobno.
    children = [key.rsplit('/', 1)[0] + '/' for key in remote
                if key.startswith(prefix) and key.rsplit('/', 1)[-1] in {'prepared.json', 'source.json'}
                and key.rsplit('/', 1)[0] + '/' != prefix]
    selected = {key: value for key, value in remote.items() if key.startswith(prefix) and is_data(key)
                and not any(key.startswith(child) for child in children)}
    folder = ROOT / 'data/datasets' / name
    receipt = folder / 'prepared.json'
    remote_receipt = remote.get(prefix + 'prepared.json')
    if receipt.is_file() and remote_receipt is not None and same_file(receipt, remote_receipt):
        # YAML jest już przepisany na ścieżkę tego komputera.
        selected.pop(prefix + 'dataset/dataset.yaml', None)
    _download(selected, sha, ROOT / 'data')
    _restore_dataset_files(folder, ROOT / 'data', sha)
    return folder


def _sync_result_dataset(run):
    """Synchronizuj wejście przed publikacją referencji, nigdy podczas podglądu."""
    from .datasets import restore_dataset_reference
    import yaml
    root = Path(run)
    reference = root / 'dataset_ref.json'
    if reference.is_file():
        folder = restore_dataset_reference(json.loads(reference.read_text(encoding='utf-8')))
        sync_named_dataset(folder)
    info = root / 'model.yaml'
    result = root / 'result.json'
    record = (yaml.safe_load(info.read_text(encoding='utf-8')) if info.is_file()
              else json.loads(result.read_text(encoding='utf-8')) if result.is_file() else {})
    identity = (record or {}).get('data') or {}
    manifest = identity.get('manifest')
    if manifest and manifest.startswith('data/datasets/'):
        path = ROOT / relative_path(manifest)
        if digest(path) != identity['dataset_sha256']:
            raise ValueError('Manifest przypadków zmienił się od treningu.')
        sync_named_dataset(path.parent)
    exported = identity.get('export_path')
    if exported and exported.startswith('data/datasets/'):
        folder = ROOT / relative_path(exported)
        if digest(folder / 'manifest.json') != identity['dataset_sha256']:
            raise ValueError('Manifest eksportu zmienił się od treningu.')
        sync_named_dataset(folder)
