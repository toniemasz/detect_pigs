"""Wybrane wyniki notebooków. Indeks wskazuje na kompletne, niezmienne wersje."""
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
from filelock import FileLock
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from uuid import uuid4

import yaml

from configs import settings
from .io import digest, write_json


def _root():
    root = settings.ROOT / 'results/experiments'
    if root.resolve() != root or any((root / name).is_symlink() for name in ('index.json', '.lock')):
        raise ValueError(f'Niedozwolone dowiązanie w rejestrze: {root}')
    return root


def experiment_index():
    path = _root() / 'index.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


@contextmanager
def _edit_index():
    root = _root()
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / '.lock'):
        yield experiment_index()


def _write_index(index):
    write_json(_root() / 'index.json', index)


def _ask(question):
    try:
        return input(question).strip()
    except (EOFError, OSError) as exc:
        raise RuntimeError('Zapis wymaga odpowiedzi użytkownika. Uruchom komórkę interaktywnie.') from exc
    except Exception as exc:
        if type(exc).__name__ != 'StdinNotImplementedError':
            raise
        raise RuntimeError('Ten notebook nie obsługuje pytań. Przerwano zapis.') from exc


def _version_path(item, version=None):
    number = item['current'] if version is None else version
    entry = next((v for v in item['versions'] if v['version'] == number), None)
    if entry is None:
        raise ValueError(f'Nieznana wersja eksperymentu: {number}')
    path = _root() / entry['path']
    if path.resolve() != path or not path.is_relative_to(_root()) or '..' in path.parts:
        raise ValueError('Nieprawidłowa ścieżka wersji w indeksie.')
    return path


def experiment_path(name, version=None):
    return _version_path(experiment_index()[name], version)


def _group(path):
    if path.name in ('metrics.csv', 'metrics.json', 'metrics.yaml', 'validation.json', 'contact_validation.json', 'test.json', 'metryki.csv', 'podsumowanie.csv'):
        return 'metrics'
    if path.suffix.lower() in ('.csv', '.json', '.txt'):
        return 'tables'
    if path.suffix.lower() in ('.png', '.jpg', '.jpeg', '.svg', '.webp'):
        return 'images'
    if path.suffix.lower() == '.mp4':
        return 'video'
    return None


def save_experiment(stage, *, mode, name, keep, kind, notebook, note='', models=(),
                    feeder_source=None, data=None, parameters=None, metrics=None, references=(), historical=False, original_date=None):
    """Kopiuj wybrane pliki z katalogu roboczego dopiero po decyzji o zapisie."""
    if mode not in ('none', 'ask', 'save'):
        raise ValueError('SAVE_MODE musi mieć wartość ask, save lub none.')
    if mode == 'none' or (mode == 'ask' and _ask('Zachować ten wynik? [tak/N] ').lower() != 'tak'):
        return None
    stage = Path(stage).resolve(strict=True)
    if mode == 'ask':
        name = _ask(f'Nazwa eksperymentu [{name or ""}]: ') or name
        available = {_group(path) for path in stage.rglob('*') if path.is_file()} - {None}
        if metrics is not None:
            available.add('metrics')
        keep = [group for group in keep if group in available]
        groups = _ask(f'Dostępne grupy: {", ".join(sorted(available))}. Domyślnie: {", ".join(keep)}. '
                      'Enter zachowuje wybór, minus zapisuje samą kartę: ')
        if groups:
            keep = [] if groups == '-' else groups.replace(',', ' ').split()
            if set(keep) - available:
                raise ValueError('Wybrana grupa jest niedostępna dla tego wyniku.')
    if isinstance(keep, str) or set(keep) - {'metrics', 'tables', 'images', 'video'}:
        raise ValueError('Wybierz grupy metrics, tables, images lub video.')
    if not name:
        name = _ask('Nazwa eksperymentu: ')
    with _edit_index() as index:
        while True:
            if not re.fullmatch(r'[\w-][\w. -]{0,99}', name) or name.endswith(('.', ' ')):
                raise ValueError('Podaj nazwę do 100 znaków, bez ścieżki.')
            previous = index.get(name)
            if previous is None:
                break
            print(f'Eksperyment o nazwie {name} już istnieje. Co chcesz zrobić?')
            action = _ask('1. Podaj inną nazwę  2. Zastąp wcześniejszy wynik  3. Anuluj zapis [3]: ')
            if action == '1':
                name = _ask('Nowa nazwa: ')
                continue
            if action != '2':
                return None
            old = _version_path(previous)
            print(f'Zastępujesz aktywną wersję {previous["current"]} w {old}')
            print('\n'.join(str(p.relative_to(old)) for p in sorted(old.rglob('*')) if p.is_file()))
            if _ask(f'Aby potwierdzić zastąpienie, wpisz dokładnie „{name}”: ') != name:
                return None
            break

        root = _root()
        version = len(previous['versions']) + 1 if previous else 1
        revision = root / f'{name}.v{version}.{uuid4().hex[:12]}'
        date = datetime.now(timezone.utc).isoformat(timespec='seconds')
        with TemporaryDirectory(dir=root) as tmp:
            package = Path(tmp) / 'version'
            result = package / 'result'
            result.mkdir(parents=True)
            files = {}
            for path in sorted(stage.rglob('*')):
                group = _group(path)
                if not path.is_file() or group not in keep:
                    continue
                relative = path.relative_to(stage)
                if path.resolve() != path or relative == Path('experiment.json'):
                    raise ValueError(f'Niedozwolony plik wyniku: {path}')
                target = result / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
                files[str(relative)] = group
            commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=settings.ROOT,
                                    capture_output=True, text=True).stdout.strip() or None
            model_info = [{'path': str(p), 'sha256': digest(p) if Path(p).is_file() else None}
                          for p in models if p is not None]
            card = dict(name=name, version=version, date=original_date if historical else date, registered_at=date, type=kind, notebook=notebook,
                        git_commit=None if historical else commit, historical=historical, models=model_info or None, feeder_source=feeder_source,
                        data=data, parameters=parameters, metrics=metrics if 'metrics' in keep else None,
                        files=files, references=list(map(str, references)), note=note)
            write_json(result / 'experiment.json', card)
            if previous:
                shutil.copytree(old, package / 'previous')
            package.rename(revision)
        item = index.setdefault(name, dict(versions=[], notes=[]))
        item['current'] = version
        item['versions'].append(dict(version=version, date=date, path=str((revision / 'result').relative_to(root))))
        try:
            _write_index(index)
        except OSError:
            shutil.rmtree(revision)  # własna nowa paczka, jeszcze niewidoczna w indeksie
            raise
    print(f'Zapisano {name}, wersja {version}: {revision / "result"}')
    return revision / 'result'


def add_note(name, text, version=None):
    if not text.strip():
        raise ValueError('Wpisz treść notatki.')
    with _edit_index() as index:
        item = index[name]
        number = item['current'] if version is None else version
        if number not in [v['version'] for v in item['versions']]:
            raise ValueError('Nieznana wersja.')
        item['notes'].append(dict(version=number, date=datetime.now(timezone.utc).isoformat(), text=text))
        _write_index(index)


def restore_version(name, version):
    with _edit_index() as index:
        item = index[name]
        card = _version_path(item, version) / 'experiment.json'
        if not card.is_file():
            raise FileNotFoundError(card)
        if _ask(f'Uaktywnić {name} v{version} zamiast v{item["current"]}? [tak/N] ').lower() == 'tak':
            item['current'] = version
            _write_index(index)


def detection_data(run, part=None):
    """Tożsamość zbioru ze snapshotu użytego podczas treningu."""
    folder = run / 'dataset'
    path = folder / 'experiment.yaml'
    reference = {}
    if path.is_file():
        snapshot = yaml.safe_load(path.read_text(encoding='utf-8'))
        split = snapshot['recordings']
        reference = {key: snapshot[key] for key in ('dataset_name', 'dataset_version') if key in snapshot}
        signatures = snapshot.get('samples_sha256', {})
        task = snapshot.get('class_name', 'pig')
    elif (run / 'config.yaml').is_file():
        split = yaml.safe_load((run / 'config.yaml').read_text(encoding='utf-8'))['split']
        signatures = {}
        task = 'pig'
    else:
        return dict(evaluated_split=part)
    counts = {}
    for key in split:
        listing = folder / f'{key}.txt'
        if listing.is_file():
            counts[key] = len(listing.read_text(encoding='utf-8').splitlines())
        else:
            counts[key] = len(list((folder / 'images' / key).glob('*.jpg')))
    metadata = snapshot.get('recording_metadata', {}) if path.is_file() else {}
    ids = [ident for group in split.values() for ident in group]
    recordings = ({i: {'pen': metadata[i].get('pen')} for i in ids}
                  if all(i in metadata for i in ids) else recording_data(ids))
    return dict(**reference, task=task, split=split, recordings=recordings,
                counts=counts, evaluated_split=part,
                dataset_sha256=signatures.get(part) if part else signatures or None)


def recording_data(ids, photos=()):
    from .recordings import read_registry
    ids = set(ids)
    for photo in photos:
        if photo and Path(photo).resolve().parent.parent == (settings.DATA / 'frames').resolve():
            ids.add(Path(photo).resolve().parent.name)
    if not ids:
        return {}
    try:
        registry = read_registry()
    except FileNotFoundError:
        registry = {}
    return {ident: {'pen': registry.get(ident, {}).get('pen')} for ident in sorted(ids)}


def save_training_card(run, *, mode, name, keep, notebook, note='', data=None, feeder_source=None):
    """Checkpointy i historia epok pozostają w katalogu treningu."""
    from .training import last_metrics

    if mode == 'none':
        return None
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        history = run / 'results.csv'
        if mode == 'ask' or 'tables' in keep:
            shutil.copyfile(history, stage / history.name)
        if mode == 'ask' or 'images' in keep:
            import pandas as pd
            import matplotlib.pyplot as plt
            epochs = pd.read_csv(history, skipinitialspace=True)
            epochs.columns = epochs.columns.str.strip()
            losses = [c for c in epochs if c.endswith('loss')]
            if losses:
                axis = epochs.plot(x='epoch', y=losses, xlabel='Epoka', ylabel='Strata')
                axis.figure.savefig(stage / 'loss.png', bbox_inches='tight')
                plt.close(axis.figure)
        args = yaml.safe_load((run / 'args.yaml').read_text(encoding='utf-8'))
        models = sorted((run / 'weights').glob('*.pt'))
        source = run / 'model.yaml'
        if source.is_file():
            args['initial_model'] = yaml.safe_load(source.read_text(encoding='utf-8'))
        if data is None:
            data = detection_data(run, 'val')
        return save_experiment(stage, mode=mode, name=name, keep=keep, notebook=notebook,
                               kind='training', note=note, data=data, models=models,
                               feeder_source=feeder_source, parameters=args,
                               references=[run, history, *models],
                               metrics={'last_epoch': last_metrics(run)})


def historical_results():
    """Odkrywanie tylko do odczytu, wyłącznie w znanych katalogach wyników."""
    root = settings.ROOT / 'results'
    patterns = {
        'training': ['runs/*/*/results.csv', 'eating_classification/epoch_experiments/*/results.csv',
                     'eating_classification/*_comparison/*/*/results.csv',
                     'eating_classification/sequence_comparison/*/resnet18/*/*/results.csv',
                     'eating_classification/learning_curves/*/*/results.csv', 'learning_curves/*/*/run_*/results.csv', 'training/*/results.csv', 'feeder_detection/training/*/results.csv',
                     'eating_classification/training/*/*/results.csv'],
        'evaluation': ['training/*/*/metrics.yaml', 'training/*/*/metryki.csv', 'feeder_detection/training/*/*/metrics.yaml',
                       'pig_feeder_contact/evaluation/*/metrics.json', 'eating_classification/evaluation/*/validation.json'],
        'tracking': ['tracking/*.mp4'],
        'prediction': ['training/*/video*/*.mp4', 'predictions/*.mp4', 'feeder_detection/predictions/*/detections.json',
                       'xai/*/measurements.json'],
        'contact': ['pig_feeder_contact/predictions/*/contacts.json'],
        'eating': ['eating_classification/predictions/*/predictions.json'],
    }
    return {(p if p.suffix == '.mp4' else p.parent): kind for kind, globs in patterns.items()
            for pattern in globs for p in sorted(root.glob(pattern))}


def import_historical(path, name, *, keep=('metrics',), note=''):
    """Karta wskazuje oryginał. Kopiujemy tylko jawnie wybrane artefakty."""
    path = Path(path)
    kind = historical_results()[path]
    models, data, parameters, metrics, feeder_source = [], None, None, None, None
    original_date = None
    files = [path] if path.is_file() else sorted(p for p in path.iterdir() if p.is_file())
    if kind == 'training':
        from .training import last_metrics
        models = sorted((path / 'weights').glob('*.pt'))
        metrics = {'last_epoch': last_metrics(path)}
        if (path / 'args.yaml').is_file():
            parameters = yaml.safe_load((path / 'args.yaml').read_text(encoding='utf-8'))
        if (path / 'dataset').is_dir():
            data = detection_data(path, 'val')
    elif (path / 'metrics.yaml').is_file():
        report = yaml.safe_load((path / 'metrics.yaml').read_text(encoding='utf-8'))
        metrics = report.get('metrics')
        checkpoint = report.get('checkpoint')
        if checkpoint:
            models = [path.parent / 'weights' / checkpoint]
        part = re.match(r'(?:ocena_)?(val|test)(?:_|$)', path.name)
        if part and (path.parent / 'dataset').is_dir():
            data = detection_data(path.parent, part[1])
    elif (path / 'metrics.json').is_file():
        report = json.loads((path / 'metrics.json').read_text(encoding='utf-8'))
        metrics = report.get('metrics')
    elif (path / 'metryki.csv').is_file():
        with (path / 'metryki.csv').open(encoding='utf-8-sig', newline='') as stream:
            metrics = {row['Metryka']: float(row['Wynik']) for row in csv.DictReader(stream)}
    elif (path / 'test.json').is_file():
        report = json.loads((path / 'test.json').read_text(encoding='utf-8'))
        metrics = {v: row['selected'] for v, row in report['variants'].items()}
    if (path / 'summary.json').is_file():
        summary = json.loads((path / 'summary.json').read_text(encoding='utf-8'))
        original_date = summary.get('started_at')
    if (path / 'parameters.json').is_file():
        parameters = json.loads((path / 'parameters.json').read_text(encoding='utf-8'))
        feeder_source = parameters.get('feeder_source', 'model') if kind == 'contact' else None
        models = [parameters.get(k) for k in ('pig_model', 'feeder_model')]
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for file in files:
            if file.name != 'experiment.json' and _group(file) in keep:
                shutil.copyfile(file, stage / file.name)
        return save_experiment(stage, mode='save', name=name, keep=keep, kind=kind,
                               notebook=None, note=note, references=[path], models=models,
                               parameters=parameters, metrics=metrics, data=data, feeder_source=feeder_source,
                               historical=True, original_date=original_date)


def comparison(names):
    """Porównaj metryki tej samej operacji na tych samych zweryfikowanych próbkach."""
    rows = {}
    keys = []
    for name in names:
        card = json.loads((experiment_path(name) / 'experiment.json').read_text(encoding='utf-8'))
        data = card['data'] or {}
        if card['type'] in ('training', 'evaluation') or data.get('dataset_sha256'):
            signature = data.get('dataset_sha256')
            if not signature or not card['metrics']:
                raise ValueError(f'{name}: brak metryk lub tożsamości ocenianego zbioru.')
            keys.append((card['type'], data.get('task') or card['notebook'], data.get('evaluated_split'),
                         signature, data.get('review_sha256')))
            rows[name] = card['metrics']
        else:
            if not data or not card['notebook']:
                raise ValueError(f'{name}: brak danych źródłowych do porównania.')
            inputs = dict(data)
            if 'photos' in inputs:
                inputs['photos'] = [photo['photo'] for photo in inputs['photos']]
            params = card['parameters'] or {}
            keys.append((card['type'], card['notebook'], inputs, params.get('start'), params.get('duration')))
            rows[name] = dict(parameters=params, models=card['models'], feeder_source=card['feeder_source'],
                              files=list(card['files']), metrics=card['metrics'])
    if len(rows) < 2 or any(key != keys[0] for key in keys):
        raise ValueError('Wybierz co najmniej dwa zgodne wyniki dla tego samego zbioru i zadania.')
    return rows


def dataset_experiments(dataset_name, dataset_version=None):
    """Wyniki wszystkich zapisanych wersji eksperymentów dla danego zbioru."""
    rows = []
    for name, item in experiment_index().items():
        for revision in item['versions']:
            folder = _version_path(item, revision['version'])
            card = json.loads((folder / 'experiment.json').read_text(encoding='utf-8'))
            data = card.get('data') or {}
            if data.get('dataset_name') != dataset_name:
                continue
            if dataset_version is not None and data.get('dataset_version') != dataset_version:
                continue
            rows.append({'Eksperyment': name, 'Wersja wyniku': card['version'],
                         'Wersja zbioru': data.get('dataset_version'), 'Typ': card['type'],
                         'Część': data.get('evaluated_split'), 'Data': card['date'],
                         'Model': ', '.join(Path(m['path']).parent.parent.name for m in card.get('models') or []),
                         'Wynik': str(folder), **{k: v for k, v in (card.get('metrics') or {}).items()
                                                if isinstance(v, (int, float))}})
    for folder, kind in historical_results().items():
        if kind != 'training' or not (folder / 'model.yaml').is_file():
            continue
        model = yaml.safe_load((folder / 'model.yaml').read_text(encoding='utf-8'))
        data = model.get('data') or {}
        if data.get('dataset_name') != dataset_name or dataset_version not in (None, data.get('dataset_version')):
            continue
        outcome_path = folder / 'outcome.json'
        outcome = json.loads(outcome_path.read_text(encoding='utf-8')) if outcome_path.exists() else {}
        scores = outcome.get('best/val', {})
        labels = {'metrics/precision(B)': 'Precision', 'metrics/recall(B)': 'Recall',
                  'metrics/mAP50(B)': 'mAP50', 'metrics/mAP50-95(B)': 'mAP50–95'}
        rows.append({'Eksperyment': folder.name, 'Wersja zbioru': data['dataset_version'],
                     'Typ': model['task'], 'Część': 'val', 'Data': model['started_at'],
                     'Model': model['model'], 'Wynik': str(folder), 'Status': outcome.get('status'),
                     **{labels.get(k, k): v for k, v in scores.items()}})
    return rows


def run_path(group, name, source, parameters, identity):
    """Czytelny adres wariantu, stabilny przy ponownym otwarciu notebooka."""
    import hashlib

    for segment in (group, name):
        if not re.fullmatch(r'[\w.-]+', segment) or segment in ('.', '..'):
            raise ValueError(f'Nieprawidłowa nazwa wariantu: {segment}')
    source_path = Path(source)
    source_name = source_path.relative_to(settings.ROOT).as_posix() if source_path.is_relative_to(settings.ROOT) else str(source)
    explicit_weights = source_path.is_absolute() or source_path.parent != Path('.')
    config = dict(source=source_name, parameters={k: v for k, v in parameters.items() if k != 'device'},
                  data=identity, weights=digest(source_path) if explicit_weights and source_path.is_file() else None)
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:20]
    run = settings.ROOT / 'results/runs' / group / f'{name}-{key}'
    if not explicit_weights and source_path.is_file() and (run / 'model.yaml').exists():
        original = yaml.safe_load((run / 'model.yaml').read_text(encoding='utf-8'))
        if original.get('source_sha256') and digest(source_path) != original['source_sha256']:
            raise ValueError('Plik startowy zmienił się. Podaj pełną ścieżkę, aby utworzyć nowy wariant.')
    return run


def compare_evaluations(paths):
    """Czytaj samodzielne oceny także z historycznych katalogów treningów."""
    import warnings

    reports = {str(path): json.loads(Path(path).read_text(encoding='utf-8')) for path in paths}
    protocols = {(r['name'], r.get('dataset_sha256'), json.dumps(r.get('parameters'), sort_keys=True))
                 for r in reports.values()}
    if len(protocols) > 1 or any(not r.get('dataset_sha256') or 'parameters' not in r for r in reports.values()):
        warnings.warn('Różne zbiory, podziały, parametry predykcji lub niepełne pochodzenie ocen.')
    return {path: r['metrics'] for path, r in reports.items()}
