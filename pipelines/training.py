"""Dataset z całych nagrań i historia treningu; kontynuacja dawnego modułu training."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from itertools import combinations

from configs import settings
from configs.training import OFFICIAL_MODELS, PARAMETERS
from .common import atomic_write, digest
from .import_ultralytics import label_content, parse_ndjson, parse_zip
from .metadata import read_registry, validate_split
from .video import extraction_folder, verify_extraction


def now():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, value):
    atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def approved_labels():
    """Raporty importu są potwierdzeniem weryfikacji, nie same nazwy plików TXT."""
    approvals = set()
    old_reports = []
    for path in sorted((settings.DATA / 'imports').glob('ultralytics_*.json')):
        report = json.loads(path.read_text(encoding='utf-8'))
        if report.get('confirmed_reviewed') is not True:
            continue
        if 'approvals' in report:
            approvals.update((entry['frame_id'], entry['image_sha256'], entry['label_sha256'])
                             for entry in report['approvals'])
        else:
            old_reports.append(report)
    if not old_reports:
        return approvals
    # Zgodność ze starszym importerem: odtwórz potwierdzenie z niezmienionego eksportu.
    hashes = {}
    for path in (settings.DATA / 'exports').glob('*/manifest.json'):
        for name, row in json.loads(path.read_text(encoding='utf-8'))['frames'].items():
            hashes.setdefault(Path(name).stem, set()).add(row['image_sha256'])
    for report in old_reports:
        source = Path(report['source'])
        if not source.is_file() or digest(source) != report['source_sha256']:
            continue
        parser = parse_ndjson if source.suffix.lower() == '.ndjson' else parse_zip
        for item in parser(source):
            if item.error or not item.content or not isinstance(item.source, str):
                continue
            frame = Path(item.source.replace('\\', '/')).stem
            image_hashes = hashes.get(frame, set())
            if len(image_hashes) == 1:
                approvals.add((frame, next(iter(image_hashes)),
                               hashlib.sha256(item.content.encode()).hexdigest()))
    return approvals


def recording_samples(ident, approvals):
    from PIL import Image
    _, rows = verify_extraction(ident)
    by_frame = {row['frame_id']: (image, row) for image, _, row in rows}
    labels = extraction_folder(ident) / 'labels'
    samples = []
    expected = ({frame for frame, _, _ in approvals if frame.startswith(ident + '_F')}
                | {frame for frame, (_, row) in by_frame.items() if row.get('reviewed_negative') is True})
    for frame in expected:
        if frame not in by_frame or not (labels / (frame + '.txt')).is_file():
            raise ValueError(f'{frame}: brak wcześniej zatwierdzonej klatki lub etykiety.')
    for label in sorted(labels.glob('*.txt')):
        if label.stem not in by_frame:
            raise ValueError(f'Etykieta bez klatki w ekstrakcji: {label.name}')
        image, row = by_frame[label.stem]
        text = label.read_text(encoding='utf-8-sig')
        canonical = label_content([line.split() for line in text.splitlines() if line.strip()], label)
        if not canonical:
            if row.get('reviewed_negative') is not True:
                raise ValueError(f'{label.name}: pusta etykieta bez reviewed_negative=true w JSON klatki.')
        elif (label.stem, row['image_sha256'], hashlib.sha256(canonical.encode()).hexdigest()) not in approvals:
            raise ValueError(f'{label.name}: brak potwierdzenia weryfikacji tej wersji obrazu i etykiety w raportach importu.')
        with Image.open(image) as decoded:
            if decoded.size != (row['width'], row['height']):
                raise ValueError(f'{image.name}: wymiary niezgodne z metadanymi.')
            decoded.verify()
        samples.append({'recording_id': ident, 'frame_id': label.stem,
                        'image': str(image.resolve()), 'label': str(label.resolve()),
                        'image_sha256': row['image_sha256'], 'label_sha256': digest(label),
                        'boxes': len(canonical.splitlines()), 'text': text,
                        'reviewed_negative': not bool(canonical)})
    return samples


def available_recordings():
    approvals = approved_labels()
    available = {}
    for ident in read_registry():
        if not (extraction_folder(ident) / 'extraction.json').is_file():
            continue
        try:
            samples = recording_samples(ident, approvals)
            available[ident] = {'images': len(samples), 'boxes': sum(s['boxes'] for s in samples), 'error': None}
        except (ValueError, OSError, KeyError) as exc:
            available[ident] = {'images': None, 'boxes': None, 'error': str(exc)}
    return available


def leakage_warnings(split, records):
    warnings = []
    for left, right in combinations(split, 2):
        for a in split[left]:
            for b in split[right]:
                same_pen = all(records[a].get(key) is not None and str(records[a][key]).strip()
                               and records[a][key] == records[b].get(key)
                               for key in ('farm', 'building', 'pen'))
                if same_pen:
                    warnings.append(f'{a} ({left}) i {b} ({right}): ta sama ferma, budynek i kojec.')
    return warnings


def select_device(device='auto'):
    if device != 'auto':
        if device not in ('cpu', 'mps') and not re.fullmatch(r'(?:cuda:)?[0-9]+', str(device)):
            raise ValueError('Urządzenie: auto, cpu, mps lub numer CUDA (np. 0).')
        return str(device).removeprefix('cuda:')
    import torch
    if torch.cuda.is_available():
        return '0'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def training_options(mode, model, parameters=None, device='auto'):
    if mode not in ('scratch', 'pretrained', 'finetune'):
        raise ValueError('Tryb: scratch, pretrained albo finetune.')
    params = {**PARAMETERS, **(parameters or {})}
    if set(params) != set(PARAMETERS):
        raise ValueError('Nieznane parametry treningu.')
    for key, value in params.items():
        minimum = 0 if key in ('seed', 'patience') else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f'{key}: wymagana liczba całkowita >= {minimum}.')
    model = str(model).strip()
    suffix = '.yaml' if mode == 'scratch' else '.pt'
    if Path(model).suffix.lower() not in (('.yaml', '.yml') if mode == 'scratch' else ('.pt',)):
        raise ValueError(f'{mode}: wymagany plik {suffix}.')
    official = model in {name + suffix for name in OFFICIAL_MODELS}
    path = Path(model).expanduser()
    if path.is_file():
        model = str(path.resolve())
        source = {'kind': 'local', 'path': model, 'sha256': digest(path)}
    elif official and mode != 'finetune':
        source = {'kind': 'official', 'identifier': model, 'sha256': None}
    else:
        raise FileNotFoundError(f'Brak lokalnego modelu: {model}')
    parent_id = None
    if mode == 'finetune':
        if path.name not in ('best.pt', 'last.pt'):
            raise ValueError('Dotrenowanie wymaga best.pt lub last.pt poprzedniego eksperymentu.')
        parent = path.resolve().parent.parent
        config = parent / 'config.yaml'
        if not config.is_file():
            raise ValueError('Nie można ustalić ID eksperymentu źródłowego (brak config.yaml).')
        parent_id = json.loads(config.read_text(encoding='utf-8'))['experiment_id']
    params['device'] = select_device(device)
    return {'mode': mode, 'model': model, 'model_source': source,
            'source_experiment_id': parent_id, 'parameters': params}


def code_snapshot(run):
    commit = subprocess.run(['git', '-C', str(settings.ROOT), 'rev-parse', 'HEAD'],
                            capture_output=True, text=True)
    status = subprocess.run(['git', '-C', str(settings.ROOT), 'status', '--short'],
                            capture_output=True, text=True)
    files = [*settings.ROOT.glob('pipelines/*.py'), *settings.ROOT.glob('configs/*.py')]
    if (settings.ROOT / 'pyproject.toml').is_file():
        files.append(settings.ROOT / 'pyproject.toml')
    hashes = {}
    for path in files:
        relative = path.relative_to(settings.ROOT)
        destination = run / 'code' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        hashes[str(relative)] = digest(destination)
    return {'commit': commit.stdout.strip() if commit.returncode == 0 else None,
            'working_tree_status': status.stdout.strip() if status.returncode == 0 else None,
            'snapshot_sha256': hashes}


def prepare_training(split, mode, model, *, parameters=None, device='auto'):
    records = read_registry()
    split = validate_split(split, records)
    if not split['train'] or not split['val']:
        raise ValueError('Wybierz co najmniej jedno nagranie do train i val.')
    options = training_options(mode, model, parameters, device)
    approvals = approved_labels()
    samples = []
    for part, ids in split.items():
        for ident in ids:
            selected = recording_samples(ident, approvals)
            if not selected:
                raise ValueError(f'{ident}: brak zatwierdzonych etykiet.')
            samples.extend({**sample, 'split': part} for sample in selected)
    seen = {}
    for sample in samples:
        key = sample['image_sha256']
        if key in seen and seen[key] != sample['split']:
            raise ValueError(f"Identyczna zawartość zdjęcia w różnych zbiorach: {sample['frame_id']}")
        seen[key] = sample['split']
    root = (settings.ROOT / 'results' / 'training').resolve()
    root.mkdir(parents=True, exist_ok=True)
    number = 1
    while True:
        run = root / f'train_{number:04d}'
        try:
            run.mkdir()
            break
        except FileExistsError:
            number += 1
    counts = {part: {'images': 0, 'boxes': 0} for part in split}
    manifest = []
    for sample in samples:
        part = sample['split']
        target = run / 'dataset' / 'images' / part / (sample['frame_id'] + '.jpg')
        label = run / 'dataset' / 'labels' / part / (sample['frame_id'] + '.txt')
        target.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(sample['image'])
        atomic_write(label, sample['text'])
        counts[part]['images'] += 1
        counts[part]['boxes'] += sample['boxes']
        manifest.append({key: value for key, value in sample.items() if key != 'text'})
    dataset = {'path': str(run / 'dataset'), 'train': 'images/train', 'val': 'images/val', 'names': {0: 'pig'}}
    if split['test']:
        dataset['test'] = 'images/test'
    save_json(run / 'dataset.yaml', dataset)  # JSON jest podzbiorem YAML.
    with (run / 'dataset_manifest.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    config = {'experiment_id': run.name, 'created_at': now(), **options, 'split': split,
              'counts': counts, 'recordings': {ident: records[ident] for ids in split.values() for ident in ids},
              'leakage_warnings': leakage_warnings(split, records), 'code': code_snapshot(run)}
    config['immutable_sha256'] = {name: digest(run / name) for name in ('dataset.yaml', 'dataset_manifest.csv')}
    save_json(run / 'config.yaml', config)
    save_json(run / 'summary.json', {'experiment_id': run.name, 'status': 'prepared', 'attempts': [],
                                    'config_sha256': digest(run / 'config.yaml')})
    return run


def verify_training_data(run, config):
    summary = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
    if digest(run / 'config.yaml') != summary['config_sha256']:
        raise ValueError('Zmieniono niezmienną konfigurację eksperymentu.')
    for name, expected in config['immutable_sha256'].items():
        if digest(run / name) != expected:
            raise ValueError(f'Zmieniono opis eksperymentu: {name}')
    with (run / 'dataset_manifest.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        image = run / 'dataset' / 'images' / row['split'] / (row['frame_id'] + '.jpg')
        label = run / 'dataset' / 'labels' / row['split'] / (row['frame_id'] + '.txt')
        for path, expected in ((Path(row['image']), row['image_sha256']),
                               (Path(row['label']), row['label_sha256']),
                               (image, row['image_sha256']), (label, row['label_sha256'])):
            if digest(path) != expected:
                raise ValueError(f'Zmieniono dane eksperymentu: {path}')
        text = label.read_text(encoding='utf-8-sig')
        content = label_content([line.split() for line in text.splitlines() if line.strip()], label)
        if not content and row['reviewed_negative'] != 'True':
            raise ValueError(f'Niepotwierdzona etykieta negatywna: {label}')
    return rows


def acquire_lock(run):
    lock = run / '.training.lock'
    if lock.exists():
        previous = json.loads(lock.read_text())
        if previous['host'] != socket.gethostname():
            raise RuntimeError('Eksperyment zablokowany przez inny komputer.')
        try:
            os.kill(previous['pid'], 0)
        except ProcessLookupError:
            lock.unlink()
        else:
            raise RuntimeError('Ten eksperyment jest już uruchomiony.')
    with lock.open('x') as stream:
        json.dump({'pid': os.getpid(), 'host': socket.gethostname()}, stream)
    return lock


def history_metrics(run):
    path = run / 'results.csv'
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding='utf-8', newline='') as stream:
        for raw in csv.DictReader(stream):
            row = {}
            for key, value in raw.items():
                if key is None:
                    continue
                try:
                    number = float(value)
                    row[key.strip()] = number if math.isfinite(number) else None
                except (ValueError, TypeError):
                    row[key.strip()] = None
            rows.append(row)
    return rows


def clean_previews(run):
    for path in run.glob('*.jpg'):
        if re.fullmatch(r'(train_batch[0-9]+|val_batch[0-9]+_(labels|pred))\.jpg', path.name):
            path.unlink()


def disable_loggers(engine):
    for callbacks in engine.callbacks.values():
        callbacks[:] = [fn for fn in callbacks if not fn.__module__.startswith('ultralytics.utils.callbacks.')
                        or fn.__module__ == 'ultralytics.utils.callbacks.base']


def train_model(run, *, resume=False, device=None):
    """Wywoływać po świadomym potwierdzeniu; resume zachowuje dataset i katalog."""
    run = Path(run).resolve()
    config = json.loads((run / 'config.yaml').read_text(encoding='utf-8'))
    verify_training_data(run, config)
    summary = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
    if resume:
        if summary['status'] not in ('running', 'failed', 'interrupted'):
            raise ValueError('Można wznowić tylko przerwany lub nieudany trening.')
        model_path = run / 'weights' / 'last.pt'
        if not model_path.is_file():
            raise FileNotFoundError('Brak last.pt; wznowienie wymaga ukończenia przynajmniej jednej epoki.')
    else:
        if summary['status'] != 'prepared' or (run / 'results.csv').exists() or (run / 'weights').exists():
            raise FileExistsError('Eksperyment został już uruchomiony. Wybierz wznowienie lub nowy eksperyment.')
        model_path = config['model']
        source = config['model_source']
        if source['kind'] == 'local' and digest(Path(source['path'])) != source['sha256']:
            raise ValueError('Zmieniono wybrane wagi lub architekturę.')
    attempt = {'started_at': now(), 'ended_at': None, 'status': 'running', 'resume': resume,
               'device': select_device(device) if device is not None else config['parameters']['device']}
    lock = acquire_lock(run)
    for previous in summary['attempts']:
        if previous['status'] == 'running':
            previous.update(status='interrupted', duration_seconds=None,
                            error='Poprzedni proces zakończył się bez zapisu statusu.')
    summary['attempts'].append(attempt)
    summary.update(status='running', started_at=summary.get('started_at', attempt['started_at']), ended_at=None)
    try:
        save_json(run / 'summary.json', summary)
        from ultralytics import YOLO
        model = YOLO(str(model_path), task='detect')
        if model.task != 'detect':
            raise ValueError('Model nie jest modelem detection.')
        if resume:
            ckpt = model.ckpt or {}
            if ckpt.get('epoch', -1) < 0 or ckpt.get('optimizer') is None:
                raise ValueError('last.pt nie zawiera stanu optymalizatora i epoki; nie można wykonać resume.')
            if ckpt['epoch'] + 1 >= config['parameters']['epochs']:
                raise ValueError('Checkpoint osiągnął już zaplanowaną liczbę epok.')
            args = ckpt.get('train_args', {})
            if (Path(args.get('save_dir', '')).resolve() != run
                    or Path(args.get('data', '')).resolve() != run / 'dataset.yaml'):
                raise ValueError('Checkpoint pochodzi z innego eksperymentu lub datasetu.')
        checkpoint = getattr(model, 'ckpt_path', None)
        runtime = {'started_at': attempt['started_at'], 'versions': {},
                   'resolved_model': str(checkpoint) if checkpoint else str(model_path),
                   'weights_sha256': digest(Path(checkpoint)) if checkpoint and Path(checkpoint).is_file() else None,
                   'architecture': getattr(model.model, 'yaml', None)}
        for package in ('ultralytics', 'torch'):
            try:
                runtime['versions'][package] = version(package)
            except PackageNotFoundError:
                runtime['versions'][package] = None
        runtime_path = run / f'runtime_{len(summary["attempts"]):02d}.json'

        def on_start(trainer):
            # Wyłącz integracje loggerów dla tego uruchomienia, bez zmiany ustawień użytkownika.
            disable_loggers(trainer)
            if Path(trainer.save_dir).resolve() != run:
                raise ValueError('Ultralytics wskazał inny katalog wyników.')
            runtime['actual_parameters'] = {key: str(value) if isinstance(value, Path) else value
                                            for key, value in vars(trainer.args).items()}
            runtime['device'] = str(trainer.device)
            optimizer = getattr(trainer, 'optimizer', None)
            if optimizer is not None:
                runtime['optimizer'] = {'name': type(optimizer).__name__,
                                        'groups': [{key: value for key, value in group.items() if key != 'params'}
                                                   for group in optimizer.param_groups]}
            save_json(runtime_path, runtime)

        def on_save(trainer):
            if trainer.best_fitness == trainer.fitness:
                summary['best_epoch'] = trainer.epoch + 1
            rows = history_metrics(run)
            summary['epochs_completed'] = int(rows[-1]['epoch']) if rows and rows[-1].get('epoch') else None
            save_json(run / 'summary.json', summary)

        model.add_callback('on_pretrain_routine_start', on_start)
        model.add_callback('on_train_start', on_start)
        model.add_callback('on_model_save', on_save)
        save_json(runtime_path, runtime)
        kwargs = {'data': str(run / 'dataset.yaml'), 'project': str(run.parent), 'name': run.name,
                  'save_dir': str(run), 'exist_ok': True, 'cache': False,
                  'plots': True, 'save': True, 'save_period': -1, 'val': True,
                  'device': attempt['device']}
        if resume:
            # Natywne wznowienie stanu epoki, optymalizatora, schedulera i EMA.
            kwargs['resume'] = True
        else:
            kwargs.update(config['parameters'], device=attempt['device'], resume=False,
                          pretrained=config['mode'] != 'scratch')
        results = model.train(**kwargs)
        for name in ('weights/best.pt', 'weights/last.pt', 'results.csv'):
            if not (run / name).is_file():
                raise FileNotFoundError(f'Ultralytics nie zapisał wymaganego pliku: {name}')
        validation = getattr(results, 'results_dict', None)
        summary['best_checkpoint_validation'] = {key: float(value) if math.isfinite(float(value)) else None
                                                 for key, value in (validation or {}).items()}
        summary['status'] = attempt['status'] = 'completed'
    except BaseException as exc:
        summary['status'] = attempt['status'] = 'interrupted' if isinstance(exc, (KeyboardInterrupt, SystemExit)) else 'failed'
        attempt['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        attempt['ended_at'] = summary['ended_at'] = now()
        attempt['duration_seconds'] = (datetime.fromisoformat(attempt['ended_at'])
                                       - datetime.fromisoformat(attempt['started_at'])).total_seconds()
        try:
            durations = [item.get('duration_seconds') for item in summary['attempts']]
            summary['duration_seconds'] = sum(durations) if all(value is not None for value in durations) else None
            rows = history_metrics(run)
            summary['epochs_completed'] = int(rows[-1]['epoch']) if rows and rows[-1].get('epoch') else None
            summary['last_epoch_metrics'] = rows[-1] if rows else None
            summary['best_epoch_metrics'] = next((row for row in rows if row.get('epoch') == summary.get('best_epoch')), None)
            summary['checkpoint_sha256'] = {name: digest(run / 'weights' / name)
                                             for name in ('best.pt', 'last.pt') if (run / 'weights' / name).is_file()}
            clean_previews(run)
            save_json(run / 'summary.json', summary)
        finally:
            lock.unlink(missing_ok=True)
    return run


def test_model(run, checkpoint='best.pt', *, device='auto'):
    """Oddzielna, świadomie wywoływana ocena test; nigdy nie jest częścią treningu."""
    run = Path(run).resolve()
    config = json.loads((run / 'config.yaml').read_text(encoding='utf-8'))
    if not config['split']['test']:
        raise ValueError('Eksperyment nie ma zarezerwowanego zbioru test.')
    if checkpoint not in ('best.pt', 'last.pt'):
        raise ValueError('Wybierz best.pt lub last.pt tego eksperymentu.')
    verify_training_data(run, config)
    weights = run / 'weights' / checkpoint
    weight_hash = digest(weights)
    destination = run / 'test' / (Path(checkpoint).stem + '_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    destination.mkdir(parents=True, exist_ok=False)
    report = {'experiment_id': run.name, 'checkpoint': checkpoint, 'checkpoint_sha256': weight_hash,
              'split': 'test', 'started_at': now(), 'status': 'running'}
    save_json(destination / 'summary.json', report)
    try:
        from ultralytics import YOLO
        model = YOLO(str(weights), task='detect')
        model.add_callback('on_val_start', disable_loggers)
        results = model.val(
            data=str(run / 'dataset.yaml'), split='test', device=select_device(device),
            project=str(destination.parent), name=destination.name, exist_ok=True, plots=True)
        report['metrics'] = {key: float(value) if math.isfinite(float(value)) else None
                             for key, value in results.results_dict.items()}
        report['status'] = 'completed'
    except BaseException as exc:
        report['status'] = 'interrupted' if isinstance(exc, (KeyboardInterrupt, SystemExit)) else 'failed'
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        report['ended_at'] = now()
        clean_previews(destination)
        save_json(destination / 'summary.json', report)
    return destination


def train_from_dialog():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    available = available_recordings()
    records = read_registry()
    root = tk.Tk()
    root.title('detect_pigs — trening YOLO')
    root.geometry('920x720')
    root.minsize(700, 550)
    selection = {}
    mode = tk.StringVar(value='scratch')
    model = tk.StringVar(value='yolo11n.yaml')
    device = tk.StringVar(value='auto')
    result = {}
    main = ttk.Frame(root, padding=12)
    main.pack(fill='both', expand=True)
    ttk.Label(main, text='Całe nagrania — wybierz train i val; test jest opcjonalny.').pack(anchor='w')
    canvas = tk.Canvas(main, height=230, highlightthickness=0)
    scroll = ttk.Scrollbar(main, orient='vertical', command=canvas.yview)
    scroll.pack(side='right', fill='y')
    canvas.pack(fill='both', expand=True)
    canvas.configure(yscrollcommand=scroll.set)
    table = ttk.Frame(canvas)
    canvas.create_window((0, 0), window=table, anchor='nw')
    table.bind('<Configure>', lambda event: canvas.configure(scrollregion=canvas.bbox('all')))
    for col, title in enumerate(('Nagranie', 'Oznaczone / problem', 'Pomiń', 'Train', 'Val', 'Test')):
        ttk.Label(table, text=title).grid(row=0, column=col, padx=8, pady=3)
    for index, (ident, info) in enumerate(available.items(), 1):
        ttk.Label(table, text=ident).grid(row=index, column=0, padx=8, sticky='w')
        text = str(info['images']) if not info['error'] else info['error']
        ttk.Label(table, text=text, wraplength=330).grid(row=index, column=1, padx=8, sticky='w')
        value = selection[ident] = tk.StringVar(value='')
        for col, part in enumerate(('', 'train', 'val', 'test'), 2):
            button = ttk.Radiobutton(table, variable=value, value=part)
            button.grid(row=index, column=col, padx=12)
            if info['error'] or not info['images']:
                button.state(['disabled'])
    if not available:
        ttk.Label(table, text='Brak ukończonych ekstrakcji.').grid(row=1, column=0, columnspan=6)
    options = ttk.LabelFrame(main, text='Tryb i model', padding=8)
    options.pack(fill='x', pady=8)
    modes = (('Od zera', 'scratch'), ('Gotowe wagi', 'pretrained'),
             ('Dotrenowanie — nowy eksperyment', 'finetune'), ('Wznowienie — ten sam eksperyment', 'resume'))

    def change_mode():
        if mode.get() == 'scratch':
            model.set('yolo11n.yaml')
        elif mode.get() == 'pretrained':
            model.set('yolo11n.pt')
        else:
            model.set('')
        suffix = '.yaml' if mode.get() == 'scratch' else '.pt'
        model_box.configure(values=[name + suffix for name in OFFICIAL_MODELS])
        for widget in parameter_widgets:
            widget.configure(state='disabled' if mode.get() == 'resume' else 'normal')

    for col, (title, value) in enumerate(modes):
        ttk.Radiobutton(options, text=title, variable=mode, value=value, command=change_mode).grid(row=0, column=col, padx=4)
    model_box = ttk.Combobox(options, textvariable=model, values=[name + '.yaml' for name in OFFICIAL_MODELS], width=55)
    model_box.grid(row=1, column=0, columnspan=3, sticky='ew', pady=6)

    def browse_model():
        if mode.get() == 'resume':
            value = filedialog.askdirectory(parent=root, initialdir=str(settings.ROOT / 'results/training'),
                                             title='Wybierz katalog przerwanego eksperymentu train_…')
            if value:
                model.set(value)
        else:
            extension = '*.yaml *.yml' if mode.get() == 'scratch' else '*.pt'
            value = filedialog.askopenfilename(parent=root, title='Wybierz lokalną architekturę lub wagi',
                                               filetypes=[('Model YOLO', extension)])
            if value:
                model.set(value)

    ttk.Button(options, text='Wybierz plik / eksperyment…', command=browse_model).grid(row=1, column=3)
    ttk.Label(options, text='Oficjalne wagi mogą zostać pobrane dopiero po potwierdzeniu treningu.').grid(row=2, column=0, columnspan=4, sticky='w')
    params_frame = ttk.LabelFrame(main, text='Parametry', padding=8)
    params_frame.pack(fill='x')
    parameter_values, parameter_widgets = {}, []
    for col, (key, default) in enumerate(PARAMETERS.items()):
        ttk.Label(params_frame, text=key).grid(row=0, column=col, padx=6)
        value = parameter_values[key] = tk.StringVar(value=str(default))
        entry = ttk.Entry(params_frame, textvariable=value, width=10)
        entry.grid(row=1, column=col, padx=6)
        parameter_widgets.append(entry)
    ttk.Label(params_frame, text='device').grid(row=0, column=len(PARAMETERS))
    ttk.Combobox(params_frame, textvariable=device, values=('auto', 'cpu', 'mps', '0'), width=10).grid(row=1, column=len(PARAMETERS))

    def submit():
        try:
            if mode.get() == 'resume':
                run = Path(model.get()).expanduser().resolve()
                config = json.loads((run / 'config.yaml').read_text(encoding='utf-8'))
                summary = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
                if summary['status'] not in ('running', 'failed', 'interrupted') or not (run / 'weights/last.pt').is_file():
                    raise ValueError('Wybierz przerwany eksperyment z weights/last.pt.')
                verify_training_data(run, config)
                description = (f"Wznowienie: {run.name}\nDataset i parametry pozostają zgodne z eksperymentem.\n"
                               f"Podział: {config['split']}\nParametry: {config['parameters']}\nUrządzenie: {select_device(device.get())}")
                action = {'run': run, 'resume': True, 'device': device.get()}
            else:
                split = {part: [ident for ident, value in selection.items() if value.get() == part]
                         for part in ('train', 'val', 'test')}
                validate_split(split, records)
                if not split['train'] or not split['val']:
                    raise ValueError('Wybierz całe nagrania do train i val.')
                parameters = {key: int(value.get()) for key, value in parameter_values.items()}
                options = training_options(mode.get(), model.get(), parameters, device.get())
                counts = {part: sum(available[ident]['images'] for ident in ids) for part, ids in split.items()}
                warnings = leakage_warnings(split, records)
                description = (f"Tryb: {mode.get()}\nModel: {options['model']}\n"
                               f"Nagrania: {split}\nOznaczone zdjęcia: {counts}\nParametry: {options['parameters']}")
                if options['model_source']['kind'] == 'official' and mode.get() == 'pretrained':
                    description += '\nZezwalasz na pobranie wybranych oficjalnych wag, jeśli ich brakuje.'
                if warnings:
                    description += '\n\nUWAGA — możliwy przeciek danych:\n' + '\n'.join(warnings)
                action = {'split': split, 'mode': mode.get(), 'model': model.get(),
                          'parameters': parameters, 'device': device.get()}
            if messagebox.askokcancel('Potwierdź uruchomienie treningu', description + '\n\nUruchomić trening?', parent=root):
                result.update(action)
                root.destroy()
        except (ValueError, OSError, KeyError, RuntimeError) as exc:
            messagebox.showerror('Nie można rozpocząć treningu', str(exc), parent=root)

    buttons = ttk.Frame(main)
    buttons.pack(fill='x', pady=12)
    ttk.Button(buttons, text='Anuluj', command=root.destroy).pack(side='right')
    ttk.Button(buttons, text='Podsumowanie i potwierdzenie…', command=submit).pack(side='right', padx=8)
    root.mainloop()
    if not result:
        print('Trening anulowany; nie uruchomiono modelu.')
        return None
    if result.get('resume'):
        return train_model(result['run'], resume=True, device=result['device'])
    run = prepare_training(**result)
    print(f'Eksperyment: {run}')
    return train_model(run)
