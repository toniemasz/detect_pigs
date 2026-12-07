"""Podział całych nagrań i przygotowanie list zdjęć YOLO."""
from contextlib import contextmanager
import hashlib
import json
import re
import shutil
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from configs import settings
from .annotations import parse_ndjson, parse_zip, txt_content
from .exports import export_manifests
from .feeder import export_feeder_labels
from .frames import extraction_folder, read_extraction, verify_extraction
from .io import atomic_write, digest
from .recordings import file_identity, read_registry
from services.huggingface import auto_sync


TRAINING_DIR = settings.ROOT / 'results/training'
SPLIT_LABELS = {'train': 'Treningowy', 'val': 'Walidacyjny', 'test': 'Testowy'}


def dataset_catalog():
    """Nazwane, niezmienne zbiory oraz odczyt historycznego katalogu."""
    path = settings.DATA / 'metadata/datasets.json'
    old = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    catalog = {}
    for name, versions in old.items():
        for item in versions:
            unique = name if item is versions[-1] else f"{name}__legacy_v{item['version']}"
            catalog[unique] = [dict(item, name=unique)]
    aliases = dataset_aliases().get('names', {})
    catalog = {aliases.get(name, name): [dict(items[0], name=aliases.get(name, name))]
               for name, items in catalog.items() if 'verification' not in name}
    for source in (settings.DATA / 'datasets').glob('**/source.json'):
        name = source.parent.relative_to(settings.DATA / 'datasets').as_posix()
        item = json.loads(source.read_text(encoding='utf-8'))
        catalog[name] = [dict(item, name=name)]
    return catalog


def load_dataset(name, version=None):
    # Wersja jest akceptowana wyłącznie przy odczycie dawnych referencji.
    if version is not None:
        path = settings.DATA / 'metadata/datasets.json'
        old = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        for item in old.get(name, []):
            if item['version'] == version:
                return item
    name = dataset_aliases().get('names', {}).get(name, name)
    items = dataset_catalog().get(name)
    if not items:
        raise ValueError(f'Nieznany zbiór: {name}')
    if version is not None and items[0].get('version') != version:
        raise ValueError(f'Brak zbioru {name} w wersji {version}.')
    return items[0]


def recording_lighting(record):
    # Kojce X3 i X4 są jaśniejsze mimo opisów „Słabe oświetlenie”.
    if str(record.get('pen') or '').strip().endswith(('3', '4')):
        return 'bright'
    return 'dark' if 'słabe oświetlenie' in (record.get('description') or '').casefold() else 'bright'


def pen_key(ident, records):
    pen = tuple(str(records[ident].get(key) or '').strip() for key in ('farm', 'building', 'pen'))
    return pen if all(value and value != '-' for value in pen) else (ident,)


def dataset_reference(dataset):
    return dict(dataset_name=dataset['name'], **({'dataset_version': dataset.get('version')} if dataset.get('version') is not None else {}))


def capture_samples(ids):
    """Zamroź listę klatek i treść zatwierdzonych etykiet, nie kopiując filmów."""
    approvals = approved_labels()
    captured = {}
    for ident in sorted(ids):
        folder = extraction_folder(ident)
        if not (folder / 'extraction.json').exists() or not read_extraction(ident)['complete']:
            captured[ident] = []
            continue
        samples = recording_samples(ident, approvals, verify_images=False)
        with TemporaryDirectory() as tmp:
            feeder_samples = export_feeder_labels(samples, folder, Path(tmp))
            feeders = {image.name: label.read_bytes().decode('utf-8') for image, label, _, _ in feeder_samples}
        captured[ident] = [dict(image=image.relative_to(settings.ROOT).as_posix(), image_sha256=image_hash,
                                pig_label=label.read_bytes().decode('utf-8'), feeder_label=feeders.get(image.name))
                           for image, label, image_hash, _ in samples]
    return captured


def save_dataset(name, split, targets=None, *, lighting='all', purpose=None,
                 source=None, task=None, sync_after=True):
    """Zapisz nową nazwę bez aktualizacji istniejącego składu."""
    from datetime import datetime, timezone
    from filelock import FileLock
    from .io import write_new
    if not re.fullmatch(r'[\w-][\w. -]{0,99}', name) or name.endswith(('.', ' ')):
        raise ValueError('Nazwa zbioru: do 100 znaków, bez ścieżki.')
    records = source['recording_metadata'] if source else read_registry()
    split = {part: sorted(split.get(part, [])) for part in SPLIT_LABELS}
    validate_split(split, records)
    conflicts = leakage_warnings(split, records)
    if conflicts:
        raise ValueError(conflicts[0])
    ids = [ident for group in split.values() for ident in group]
    samples = {i: source['samples'][i] for i in ids} if source else capture_samples(ids)
    hashes = {}
    for part, group in split.items():
        for ident in group:
            for sample in samples[ident]:
                if hashes.setdefault(sample['image_sha256'], part) != part:
                    raise ValueError('Identyczny obraz występuje w różnych częściach.')
    item = dict(schema_version=2, name=name, purpose='training' if split['train'] else 'evaluation',
                created_at=datetime.now(timezone.utc).isoformat(), lighting=lighting,
                targets=targets or {}, recordings=split, samples=samples,
                recording_metadata={i: records[i] for i in ids}, task=task or 'pig')
    root = settings.DATA / 'datasets'
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / '.catalog.lock'):
        if name in dataset_catalog():
            raise FileExistsError(f'{name}: wybierz nową nazwę zbioru.')
        folder = root / name
        folder.mkdir(exist_ok=True)
        write_new(folder / 'source.json', json.dumps(item, ensure_ascii=False, indent=2).encode())
    if sync_after:
        from .huggingface import sync_named_dataset
        import warnings
        try:
            sync_named_dataset(folder)
        except Exception as exc:
            warnings.warn(f'Zbiór zapisany lokalnie. Błąd synchronizacji HF: {exc}')
    return item


def suggest_additions(dataset, ids):
    """Proponuj tylko nowe nagrania; zapisane przydziały pozostają stałe."""
    records = read_registry()
    split = {part: list(group) for part, group in dataset['recordings'].items()}
    known = {i for group in split.values() for i in group}
    groups = {}
    for ident in sorted(set(ids) - known):
        if dataset['lighting'] != 'all' and recording_lighting(records[ident]) != dataset['lighting']:
            continue
        groups.setdefault(pen_key(ident, records), []).append(ident)
    # Powtarzalna kolejność niezależna od nazw i kolejności dodawania plików.
    ordered = sorted(groups.items(), key=lambda item: hashlib.sha256(repr(item[0]).encode()).hexdigest())
    total = len(known) + sum(map(len, groups.values()))
    for pen, new in ordered:
        existing = [part for part, group in split.items() if any(pen_key(i, records) == pen for i in group)]
        choices = existing or [part for part, target in dataset['targets'].items() if target > 0]
        # Uwzględnij brakującą liczbę nagrań i udział oświetlenia w danej części.
        kind = recording_lighting(records[new[0]])
        kind_total = sum(recording_lighting(records[i]) == kind for i in known | set(ids))
        part = max(choices, key=lambda p: (
            total * dataset['targets'][p] / 100 - len(split[p])
            + kind_total * dataset['targets'][p] / 100
            - sum(recording_lighting(records[i]) == kind for i in split[p])))
        split[part].extend(new)
    return {part: sorted(group) for part, group in split.items()}


def saved_split(recording_ids=None, *, dataset_name='jasne_v1', dataset_version=None):
    dataset = load_dataset(dataset_name, dataset_version)
    split = dataset['recordings']
    if recording_ids is not None:
        ids = set(recording_ids)
        selected = {i for group in split.values() for i in group}
        if ids - selected:
            raise ValueError(f'Nagrania spoza wybranego zbioru: {sorted(ids - selected)}')
        split = {part: [i for i in group if i in ids] for part, group in split.items()}
    return validate_split(split, dataset['recording_metadata'], purpose=dataset['purpose'])


def print_split(split, counts=None):
    """Czytelny podgląd używanego podziału w notebookach."""
    records = read_registry()
    total = sum(map(len, split.values()))
    for part, label in SPLIT_LABELS.items():
        ids = split[part]
        samples = f", próbki: {counts[part]}" if counts is not None else ''
        print(f'{label} ({part}): {len(ids)} nagrań ({len(ids) / total:.1%}){samples}' if total
              else f'{label} ({part}): 0 nagrań{samples}')
        for ident in ids:
            print(f"  {ident} — {Path(records[ident].get('filepath') or ident).name}")


def training_split(dataset_name='jasne_v1', dataset_version=None, *, feeder=False):
    dataset = load_dataset(dataset_name, dataset_version)
    if dataset['purpose'] != 'training':
        raise ValueError('Zbiór służy wyłącznie do oceny; wybierz zbiór treningowy.')
    return validate_split(dataset['recordings'], dataset['recording_metadata'])


def cross_validation_splits(dataset_name='jasne_v1', dataset_version=None):
    """Osobny wariant: rotacja kojców tylko w train + val, ze stałym testem."""
    split = training_split(dataset_name, dataset_version)
    records = load_dataset(dataset_name, dataset_version)['recording_metadata']
    groups = {}
    for ident in split['train'] + split['val'] + split['test']:
        pen = tuple(str(records[ident].get(key) or '').strip() for key in ('farm', 'building', 'pen'))
        if not all(value and value != '-' for value in pen):
            raise ValueError(f'{ident}: walidacja krzyżowa wymaga gospodarstwa, budynku i kojca.')
        groups.setdefault(pen, []).append(ident)
    test = set(split['test'])
    pool = []
    for pen, ids in sorted(groups.items()):
        if test.intersection(ids):
            if not set(ids).issubset(test):
                raise ValueError(f'{pen}: kojec testowy występuje też w train/val. Popraw podział na stronie.')
        else:
            pool.append(ids)
    if len(pool) < 2:
        raise ValueError('Walidacja krzyżowa wymaga co najmniej dwóch kojców poza testem.')
    return {index + 1: {'train': sorted(ident for group in pool if group is not ids for ident in group),
                        'val': sorted(ids), 'test': split['test']}
            for index, ids in enumerate(pool)}


def classification_split(dataset, validation_recording=None):
    """Opcjonalny fold pozostawia cały wskazany kojec z puli train na walidację."""
    records = dataset['recording_metadata']
    split = dataset['recordings']
    if validation_recording is not None:
        conflicts = leakage_warnings(split, records)
        if conflicts:
            raise ValueError(conflicts[0])
        pool = split['train']
        if validation_recording not in pool:
            raise ValueError('Nagranie walidacyjne musi należeć do puli treningowej.')
        val_pen = pen_key(validation_recording, records)
        split = {'train': [i for i in pool if pen_key(i, records) != val_pen],
                 'val': [i for i in pool if pen_key(i, records) == val_pen], 'test': []}
    validate_split(split, records, purpose=dataset['purpose'])
    parts = {i: part for part, ids in split.items() for i in ids}
    pens = {}
    for ident, part in parts.items():
        pen = pen_key(ident, records)
        if len(pen) != 3 or pens.setdefault(pen, part) != part:
            raise ValueError(f'{ident}: brak danych kojca lub kojec w wielu częściach.')
    return split, parts, pens


def validate_split(split, records, *, purpose='training'):
    """Wszystkie przydziały ręczne, na poziomie całego nagrania."""
    if not isinstance(split, dict) or set(split) != {'train', 'val', 'test'}:
        raise ValueError('Podział musi zawierać dokładnie train, val, test')
    seen = set()
    sources = {}
    for part, ids in split.items():
        if not isinstance(ids, list):
            raise ValueError(f'{part}: wymagana lista ID')
        for ident in ids:
            if not isinstance(ident, str) or ident not in records:
                raise ValueError(f'Nieznane ID nagrania: {ident}')
            if ident in seen:
                raise ValueError(f'Nagranie występuje kilka razy w podziałach: {ident}')
            seen.add(ident)
            source = records[ident].get('filepath')
            if source and sources.setdefault(file_identity(source), part) != part:
                raise ValueError(f'{ident}: ten sam plik nagrania występuje w różnych zbiorach.')
    if not seen:
        raise ValueError('Zbiór musi zawierać przynajmniej jedno nagranie.')
    return split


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
    for _, manifest in export_manifests():
        for name, row in manifest['frames'].items():
            hashes.setdefault(Path(name).stem, set()).add(row['image_sha256'])
    for report in old_reports:
        source = Path(report['source'])
        if not source.is_file():
            raise FileNotFoundError(f'Nie można odtworzyć zatwierdzeń: brak eksportu {source}. Ponów import anotacji.')
        if digest(source) != report['source_sha256']:
            raise ValueError(f'Zmieniono źródłowy eksport {source}; nie można odtworzyć zatwierdzeń.')
        parser = parse_ndjson if source.suffix.lower() == '.ndjson' else parse_zip
        for item in parser(source):
            if item.error or not item.content or not isinstance(item.source, str):
                continue
            frame = Path(item.source.replace('\\', '/')).stem
            image_hashes = hashes.get(frame, set())
            if len(image_hashes) != 1:
                raise ValueError(f'{frame}: brak jednoznacznego powiązania zatwierdzenia z obrazem.')
            approvals.add((frame, next(iter(image_hashes)),
                               hashlib.sha256(item.content.encode()).hexdigest()))
    return approvals

def recording_samples(ident, approvals, *, verify_images=True):
    _, rows = verify_extraction(ident, verify_images=verify_images)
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
        raw = label.read_bytes()
        # Tak samo jak czytnik TXT w Ultralytics.
        text = raw.decode('utf-8')
        canonical = txt_content(text, label)
        if not canonical:
            if row.get('reviewed_negative') is not True:
                raise ValueError(f'{label.name}: pusta etykieta bez reviewed_negative=true w JSON klatki.')
        elif (label.stem, row['image_sha256'], hashlib.sha256(canonical.encode()).hexdigest()) not in approvals:
            raise ValueError(f'{label.name}: brak potwierdzenia weryfikacji tej wersji obrazu i etykiety w raportach importu.')
        if verify_images:
            import cv2
            decoded = cv2.imread(str(image))
            if decoded is None or decoded.shape[:2] != (row['height'], row['width']):
                raise ValueError(f'{image.name}: uszkodzony JPG lub wymiary niezgodne z metadanymi.')
            with image.open('rb') as stream:
                stream.seek(-2, 2)
                if stream.read() != b'\xff\xd9':
                    raise ValueError(f'{image.name}: niekompletny JPG.')
        samples.append((image, label, row['image_sha256'], hashlib.sha256(raw).hexdigest()))
    return samples


def available_recordings():
    """Lista nagrań do wyboru w notebooku, bez odczytywania zawartości JPG."""
    records = read_registry()
    approvals = approved_labels()
    rows = []
    for ident, record in sorted(records.items()):
        try:
            if not (extraction_folder(ident) / 'extraction.json').exists():
                status = 'brak ekstrakcji'
            elif not read_extraction(ident)['complete']:
                status = 'ekstrakcja nieukończona'
            else:
                count = len(recording_samples(ident, approvals, verify_images=False))
                status = f'zatwierdzone klatki: {count}' if count else 'brak zatwierdzonych klatek'
        except (OSError, ValueError, KeyError) as exc:
            status = f'błąd: {exc}'
        filename = Path(record['filepath']).name if record.get('filepath') else '—'
        rows.append((ident, filename, status))
    return rows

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


def dataset_config(folder, split, class_name=settings.CLASS_NAME):
    paths = {'train': None, 'val': None}
    paths.update({part: f'{part}.txt' for part in split if split[part]})
    return {'path': str(Path(folder).resolve()), **paths, 'names': {0: class_name}}


def sample_digest(rows):
    checksum = hashlib.sha256()
    for path, image_hash, label_hash in rows:
        checksum.update(json.dumps([path, image_hash, label_hash]).encode() + b'\n')
    return checksum.hexdigest()


def write_detection_dataset(run, dataset, split, *, feeder=False, purpose='training'):
    """Odtwórz dokładnie zamrożone próbki; nowe etykiety wymagają nowej wersji."""
    folder = run / 'dataset'
    folder.mkdir(parents=True)
    hashes, seen = {}, {}
    label_key = 'feeder_label' if feeder else 'pig_label'
    for part, ids in split.items():
        if not ids:
            continue
        images, labels = folder / 'images' / part, folder / 'labels' / part
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        rows = []
        for ident in ids:
            samples = [s for s in dataset['samples'][ident] if s.get(label_key) is not None]
            if not samples:
                raise ValueError(f'{ident}: brak zapisanych etykiet {"paśnika" if feeder else "świń"} '
                                 f'w zbiorze {dataset["name"]}. '
                                 'Uzupełnij anotacje i zapisz zbiór pod nową nazwą.')
            for sample in samples:
                image = settings.ROOT / sample['image'].replace('\\', '/')
                if digest(image) != sample['image_sha256']:
                    raise ValueError(f'{image.name}: obraz zmienił się od zapisania wersji zbioru.')
                if seen.setdefault(sample['image_sha256'], part) != part:
                    raise ValueError(f'Identyczny obraz występuje w różnych częściach: {image.name}')
                target = images / image.name
                try:
                    target.symlink_to(image)
                except OSError as exc:
                    if getattr(exc, 'winerror', None) != 1314:
                        raise
                    import os
                    try:
                        os.link(image, target)
                    except OSError:
                        shutil.copyfile(image, target)
                content = sample[label_key].encode('utf-8')
                (labels / image.with_suffix('.txt').name).write_bytes(content)
                rows.append((f'./images/{part}/{image.name}', sample['image_sha256'], hashlib.sha256(content).hexdigest()))
        (folder / f'{part}.txt').write_text(''.join(path + '\n' for path, _, _ in rows), encoding='utf-8')
        hashes[part] = sample_digest(rows)
    class_name = 'feeder' if feeder else settings.CLASS_NAME
    config = dataset_config(folder, split, class_name)
    (folder / 'dataset.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    snapshot = dict(recordings=split, samples_sha256=hashes, class_name=class_name, purpose=purpose,
                    recording_metadata=dataset['recording_metadata'], **dataset_reference(dataset))
    (folder / 'experiment.yaml').write_text(yaml.safe_dump(snapshot, sort_keys=False), encoding='utf-8')
    return folder / 'dataset.yaml'


def prepare_dataset(dataset, **options):
    """Zgodny punkt dostępu do publicznego przygotowania wejścia."""
    from .ml import prepare_dataset as prepare
    return prepare(dataset, **options)


@contextmanager
def selected_dataset(dataset_name, dataset_version=None, part='val', *, feeder=False):
    """Współdziel przygotowaną część do oceny, także dla historycznego wywołania."""
    from .ml import prepare_dataset
    if part not in ('val', 'test'):
        raise ValueError('Wybierz val albo test.')
    item = load_dataset(dataset_name, dataset_version)
    if not item['recordings'][part]:
        raise ValueError(f'{dataset_name}: brak części {part}.')
    split = {key: item['recordings'][key] if key == part else [] for key in SPLIT_LABELS}
    dataset = Dataset(dict(item, purpose='evaluation'), 'feeder' if feeder else 'pig', split)
    yield prepare_dataset(dataset).parent.parent


def detection_folder(run):
    reference = Path(run) / 'dataset_ref.json'
    if reference.is_file():
        return restore_dataset_reference(json.loads(reference.read_text(encoding='utf-8'))) / 'dataset'
    folder = Path(run) / 'dataset'
    if folder.is_dir() or not (Path(run) / 'checkpoint_config.json').is_file():
        return folder
    from .ml import Result
    return Result(run).load_dataset().create_yaml().parent


def training_history(run):
    """Podziały widziane przez model i jego przodków podczas fine-tuningu."""
    run = Path(run)
    path = detection_folder(run) / 'experiment.yaml'
    if path.is_file():
        snapshot = yaml.safe_load(path.read_text(encoding='utf-8'))
        split = snapshot['recordings']
        records = snapshot.get('recording_metadata') or read_registry()
    elif (run / 'config.yaml').is_file():
        snapshot = yaml.safe_load((run / 'config.yaml').read_text(encoding='utf-8'))
        split = snapshot['split']
        records = snapshot.get('recordings') or read_registry()
    else:
        raise ValueError(f'{run}: brak informacji o danych treningowych.')
    path = run / 'model.yaml'
    info = yaml.safe_load(path.read_text(encoding='utf-8')) if path.exists() else {}
    return [*info.get('lineage', []), dict(recordings=split, recording_metadata=records)]


def check_model_split(run, recordings, metadata, part):
    for item in training_history(run):
        split = item['recordings']
        used = split['train'] + (split['val'] if part == 'test' else [])
        pens = {pen_key(ident, item['recording_metadata']) for ident in used}
        overlap = [ident for ident in recordings if ident in used or pen_key(ident, metadata) in pens]
        if overlap:
            raise ValueError(f'{run}: brak niezależności oceny dla {", ".join(overlap)}.')


def check_evaluation_overlap(model_run, dataset_name, dataset_version, part):
    dataset = load_dataset(dataset_name, dataset_version)
    check_model_split(model_run, dataset['recordings'][part], dataset['recording_metadata'], part)


def verify_dataset(run):
    """Sprawdź listy i zawartość dowiązań przed treningiem, wznowieniem lub oceną."""
    run = Path(run).resolve()
    if (run / 'config.yaml').is_file():
        return verify_legacy_dataset(run)
    folder = detection_folder(run)
    snapshot = yaml.safe_load((folder / 'experiment.yaml').read_text(encoding='utf-8'))
    split = validate_split(snapshot['recordings'], snapshot.get('recording_metadata') or read_registry(),
                           purpose=snapshot.get('purpose', 'training'))
    path = folder / 'dataset.yaml'
    config = yaml.safe_load(path.read_text(encoding='utf-8'))
    if isinstance(config, dict) and isinstance(config.get('path'), str):
        config['path'] = str(Path(config['path']).resolve())
    expected = dataset_config(folder, split, snapshot.get('class_name', settings.CLASS_NAME))
    for key in ('train', 'val'):
        if key not in config and expected.get(key) is None:
            expected.pop(key, None)
    if config != expected:
        raise ValueError(f'Zmieniono konfigurację zbioru: {path}')
    for part, ids in split.items():
        if not ids:
            continue
        entries = (folder / f'{part}.txt').read_text(encoding='utf-8').splitlines()
        rows = []
        for entry in entries:
            image = folder / entry
            if entry != f'./images/{part}/{image.name}' or image.stem.split('_F')[0] not in ids:
                raise ValueError(f'Nieprawidłowa ścieżka w {part}.txt: {entry}')
            label = folder / 'labels' / part / image.with_suffix('.txt').name
            rows.append((entry, digest(image), digest(label)))
        if sample_digest(rows) != snapshot['samples_sha256'][part]:
            raise ValueError(f'Zmieniono listę, zdjęcie lub etykietę w zbiorze {part}.')
    return path


def verify_legacy_dataset(run):
    """Starsze eksperymenty mają manifest CSV i kopie etykiet."""
    import csv

    config_path = run / 'config.yaml'
    summary = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
    if digest(config_path) != summary['config_sha256']:
        raise ValueError(f'Zmieniono konfigurację eksperymentu: {config_path}')
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    validate_split(config['split'], config['recordings'])
    for name, expected in config['immutable_sha256'].items():
        if digest(run / name) != expected:
            raise ValueError(f'Zmieniono plik eksperymentu: {name}')
    with (run / 'dataset_manifest.csv').open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            for kind, directory, suffix in [('image', 'images', '.jpg'), ('label', 'labels', '.txt')]:
                local = run / 'dataset' / directory / row['split'] / (row['frame_id'] + suffix)
                if any(digest(path) != row[kind + '_sha256'] for path in (local, row[kind])):
                    raise ValueError(f'Zmieniono dane eksperymentu: {local}')
    return run / 'dataset.yaml'


def detection_subset(run, dataset, split, images, *, feeder=False):
    """Odtwórz zamrożony podzbiór klatek treningowych w zwykłym formacie detekcji."""
    keep = set(images)
    label = 'feeder_label' if feeder else 'pig_label'
    samples = dict(dataset['samples'])
    for ident in split['train']:
        samples[ident] = [s for s in samples[ident] if Path(s['image'].replace('\\', '/')).name in keep
                          and s.get(label) is not None]
    names = [Path(s['image'].replace('\\', '/')).name for i in split['train'] for s in samples[i]]
    if len(images) != len(keep) or set(names) != keep or not names:
        raise ValueError('Lista podzbioru zawiera nieznane lub powtórzone klatki.')
    split = dict(split, train=[i for i in split['train'] if samples[i]])
    write_detection_dataset(run, dict(dataset, samples=samples), split, feeder=feeder)
    path = run / 'dataset/experiment.yaml'
    snapshot = yaml.safe_load(path.read_text(encoding='utf-8'))
    snapshot['subset'] = True
    atomic_write(path, yaml.safe_dump(snapshot, sort_keys=False))


class Dataset:
    """Widok jednej zapisanej wersji i konkretnego podziału danych."""

    def __init__(self, item, task=None, split=None, train_images=None, *, prepare_splits=None):
        self._item = item
        self.name = item['name']
        self.version = item.get('version')
        self.task = task or item.get('task', 'pig')
        if self.task not in ('pig', 'feeder'):
            raise ValueError(self.task)
        self.label = self.task + '_label'
        self.split = {part: [i for i in ids if self.task != 'feeder' or
                             any(s.get(self.label) is not None for s in item['samples'][i])]
                      for part, ids in (split or item['recordings']).items()}
        self.train_images = train_images
        self.prepare_splits = None
        if prepare_splits is not None:
            if isinstance(prepare_splits, str):
                raise ValueError('prepare_splits musi być listą części train, val, test.')
            parts = tuple(prepare_splits)
            if not parts or len(set(parts)) != len(parts) or set(parts) - self.split.keys():
                raise ValueError('Nieprawidłowe prepare_splits.')
            self.prepare_splits = tuple(part for part in self.split if part in parts)
        self._selected = set(train_images) if train_images is not None else None
        self.identity = dict(task=self.task, **dataset_reference(item), split=self.split,
                             purpose=item['purpose'], dataset_sha256={
                                 part: sample_digest([(s['image'], s['image_sha256'],
                                                       hashlib.sha256(s[self.label].encode()).hexdigest())
                                                      for _, s in self._rows(part)]) for part in self.split})
        if item.get('historical_run'):
            self.identity['historical_run'] = item['historical_run']
        if train_images is not None:
            self.identity['train_images'] = sorted(train_images)
            if len(train_images) != len(self._selected) or set(self.get_names('train')) != self._selected:
                raise ValueError('Nieznane klatki w podzbiorze treningowym.')

    def _rows(self, part):
        for ident in self.split[part]:
            for sample in self._item['samples'][ident]:
                if sample.get(self.label) is not None and (part != 'train' or self._selected is None or
                        Path(sample['image'].replace('\\', '/')).name in self._selected):
                    yield ident, sample

    @property
    def snapshot(self):
        from copy import deepcopy
        return deepcopy(self._item)

    def get_names(self, split):
        return [Path(s['image'].replace('\\', '/')).name for _, s in self._rows(split)]

    def get_images(self, split):
        from .huggingface import download_missing_data, BRANCH
        paths = [settings.ROOT / s['image'].replace('\\', '/') for _, s in self._rows(split)]
        download_missing_data(settings.DATA, [p.relative_to(settings.DATA).as_posix() for p in paths
                                              if p.is_relative_to(settings.DATA)], BRANCH)
        for path, (_, sample) in zip(paths, self._rows(split), strict=True):
            if digest(path) != sample['image_sha256']:
                raise ValueError(f'Obraz różni się od wersji zbioru: {path}')
        return paths

    def get_labels(self, split):
        return [s[self.label] for _, s in self._rows(split)]

    def statistics(self):
        rows = {}
        for part in [*self.split, 'total']:
            parts = self.split if part == 'total' else [part]
            samples = [(i, s) for p in parts for i, s in self._rows(p)]
            ids = sorted({i for p in parts for i in self.split[p]})
            if self._selected is not None:
                ids = sorted({i for i, _ in samples})
            objects = sum(len(s[self.label].strip().splitlines()) for _, s in samples)
            rows[part] = dict(recordings=len(ids), pens=len({pen_key(i, self._item['recording_metadata']) for i in ids}),
                              images=len(samples), objects=objects, recording_ids=ids)
        return _statistics(rows)

    def info(self):
        return display_table(self.statistics())

    def folds(self):
        return {k: self.subset(split=v) for k, v in cross_validation_splits(self.name, self.version).items()}

    def subset(self, *, split=None, train_images=None):
        return Dataset(self._item, self.task, split or self.split, train_images)

    def create_yaml(self):
        from filelock import FileLock
        if self.prepare_splits is None and self._item.get('historical_run') and self.split == self._item['recordings'] and self._selected is None:
            return verify_dataset(settings.ROOT / 'results' / self._item['historical_run'])
        prepared_split = {part: ids if self.prepare_splits is None or part in self.prepare_splits else []
                          for part, ids in self.split.items()}
        if self._selected is not None:
            selected_ids = {ident for ident, _ in self._rows('train')}
            prepared_split['train'] = [ident for ident in prepared_split['train'] if ident in selected_ids]
        root = settings.DATA / 'datasets'
        root.mkdir(parents=True, exist_ok=True)
        run = root / (getattr(self, '_storage_name', None) or prepared_name(self.name, self.task, self.identity))
        if self.prepare_splits is not None and not getattr(self, '_storage_name', None):
            run = run / 'inputs' / '_'.join(self.prepare_splits)
        locks = root / '.locks'
        locks.mkdir(exist_ok=True)
        lock_key = hashlib.sha256(run.relative_to(root).as_posix().encode()).hexdigest()
        with FileLock(locks / (lock_key + '.lock')):
            if not (run / 'dataset').exists() or any(not p.is_file() for p in (run / 'dataset/images').glob('*/*')):
                for part, ids in prepared_split.items():
                    if ids:
                        self.get_images(part)
            if not (run / 'dataset').exists():
                item = dict(self._item, samples=dict(self._item['samples']))
                split = dict(prepared_split)
                if self._selected is not None:
                    for ident in split['train']:
                        item['samples'][ident] = [s for i, s in self._rows('train') if i == ident]
                    split['train'] = [i for i in split['train'] if item['samples'][i]]
                checked_split = split if self.prepare_splits is None else self.split
                validate_split(checked_split, item['recording_metadata'], purpose=item['purpose'])
                conflicts = leakage_warnings(checked_split, item['recording_metadata'])
                if conflicts:
                    raise ValueError(conflicts[0])
                with TemporaryDirectory(dir=root) as tmp:
                    stage = Path(tmp) / 'prepared'
                    data = write_detection_dataset(stage, item, split, feeder=self.task == 'feeder', purpose=item['purpose'])
                    config = dataset_config(run / 'dataset', split, 'feeder' if self.task == 'feeder' else settings.CLASS_NAME)
                    atomic_write(data, yaml.safe_dump(config, sort_keys=False))
                    from .io import write_new
                    run.mkdir(parents=True, exist_ok=True)
                    (stage / 'dataset').rename(run / 'dataset')
                    if self.prepare_splits is not None:
                        definition = dict(item=self.snapshot, split=self.split, train_images=self.train_images,
                                          task=self.task, prepare_splits=list(self.prepare_splits))
                        write_new(run / 'definition.json', json.dumps(definition, sort_keys=True).encode())
                    write_new(run / 'identity.json', json.dumps(self.identity, sort_keys=True).encode())
            snapshot = yaml.safe_load((run / 'dataset/experiment.yaml').read_text(encoding='utf-8'))
            if snapshot['recordings'] != prepared_split:
                raise ValueError('Cache nie odpowiada wybranym częściom zbioru.')
            for part, ids in prepared_split.items():
                if not ids:
                    continue
                rows = [(f'./images/{part}/' + Path(sample['image'].replace(chr(92), '/')).name,
                         sample['image_sha256'], hashlib.sha256(sample[self.label].encode()).hexdigest())
                        for _, sample in self._rows(part)]
                if sample_digest(rows) != snapshot['samples_sha256'].get(part):
                    raise ValueError(f'Cache nie odpowiada zamrożonym próbkom części {part}.')
            return verify_dataset(run)


def historical_dataset(run, *, split=None, train_images=None):
    """Odczytaj sprawdzone klatki i etykiety, gdy trening poprzedza katalog wersji."""
    import warnings
    run = Path(run)
    verify_dataset(run)
    folder = run / 'dataset'
    snapshot_path = folder / 'experiment.yaml'
    snapshot = yaml.safe_load((snapshot_path if snapshot_path.exists() else run / 'config.yaml').read_text(encoding='utf-8'))
    recordings = snapshot['recordings'] if snapshot_path.exists() else snapshot['split']
    task = snapshot.get('class_name', 'pig')
    records = snapshot.get('recording_metadata') if snapshot_path.exists() else snapshot.get('recordings')
    if not records:
        warnings.warn('Historyczny podział nie zawiera metadanych kojców. Statystyki korzystają z lokalnego rejestru.')
        records = read_registry()
    samples = {i: [] for ids in recordings.values() for i in ids}
    for part in recordings:
        listing = folder / f'{part}.txt'
        images = ([folder / line for line in listing.read_text(encoding='utf-8').splitlines()] if listing.is_file()
                  else sorted((folder / 'images' / part).glob('*.jpg')))
        for image in images:
            label = folder / 'labels' / part / image.with_suffix('.txt').name
            samples[image.stem.split('_F')[0]].append(dict(image=image.relative_to(settings.ROOT).as_posix(),
                    image_sha256=digest(image), **{task + '_label': label.read_text(encoding='utf-8')}))
    item = dict(name=run.name, version=None, purpose=snapshot.get('purpose', 'training'), recordings=recordings,
                recording_metadata=records, samples=samples, historical_run=run.relative_to(settings.ROOT / 'results').as_posix())
    return Dataset(item, task, split, train_images)


def _statistics(rows):
    import pandas as pd
    frame = pd.DataFrame.from_dict(rows, orient='index')
    frame['objects_per_image'] = frame.objects.div(frame.images.replace(0, float('nan'))).fillna(0)
    frame['percent'] = 100 * frame.images / max(1, frame.at['total', 'images'])
    return frame


def display_table(frame):
    from IPython.display import display
    display(frame)
    return frame


def sample_training_pens(ids, pens, fraction, seed):
    import random
    if not 0 < fraction <= 1:
        raise ValueError('train_fraction musi należeć do (0, 1].')
    groups = sorted({tuple(pens[i]) for i in ids})
    selected = set(random.Random(seed).sample(groups, max(1, round(len(groups) * fraction)))) if groups else set()
    return [i for i in ids if tuple(pens[i]) in selected]


def create_named_dataset(name, *, train=None, val=None, test=None, base=None, train_fraction=1, seed=42, task=None):
    import warnings
    from . import huggingface as hf
    source = None
    if base is not None:
        if any(group is not None for group in (train, val, test)) or not 0 < train_fraction <= 1:
            raise ValueError('Podaj base i udział treningowy z zakresu (0, 1].')
        parent = base if isinstance(base, Dataset) else Dataset(load_dataset(base), task)
        source = parent._item
        if parent.train_images is not None:
            samples = dict(source['samples'])
            for i in parent.split['train']:
                samples[i] = [s for ident, s in parent._rows('train') if i == ident]
            source = dict(source, samples=samples)
        task = task or parent.task
        pens = {i: pen_key(i, source['recording_metadata']) for i in parent.split['train']}
        train = sample_training_pens(parent.split['train'], pens, train_fraction, seed)
        val, test = parent.split['val'], parent.split['test']
    elif train_fraction != 1:
        raise ValueError('train_fraction wymaga base.')
    split = dict(train=list(train or []), val=list(val or []), test=list(test or []))
    purpose = 'training' if split['train'] else 'evaluation'
    total = sum(map(len, split.values()))
    if not total:
        raise ValueError('Wybierz nagrania.')
    targets = {part: round(100 * len(ids) / total) for part, ids in split.items()}
    targets[max(split, key=lambda part: len(split[part]))] += 100 - sum(targets.values())
    if task not in (None, 'pig', 'feeder'):
        raise ValueError(task)
    item = save_dataset(name, split, targets, source=source, task=task or 'pig', purpose=purpose, sync_after=False)
    try:
        hf.sync_named_dataset(settings.DATA / 'datasets' / name)
    except Exception as exc:
        warnings.warn(f'Zbiór zapisany lokalnie. Błąd synchronizacji HF: {exc}')
    return Dataset(item, task)


def dataset_aliases():
    root = settings.DATA / 'datasets'
    path = root / '.aliases.json'
    aliases = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    names = aliases.setdefault('names', {})
    contents = aliases.setdefault('contents', {})
    # Po pobraniu na nowy komputer nazwy można odtworzyć z jawnych manifestów.
    for source in root.glob('**/source.json'):
        item = json.loads(source.read_text(encoding='utf-8'))
        names.setdefault(item['name'], source.parent.relative_to(root).as_posix())
    for source in root.glob('**/identity.json'):
        definition = source.parent / 'definition.json'
        if definition.is_file() and json.loads(definition.read_text(encoding='utf-8')).get('prepare_splits') is not None:
            continue
        identity = json.loads(source.read_text(encoding='utf-8'))
        if identity.get('task') not in ('pig', 'feeder'):
            continue
        content = {field: identity.get(field) for field in ('task', 'split', 'dataset_sha256')}
        signature = hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
        contents.setdefault(signature, source.parent.relative_to(root).as_posix())
    return aliases


def prepared_name(name, task, identity):
    """Czytelna lokalizacja wejścia. Skróty dawnych katalogów pozostają w mapie."""
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    registry = dataset_aliases()
    content = {field: identity.get(field) for field in ('task', 'split', 'dataset_sha256')}
    signature = hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
    if signature in registry.get('contents', {}):
        return registry['contents'][signature]
    aliases = registry.get('names', {})
    old = f'{name}__{task}_{key}'
    if old in aliases:
        return aliases[old]
    name = aliases.get(name, name)
    source = settings.DATA / 'datasets' / name / 'source.json'
    source_task = 'pig'
    if source.is_file():
        base = json.loads(source.read_text(encoding='utf-8'))
        source_task = base.get('task', 'pig')
        split = identity.get('split', {})
        if identity.get('train_images') is not None:
            count = len(identity['train_images'])
            name += f'/podzbiory/train_{count}_zdjec'
        elif split and split != base['recordings']:
            held = '_'.join(split.get('val', [])) or '_'.join(split.get('test', []))
            name += '/podzialy/' + (held or 'train')
    return name + ('/pasniki' if task == 'feeder' and source_task != 'feeder' else '')


def seal_dataset(folder, identity):
    """Utrwal zawartość przygotowanego wejścia. Kolejne odczyty tylko ją sprawdzają."""
    from filelock import FileLock
    from .io import write_new
    folder = Path(folder)
    with FileLock(folder / '.seal.lock'):
        paths = [p for p in folder.rglob('*')
                 if not any((folder / parent / 'prepared.json').is_file() or (folder / parent / 'source.json').is_file()
                            for parent in p.relative_to(folder).parents if parent != Path('.'))]
        sources = {p.relative_to(folder).as_posix(): p.resolve().relative_to(settings.ROOT).as_posix()
                   for p in paths if p.is_symlink() and p.is_file()}
        if sources:
            source_file = folder / 'image_sources.json'
            write_new(source_file, json.dumps(sources, sort_keys=True).encode())
            if source_file not in paths:
                paths.append(source_file)
        files = {}
        for path in sorted(paths):
            if not path.is_file() or path.name.startswith('.') or path.name in {'prepared.json'} or path.suffix == '.cache':
                continue
            if path.name == 'dataset.yaml':
                config = yaml.safe_load(path.read_text(encoding='utf-8'))
                config.pop('path', None)
                checksum = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
            else:
                checksum = digest(path)
            files[path.relative_to(folder).as_posix()] = checksum
        receipt = dict(identity=identity, files=files)
        content = json.dumps(receipt, sort_keys=True, ensure_ascii=False).encode()
        write_new(folder / 'prepared.json', content)
        return receipt


def dataset_reference_file(folder):
    folder = Path(folder)
    receipt = folder / 'prepared.json'
    reference = dict(name=folder.relative_to(settings.DATA / 'datasets').as_posix(), sha256=digest(receipt))
    definition = folder / 'definition.json'
    if definition.is_file():
        saved = json.loads(definition.read_text(encoding='utf-8'))
        if saved.get('prepare_splits') is not None:
            reference.update(dataset_name=saved['item']['name'], dataset_version=saved['item'].get('version'),
                             identity=json.loads(receipt.read_text(encoding='utf-8'))['identity'],
                             prepare_splits=saved['prepare_splits'])
    return reference


def restore_dataset_reference(reference):
    from . import huggingface as hf
    name = hf.relative_path(reference['name'])
    alias = dataset_aliases().get('references', {}).get(name)
    if alias:
        if reference['sha256'] != alias['sha256']:
            raise ValueError(f'{name}: niezgodna historyczna referencja.')
        reference = alias['reference']
        name = reference['name']
    folder = settings.DATA / 'datasets' / name
    if reference.get('prepare_splits') is not None:
        from .ml import load_dataset, prepare_dataset
        dataset = load_dataset(reference['dataset_name'], task=reference['identity']['task'],
                               version=reference['dataset_version'], identity=reference['identity'],
                               prepare_splits=reference['prepare_splits'])
        dataset._storage_name = name
        prepare_dataset(dataset)
        if digest(folder / 'prepared.json') != reference['sha256']:
            raise ValueError(f'{name}: niezgodna referencja przygotowanego wejścia.')
        return folder
    if not (folder / 'prepared.json').is_file():
        hf.download_named_dataset(name)
    if digest(folder / 'prepared.json') != reference['sha256']:
        raise ValueError(f'{name}: zbiór zmienił się. Użyj nowej nazwy.')
    saved = json.loads((folder / 'prepared.json').read_text(encoding='utf-8'))
    if any(not (folder / hf.relative_path(relative)).is_file() for relative in saved['files']):
        hf.download_named_dataset(name)
    seal_dataset(folder, saved['identity'])
    return folder


def migrate_datasets():
    """Przenieś stare wejścia dopiero po porównaniu list, obrazów i etykiet."""
    from .io import write_json, write_new
    from .ml import prepare_dataset
    root = settings.DATA / 'datasets'
    root.mkdir(parents=True, exist_ok=True)
    report_path = root / '.migration.json'
    report = json.loads(report_path.read_text(encoding='utf-8')) if report_path.is_file() else []
    # Katalog historyczny pozostaje archiwum. Nowy zapis nie dopisuje wersji.
    for name, items in dataset_catalog().items():
        item = items[0]
        folder = root / name
        folder.mkdir(exist_ok=True)
        if not (folder / 'source.json').is_file():
            write_new(folder / 'source.json', json.dumps(item, ensure_ascii=False, indent=2).encode())
    markers = sorted((settings.ROOT / 'results').glob('**/dataset/experiment.yaml'))
    for marker in markers:
        old = marker.parent
        if old.is_symlink():
            continue
        run = old.parent
        data = historical_dataset(run)
        item = data.snapshot
        item.pop('historical_run', None)
        for samples in item['samples'].values():
            for sample in samples:
                image = settings.ROOT / sample['image']
                original = settings.DATA / 'frames' / image.stem.split('_F')[0] / image.name
                if original.is_file() and digest(original) == sample['image_sha256']:
                    sample['image'] = original.relative_to(settings.ROOT).as_posix()
        snapshot = yaml.safe_load(marker.read_text(encoding='utf-8'))
        name = snapshot.get('dataset_name') or f'detekcja_historyczna/{run.name}'
        item['name'] = name
        dataset = Dataset(item, snapshot.get('class_name', 'pig'))
        new = prepare_dataset(dataset).parent
        for part in ('train', 'val', 'test'):
            listing = old / f'{part}.txt'
            if not listing.is_file():
                continue
            old_entries = listing.read_text(encoding='utf-8').splitlines()
            new_entries = (new / f'{part}.txt').read_text(encoding='utf-8').splitlines()
            if old_entries != new_entries:
                raise ValueError(f'{run}: zmieniona lista próbek {part}.')
            for entry in old_entries:
                if digest(old / entry) != digest(new / entry):
                    raise ValueError(f'{run}: obraz niezgodny.')
                label = Path('labels') / part / Path(entry).with_suffix('.txt').name
                if digest(old / label) != digest(new / label):
                    raise ValueError(f'{run}: etykiety niezgodne.')
        reference = dataset_reference_file(new.parent)
        write_json(run / 'dataset_ref.json', reference)
        # Tylko sprawdzona kopia przygotowanego wejścia. Oryginały są w data/frames.
        shutil.rmtree(old)
        old.symlink_to(new, target_is_directory=True)
        report.append(dict(source=str(old), destination=str(new), verified=True))
    # Zamrożone przypadki i starsze eksporty zachowują kompatybilne odnośniki.
    for source in sorted((settings.ROOT / 'results/frozen/eating').glob('*/v*.json')):
        if source.is_symlink():
            continue
        destination = root / f'{source.parent.name}__legacy_{source.stem}' / 'cases.json'
        destination.parent.mkdir(exist_ok=True)
        write_new(destination, source.read_bytes())
        if digest(source) != digest(destination):
            raise ValueError(source)
        source.unlink()
        source.symlink_to(destination)
        report.append(dict(source=str(source), destination=str(destination), verified=True))
    for source in sorted((settings.ROOT / 'results/eating_classification/datasets').glob('*')):
        if source.is_symlink() or not (source / 'manifest.json').is_file():
            continue
        destination = root / source.name
        if destination.exists():
            raise FileExistsError(destination)
        checksums = {p.relative_to(source).as_posix(): digest(p) for p in source.rglob('*') if p.is_file()}
        source.rename(destination)
        if any(digest(destination / name) != checksum for name, checksum in checksums.items()):
            destination.rename(source)
            raise ValueError('Migracja eksportu nie odtwarza sum plików.')
        source.symlink_to(destination, target_is_directory=True)
        report.append(dict(source=str(source), destination=str(destination), verified=True))
    candidates = list((settings.ROOT / 'results/eating_classification').glob('*/*/datasets'))
    candidates += list((settings.ROOT / 'results/cache/eating/inputs').glob('*'))
    candidates += list((settings.ROOT / 'results/learning_curves').glob('*/*/images'))
    for source in candidates:
        if source.is_symlink() or not source.is_dir():
            continue
        checksums = {p.relative_to(source).as_posix(): digest(p) for p in source.rglob('*') if p.is_file()}
        signature = hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest()[:16]
        destination = root / f'legacy_{source.parent.name}_{source.name[:24]}_{signature}'
        if destination.exists():
            if any(not (destination / name).is_file() or digest(destination / name) != checksum
                   for name, checksum in checksums.items()):
                raise ValueError(f'Konflikt migracji {source}')
            shutil.rmtree(source)
        else:
            source.rename(destination)
            if any(digest(destination / name) != checksum for name, checksum in checksums.items()):
                destination.rename(source)
                raise ValueError(f'Niezgodna migracja {source}')
        source.symlink_to(destination, target_is_directory=True)
        report.append(dict(source=str(source), destination=str(destination), verified=True))
    cache = settings.ROOT / 'results/cache/eating/crops'
    destination = settings.DATA / 'cache/eating/crops'
    if cache.is_dir() and not cache.is_symlink() and not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        cache.rename(destination)
        cache.symlink_to(destination, target_is_directory=True)
    # Identyczne przygotowane obrazy współdzielą zawartość na lokalnym dysku.
    import os
    shared = {}
    images = list(root.rglob('*')) + list((settings.DATA / 'cache/eating/crops').rglob('*'))
    for path in images:
        if path.is_file() and not path.is_symlink() and path.suffix.lower() in {'.png', '.jpg', '.jpeg'}:
            checksum = digest(path)
            first = shared.setdefault(checksum, path)
            if first != path and not os.path.samefile(first, path):
                pending = path.with_name('.' + path.name + '.deduplicate')
                try:
                    os.link(first, pending)
                except OSError:
                    continue
                if digest(pending) != checksum:
                    pending.unlink()
                    raise ValueError(path)
                os.replace(pending, path)
    write_json(root / '.migration.json', report)
    return report
