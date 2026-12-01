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
    path = settings.DATA / 'metadata/datasets.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def load_dataset(name, version=None):
    versions = dataset_catalog().get(name, [])
    if not versions:
        raise ValueError(f'Nieznany zbiór: {name}. Utwórz go na stronie podziału danych.')
    if version is None:
        return versions[-1]
    for item in versions:
        if item['version'] == version:
            return item
    raise ValueError(f'{name}: brak wersji {version}.')


def recording_lighting(record):
    # Kojce X3 i X4 są jaśniejsze mimo opisów „Słabe oświetlenie”.
    if str(record.get('pen') or '').strip().endswith(('3', '4')):
        return 'bright'
    return 'dark' if 'słabe oświetlenie' in (record.get('description') or '').casefold() else 'bright'


def pen_key(ident, records):
    pen = tuple(str(records[ident].get(key) or '').strip() for key in ('farm', 'building', 'pen'))
    return pen if all(value and value != '-' for value in pen) else (ident,)


def dataset_reference(dataset):
    return {'dataset_name': dataset['name'], 'dataset_version': dataset['version']}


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


def save_dataset(name, split, targets, *, lighting='all', purpose='training', expected_version=0):
    """Każdy zapis tworzy niezmienną wersję; poprzednie pozostają w katalogu."""
    from datetime import datetime, timezone
    from filelock import FileLock
    import shutil

    if not re.fullmatch(r'[\w-][\w. -]{0,99}', name) or name.endswith(('.', ' ')):
        raise ValueError('Nazwa zbioru: do 100 znaków, bez ścieżki.')
    if lighting not in ('all', 'bright', 'dark') or purpose not in ('training', 'evaluation'):
        raise ValueError('Nieprawidłowy rodzaj zbioru lub oświetlenia.')
    if (set(targets) != set(SPLIT_LABELS) or any(type(v) is not int or not 0 <= v <= 100 for v in targets.values())
            or sum(targets.values()) != 100):
        raise ValueError('Docelowe udziały muszą być liczbami całkowitymi od 0 do 100 i sumować się do 100%.')
    if purpose == 'training' and (not targets['train'] or not targets['val']):
        raise ValueError('Zbiór treningowy wymaga dodatnich celów train i val.')
    if purpose == 'evaluation' and targets['train']:
        raise ValueError('Zbiór ewaluacyjny nie ma części treningowej.')
    records = read_registry()
    split = {part: sorted(ids) for part, ids in split.items()}
    validate_split(split, records, purpose=purpose)
    conflicts = leakage_warnings(split, records)
    if conflicts:
        raise ValueError('Rozdziel całe kojce. ' + conflicts[0])
    ids = [ident for group in split.values() for ident in group]
    if lighting != 'all' and any(recording_lighting(records[i]) != lighting for i in ids):
        raise ValueError('Wybrane nagrania nie pasują do oświetlenia zbioru. Popraw opis w metadanych lub wybór nagrań.')
    samples = capture_samples(ids)
    path = settings.DATA / 'metadata/datasets.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(path.with_suffix('.lock')):
        catalog = dataset_catalog()
        versions = catalog.get(name, [])
        if len(versions) != expected_version:
            raise ValueError('Zbiór zmienił się od odczytu albo nazwa jest zajęta. Odśwież stronę.')
        # Samodzielny test chronimy także przed treningiem w innym nazwanym zbiorze.
        for other_versions in catalog.values():
            for other in other_versions:
                if purpose == 'training' and other['purpose'] == 'evaluation':
                    held = other['recordings']['test']
                    used = split['train'] + split['val']
                elif purpose == 'evaluation' and other['purpose'] == 'training':
                    held = split['test']
                    used = other['recordings']['train'] + other['recordings']['val']
                else:
                    continue
                if {pen_key(i, records) for i in held} & {pen_key(i, records) for i in used}:
                    raise ValueError(f'Test koliduje z treningiem lub walidacją zbioru {other["name"]}, '
                                     f'wersja {other["version"]}. Wybierz niezależne kojce.')
        item = dict(schema_version=1, name=name, version=len(versions) + 1, created_at=datetime.now(timezone.utc).isoformat(),
                    purpose=purpose, lighting=lighting, targets=targets, recordings=split, samples=samples,
                    recording_metadata={i: records[i] for i in ids})
        if path.exists():
            backup = settings.DATA / 'backups' / f'datasets_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.json'
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, backup)
        catalog.setdefault(name, []).append(item)
        atomic_write(path, json.dumps(catalog, ensure_ascii=False, indent=2) + '\n')
        auto_sync()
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
    if purpose == 'training' and (not split['train'] or not split['val']):
        raise ValueError('Wybierz co najmniej jedno nagranie do train i jedno do val.')
    if purpose == 'evaluation' and (split['train'] or not (split['val'] or split['test'])):
        raise ValueError('Zbiór ewaluacyjny wymaga val lub test i pustego train.')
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
    paths = {part: f'{part}.txt' for part in split if split[part]}
    if not split['train']:
        paths = {'train': None, 'val': paths.get('val', paths.get('test')), **paths}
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
                                 f'w zbiorze {dataset["name"]}, wersja {dataset["version"]}. '
                                 'Uzupełnij anotacje i zapisz nową wersję zbioru na stronie.')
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


def prepare_dataset(name, *, dataset_name='jasne_v1', dataset_version=None, feeder=False, validation_fold=None, annotated_only=False):
    """Przygotuj trening z konkretnej wersji wybranego zbioru."""
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]*', name):
        raise ValueError('Nazwa eksperymentu może zawierać litery, cyfry, myślniki i podkreślenia.')
    root = settings.ROOT / ('results/feeder_detection/training' if feeder else 'results/training')
    run = root / name
    if run.exists():
        raise FileExistsError(f'{run}: wybierz nową nazwę albo wznów istniejący trening.')
    dataset = load_dataset(dataset_name, dataset_version)
    split = training_split(dataset_name, dataset['version'])
    if feeder and annotated_only:
        split = {part: [ident for ident in ids if any(sample.get('feeder_label') is not None
                      for sample in dataset['samples'][ident])] for part, ids in split.items()}
        validate_split(split, dataset['recording_metadata'])
    if validation_fold is not None:
        if feeder:
            raise ValueError('Rotacja kojców dotyczy osobnego notebooka walidacji krzyżowej świń.')
        split = cross_validation_splits(dataset_name, dataset['version'])[validation_fold]
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        write_detection_dataset(stage, dataset, split, feeder=feeder)
        config = dataset_config(run / 'dataset', split, 'feeder' if feeder else settings.CLASS_NAME)
        (stage / 'dataset/dataset.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
        run.mkdir()
        (stage / 'dataset').rename(run / 'dataset')
    return run


@contextmanager
def selected_dataset(dataset_name, dataset_version, part, *, feeder=False):
    """Tymczasowy zbiór do oceny lub predykcji na zapisanych klatkach."""
    if part not in ('val', 'test'):
        raise ValueError('Wybierz val albo test.')
    dataset = load_dataset(dataset_name, dataset_version)
    if not dataset['recordings'][part]:
        raise ValueError(f'{dataset_name}: brak części {part}.')
    split = {key: dataset['recordings'][key] if key == part else [] for key in SPLIT_LABELS}
    with TemporaryDirectory() as tmp:
        run = Path(tmp)
        write_detection_dataset(run, dataset, split, feeder=feeder, purpose='evaluation')
        yield run


def training_history(run):
    """Podziały widziane przez model i jego przodków podczas fine-tuningu."""
    run = Path(run)
    path = run / 'dataset/experiment.yaml'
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
    folder = run / 'dataset'
    snapshot = yaml.safe_load((folder / 'experiment.yaml').read_text(encoding='utf-8'))
    split = validate_split(snapshot['recordings'], snapshot.get('recording_metadata') or read_registry(),
                           purpose=snapshot.get('purpose', 'training'))
    path = folder / 'dataset.yaml'
    config = yaml.safe_load(path.read_text(encoding='utf-8'))
    if isinstance(config, dict) and isinstance(config.get('path'), str):
        config['path'] = str(Path(config['path']).resolve())
    if config != dataset_config(folder, split, snapshot.get('class_name', settings.CLASS_NAME)):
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
