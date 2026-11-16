"""Przygotuj listy zdjęć YOLO z ręcznego podziału całych nagrań."""
import hashlib
import json
import re
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from configs import settings
from .annotations import parse_ndjson, parse_zip, txt_content
from .exports import export_manifests
from .feeder import export_feeder_labels
from .frames import extraction_folder, read_extraction, verify_extraction
from .io import digest
from .recordings import file_identity, read_registry


TRAINING_DIR = Path('/Users/tomaszfirlej/PycharmProjects/detect_pigs/results/training')


def validate_split(split, records):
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
    if not split['train'] or not split['val']:
        raise ValueError('Wybierz co najmniej jedno nagranie do train i jedno do val.')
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
    return {'path': str(folder), **{part: f'{part}.txt' for part in split if split[part]},
            'names': {0: class_name}}


def sample_digest(rows):
    checksum = hashlib.sha256()
    for path, image_hash, label_hash in rows:
        checksum.update(json.dumps([path, image_hash, label_hash]).encode() + b'\n')
    return checksum.hexdigest()


def prepare_dataset(name, split=None, *, feeder=False):
    """Zapisz nowy eksperyment dopiero po sprawdzeniu wszystkich wybranych nagrań."""
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]*', name):
        raise ValueError('Nazwa eksperymentu może zawierać litery, cyfry, myślniki i podkreślenia.')
    root = settings.ROOT / 'results/feeder_detection/training' if feeder else TRAINING_DIR
    run = root / name
    if run.exists():
        raise FileExistsError(f'{run}: wybierz nową nazwę albo użyj istniejącego eksperymentu.')
    records = read_registry()
    if split is None:  # Dotychczasowe wywołanie z terminala.
        source = settings.ROOT / 'configs/split.yaml'
        text = source.read_text(encoding='utf-8')
        node = yaml.compose(text, Loader=yaml.SafeLoader)
        if isinstance(node, yaml.MappingNode) and len(node.value) != 3:
            raise ValueError(f'{source}: wpisz train, val i test dokładnie raz.')
        split = yaml.safe_load(text)
    validate_split(split, records)
    for warning in leakage_warnings(split, records):
        print('Uwaga:', warning)
    approvals = approved_labels()
    seen = {}
    hashes = {}
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / 'dataset'
        stage.mkdir()
        for part, ids in split.items():
            if not ids:
                continue
            images = stage / 'images' / part
            labels = stage / 'labels' / part
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            rows = []
            for ident in ids:
                samples = recording_samples(ident, approvals)
                if feeder:
                    samples = export_feeder_labels(samples, extraction_folder(ident), labels)
                if not samples:
                    raise ValueError(f'{ident}: brak zatwierdzonych klatek.')
                for image, label, image_hash, label_hash in samples:
                    if seen.setdefault(image_hash, part) != part:
                        raise ValueError(f'Identyczne zdjęcie w różnych zbiorach: {image.name}')
                    (images / image.name).symlink_to(image)
                    if not feeder:
                        (labels / label.name).symlink_to(label)
                    rows.append((f'./images/{part}/{image.name}', image_hash, label_hash))
            (stage / f'{part}.txt').write_text(''.join(path + '\n' for path, _, _ in rows), encoding='utf-8')
            hashes[part] = sample_digest(rows)
        class_name = 'feeder' if feeder else settings.CLASS_NAME
        config = dataset_config(run / 'dataset', split, class_name)
        (stage / 'dataset.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
        snapshot = {'recordings': split, 'samples_sha256': hashes}
        if feeder:
            snapshot['class_name'] = class_name
        (stage / 'experiment.yaml').write_text(yaml.safe_dump(snapshot, sort_keys=False), encoding='utf-8')
        run.mkdir()  # rezerwuje nazwę również przy równoczesnym przygotowaniu
        stage.rename(run / 'dataset')
    return run


def verify_dataset(run):
    """Sprawdź listy i zawartość dowiązań przed treningiem, wznowieniem lub oceną."""
    run = Path(run).resolve()
    if (run / 'config.yaml').is_file():
        return verify_legacy_dataset(run)
    folder = run / 'dataset'
    snapshot = yaml.safe_load((folder / 'experiment.yaml').read_text(encoding='utf-8'))
    split = validate_split(snapshot['recordings'], read_registry())
    path = folder / 'dataset.yaml'
    if yaml.safe_load(path.read_text(encoding='utf-8')) != dataset_config(folder, split, snapshot.get('class_name', settings.CLASS_NAME)):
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
