"""Eksport wybranych nagrań do paczki JPG z lokalnym manifestem."""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

from configs import settings
from .frames import extraction_folder, read_extraction, verify_extraction
from .io import atomic_write, digest
from .recordings import canonical_id, read_registry


def export_manifests():
    for path in sorted((settings.DATA / 'exports').glob('*/manifest.json')):
        if not path.parent.name.startswith('.'):
            yield path.parent, json.loads(path.read_text(encoding='utf-8'))


def exported_extractions(recording_ids):
    """Gotowe paczki bieżącej wersji ekstrakcji; manifesty są rejestrem eksportów."""
    exported = {ident: [] for ident in recording_ids}
    current = {}
    for ident in exported:
        plan = extraction_folder(ident) / 'extraction.json'
        if plan.is_file():
            current[ident] = json.loads(plan.read_text(encoding='utf-8'))
    for folder, manifest in export_manifests():
        if not (folder / 'images.zip').is_file():
            continue
        for ident in exported.keys() & set(manifest['recording_ids']):
            snapshot = folder / 'metadata' / (ident + '_extraction.json')
            if (ident in current and snapshot.is_file()
                    and json.loads(snapshot.read_text(encoding='utf-8')) == current[ident]
                    and all(frame + '.jpg' in manifest['frames'] for frame in current[ident]['frames'])):
                exported[ident].append(folder.resolve())
    return exported


def unannotated_frames(recording_id, *, verify_images=False):
    from .annotations import annotation_status

    plan, rows = verify_extraction(recording_id, verify_images=verify_images)
    return plan, [(image, sidecar, row) for image, sidecar, row in rows
                  if annotation_status(image, row)[0] == 'Do oznaczenia']


def export_recordings(recording_ids, name=None, *, only_unannotated=False, progress=None):
    if name is None:
        name = datetime.now().astimezone().strftime('export_%Y%m%d_%H%M%S_%f')
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', name):
        raise ValueError('Nazwa paczki: litery, cyfry, myślniki, podkreślenia')
    ids = [canonical_id(value) for value in recording_ids]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Wybierz nagrania bez powtórzeń')
    unknown = set(ids) - set(read_registry())
    if unknown:
        raise ValueError(f'Nieznane nagrania eksportu: {sorted(unknown)}')
    destination = settings.DATA / 'exports' / name
    if destination.exists():
        raise FileExistsError(f'Paczka już istnieje: {destination}')
    prepared = []
    for ident in ids:
        plan, rows = (unannotated_frames(ident, verify_images=True) if only_unannotated
                      else verify_extraction(ident))
        if not rows:
            raise ValueError(f'{ident}: brak zdjęć do eksportu.')
        prepared.append((plan, rows))
    total = sum(len(rows) for _, rows in prepared)
    if progress:
        progress(0, total)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix='.' + name) as staging:
        temporary = Path(staging) / name
        temporary.mkdir()
        metadata = temporary / 'metadata'
        metadata.mkdir()
        frames = {}
        hashes = defaultdict(list)
        with ZipFile(temporary / 'images.zip', 'w', compression=ZIP_STORED) as archive:
            for plan, rows in prepared:
                ident = plan['recording_id']
                atomic_write(metadata / (ident + '_extraction.json'), json.dumps(plan, ensure_ascii=False, indent=2) + '\n')
                for image, sidecar, row in rows:
                    if image.name in frames:
                        raise ValueError('Powtórzona nazwa zdjęcia')
                    content = image.read_bytes()
                    if hashlib.sha256(content).hexdigest() != row['image_sha256']:
                        raise ValueError(f'JPG zmienił się podczas eksportu: {image}')
                    # W archiwum są tylko surowe JPG, bez pustych/fikcyjnych etykiet.
                    archive.writestr(image.name, content)
                    atomic_write(metadata / sidecar.name, json.dumps(row, ensure_ascii=False, indent=2) + '\n')
                    frames[image.name] = row
                    hashes[row['image_sha256']].append(row['frame_id'])
                    if progress:
                        progress(len(frames), total)
        manifest = {'schema_version': 1, 'created_at': datetime.now(timezone.utc).isoformat(),
                    'export_path': str(destination.resolve()),
                    'recording_ids': ids, 'images_zip_sha256': digest(temporary / 'images.zip'),
                    'frame_count': len(frames), 'frames': frames,
                    'selection': 'unannotated' if only_unannotated else 'all',
                    'identical_image_groups': [v for v in hashes.values() if len(v) > 1],
                    'note': 'Keep locally. Platform may re-encode images; original SHA256 may not match downloaded JPG. Never guess renamed or ambiguous mappings.'}
        atomic_write(temporary / 'manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
        temporary.rename(destination)
    return destination


def completed_recordings():
    return [ident for ident in read_registry()
            if (extraction_folder(ident) / 'extraction.json').is_file() and read_extraction(ident)['complete']]


def pending_recordings():
    ids = completed_recordings()
    exported = exported_extractions(ids)
    return [ident for ident in ids if not exported[ident]]
