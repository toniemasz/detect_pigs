import copy
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from configs import settings
from services.io import digest
from services.annotations import class_mapping, import_annotations as service_import, validate_box
from services.errors import BatchOperationError
from pipelines.anotacje.import_dialog import show_report


def import_annotations(*args, **kwargs):
    try:
        report = service_import(*args, **kwargs)
    except BatchOperationError as exc:
        report = exc.report
    show_report(report)
    return report
from services.recordings import write_registry

BOX = [0, .5, .5, .2, .2]


@pytest.mark.parametrize('box', [
    [0, .5, .02962, .09375, .05928],
    [0, .09997, .5, .2, .2],
    [0, .90003, .5, .2, .2],
    [0, .5, .90003, .2, .2],
])
def test_export_edge_rounding_is_accepted_without_clipping(box):
    assert list(map(float, validate_box(box, 0, 'test').split())) == box


@pytest.mark.parametrize('box', [
    [0, .0999, .5, .2, .2], [0, .9001, .5, .2, .2],
    [0, .5, .0999, .2, .2], [0, .5, .9001, .2, .2],
])
def test_edge_excess_above_tolerance_is_rejected(box):
    with pytest.raises(ValueError, match='poza obraz'):
        validate_box(box, 0, 'test')


@pytest.mark.parametrize('names', [{'0': 'Pig'}, {0: 'PIG'}, [' pig ']])
def test_class_name_is_case_insensitive(names):
    assert class_mapping({'class_names': names}) == 0


@pytest.mark.parametrize('names', [{'1': 'Pig'}, {'0': 'Pig', '1': 'person'},
                                 ['person'], {'0': None}, {}])
def test_class_mapping_rejects_other_classes(names):
    with pytest.raises(ValueError, match='klasa'):
        class_mapping({'class_names': names})


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'ROOT', tmp_path)
    monkeypatch.setattr(settings, 'DATA', tmp_path / 'data')
    records, exported = {}, {}
    for ident in ('rec_0001', 'rec_0002'):
        records[ident] = {'recording_id': ident, 'pig_count': None}
        folder = settings.DATA / 'frames' / ident
        folder.mkdir(parents=True)
        frames = []
        for number in range(100):
            frame = f'{ident}_F{number:08d}'
            image = folder / (frame + '.jpg')
            image.write_bytes(f'synthetic-{frame}'.encode())
            row = {'recording_id': ident, 'frame_id': frame, 'frame_number': number,
                   'filename': image.name, 'pig_count': None, 'recording_metadata': records[ident],
                   'source_signature': {}, 'extraction': {}, 'image_sha256': digest(image)}
            image.with_suffix('.json').write_text(json.dumps(row))
            exported[image.name] = row
            frames.append(frame)
        (folder / 'extraction.json').write_text(json.dumps({
            'recording_id': ident, 'complete': True, 'frames': frames,
            'recording_snapshot': records[ident], 'source_signature': {}, 'config': {}}))
    write_registry(records)
    manifest = settings.DATA / 'exports' / 'fixture' / 'manifest.json'
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({'recording_ids': list(records), 'frames': exported}))
    return tmp_path


def source(local, annotated, *, total=None):
    rows = [{'type': 'dataset', 'task': 'detect', 'class_names': {'0': 'pig'}}]
    for number in range(total if total is not None else annotated):
        row = {'type': 'image', 'file': f'rec_0001_F{number:08d}.jpg', 'split': 'train'}
        if number < annotated:
            row['annotations'] = {'boxes': [BOX]}
        rows.append(row)
    path = local / 'export.ndjson'
    path.write_text('\n'.join(json.dumps(row) for row in rows))
    return path


def label(ident='rec_0001', number=0):
    return settings.DATA / 'frames' / ident / 'labels' / f'{ident}_F{number:08d}.txt'


def rewrite(path, rows):
    header = json.loads(path.read_text().splitlines()[0])
    path.write_text('\n'.join(json.dumps(row) for row in [header, *rows]))


def test_partial_repeated_and_incremental(local, capsys):
    path = source(local, 30, total=100)
    originals = {p: p.read_bytes() for p in (settings.DATA / 'frames').glob('*/*') if p.is_file()}
    first = import_annotations(path, confirmed=True)['recordings']['rec_0001']
    assert (first['added'], first['unannotated'], first['total_labeled'], first['total_boxes']) == (30, 70, 30, 30)
    saved = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in label().parent.glob('*.txt')}
    second = import_annotations(path, confirmed=True)['recordings']['rec_0001']
    assert second['duplicates'] == 30 and second['added'] == 0
    third = import_annotations(source(local, 50, total=100), confirmed=True)['recordings']['rec_0001']
    assert (third['added'], third['duplicates'], third['total_labeled']) == (20, 30, 50)
    assert all((p.read_bytes(), p.stat().st_mtime_ns) == value for p, value in saved.items())
    assert all(p.read_bytes() == content for p, content in originals.items())
    assert not label(number=50).exists()
    assert not list(settings.DATA.rglob('train.txt'))
    assert not list(settings.DATA.rglob('data*.yaml'))
    reports = list((settings.DATA / 'imports').glob('*.json'))
    assert len(reports) == 3
    assert json.loads(reports[-1].read_text())['confirmed_reviewed'] is True
    text = capsys.readouterr().out
    assert 'rec_0001_F00000000.jpg' in text and 'istniejące ramki: 1' in text


def test_conflicts_and_same_frame_number_in_two_recordings(local):
    path = source(local, 1)
    import_annotations(path, confirmed=True)
    before = label().read_bytes()
    rows = [{'type': 'image', 'file': 'rec_0001_F00000000.jpg', 'annotations': {'boxes': [BOX, BOX]}},
            {'type': 'image', 'file': 'rec_0002_F00000000.jpg', 'annotations': {'boxes': [BOX]}}]
    rewrite(path, rows)
    result = import_annotations(path, confirmed=True)
    assert result['recordings']['rec_0001']['conflicts'] == 1
    assert result['recordings']['rec_0002']['added'] == 1
    conflict = result['details'][0]
    assert (conflict['existing_boxes'], conflict['imported_boxes']) == (1, 2)
    assert label().read_bytes() == before
    assert label('rec_0002').exists()
    # Różna geometria przy tej samej liczbie ramek również jest konfliktem.
    rows[0]['annotations']['boxes'] = [[0, .4, .4, .2, .2]]
    rewrite(path, rows[:1])
    assert import_annotations(path, confirmed=True)['recordings']['rec_0001']['conflicts'] == 1
    assert label().read_bytes() == before


@pytest.mark.parametrize('change', [
    {'annotations': {'boxes': [[1, .5, .5, .2, .2]]}},
    {'annotations': {'boxes': [[0, float('nan'), .5, .2, .2]]}},
    {'annotations': {'boxes': [[0, .99, .5, .2, .2]]}},
    {'annotations': {'boxes': [[0, .5, .5, 0, .2]]}},
    {'annotations': {'boxes': [[0, .5, .5, .2, .2, .9]]}},
    {'annotations': {'boxes': [[False, .5, .5, .2, .2]]}},
    {'annotations': {'boxes': 'bad'}},
    {'annotations': {'segments': [[0, .1, .2]]}},
    {'metadata': {'reviewed': False}},
    {'file': 'frame_00000000.jpg'},
    {'file': 'rec_9999_F00000000.jpg'},
    {'file': 'rec_0002/rec_0001_F00000000.jpg'},
    {'file': '../rec_0001_F00000000.jpg'},
    {'file': None},
])
def test_invalid_rows_skip_without_losing_valid_rows(local, change):
    path = source(local, 1)
    row = {'type': 'image', 'file': 'rec_0001_F00000000.jpg', 'annotations': {'boxes': [BOX]}}
    row.update(change)
    good = {'type': 'image', 'file': 'rec_0001_F00000001.jpg', 'annotations': {'boxes': [BOX]}}
    rewrite(path, [row, good])
    result = import_annotations(path, confirmed=True)
    assert result['recordings']['rec_0001']['added'] == 1
    assert not label().exists() and label(number=1).exists()
    assert result['details'][0]['status'] in ('invalid', 'unmatched')


def test_conflicting_repeated_source_prevents_first_write(local):
    path = source(local, 1)
    row = {'type': 'image', 'file': 'rec_0001_F00000000.jpg', 'annotations': {'boxes': [BOX]}}
    changed = copy.deepcopy(row)
    changed['annotations']['boxes'].append(BOX)
    rewrite(path, [row, changed])
    result = import_annotations(path, confirmed=True)
    assert result['recordings']['rec_0001']['conflicts'] == 2
    assert not label().exists()


def test_box_order_and_tiny_coordinates_are_preserved(local):
    path = source(local, 1)
    tiny = [0, .4, .4, 1e-10, .1]
    row = {'type': 'image', 'file': 'rec_0001_F00000000.jpg',
           'annotations': {'boxes': [BOX, tiny]}}
    rewrite(path, [row])
    import_annotations(path, confirmed=True)
    saved = label().read_bytes()
    assert any(float(line.split()[3]) > 0 for line in saved.decode().splitlines())
    row['annotations']['boxes'].reverse()
    rewrite(path, [row])
    result = import_annotations(path, confirmed=True)['recordings']['rec_0001']
    assert result['duplicates'] == 1 and result['total_boxes'] == 2
    assert label().read_bytes() == saved


def test_zip_missing_empty_duplicate_and_invalid_existing(local):
    path = local / 'export.zip'
    with ZipFile(path, 'w') as archive:
        archive.writestr('data.yaml', 'names: [pig]\n')
        for number in range(3):
            archive.writestr(f'images/train/rec_0001_F{number:08d}.jpg', b'unused')
        archive.writestr('labels/train/rec_0001_F00000000.txt', '0 .5 .5 .2 .2\n')
        archive.writestr('labels/train/rec_0001_F00000001.txt', '')
    result = import_annotations(path, confirmed=True)['recordings']['rec_0001']
    assert result['added'] == 1 and result['unannotated'] == 2
    label().write_text('invalid existing data')
    before = label().read_bytes()
    result = import_annotations(path, confirmed=True)['recordings']['rec_0001']
    assert result['conflicts'] == 1 and result['invalid_existing'] == 1
    assert result['total_labeled'] == 0
    assert label().read_bytes() == before
    assert not label(number=1).exists() and not label(number=2).exists()


def test_class_header_and_confirmation_are_required(local):
    path = source(local, 1)
    with pytest.raises(ValueError, match='potwierdzenia'):
        import_annotations(path)
    path.write_text(path.read_text().replace('"pig"', '"person"'))
    with pytest.raises(ValueError, match='klasa'):
        import_annotations(path, confirmed=True)
    assert not label().exists()


def test_changed_image_or_export_manifest_is_rejected(local):
    path = source(local, 1)
    manifest = settings.DATA / 'exports' / 'fixture' / 'manifest.json'
    manifest.write_text(json.dumps({'frames': {}}))
    result = import_annotations(path, confirmed=True)
    assert result['details'][0]['status'] == 'unmatched'
    assert not label().exists()
    image = label().parent.parent / 'rec_0001_F00000000.jpg'
    image.write_bytes(b'changed')
    result = import_annotations(path, confirmed=True)
    assert 'Uszkodzone' in result['details'][0]['reason']
    assert not label().exists()


def test_cancel_and_confirm_picker(local, monkeypatch):
    import pipelines.anotacje.import_dialog as module
    monkeypatch.setattr(module, 'choose_source', lambda: None)
    assert module.import_from_dialog() is None
    path = source(local, 1)
    monkeypatch.setattr(module, 'choose_source', lambda: path)
    monkeypatch.setattr(module, 'confirm_annotations', lambda: False)
    assert module.import_from_dialog() is None
    assert not label().exists()
    monkeypatch.setattr(module, 'confirm_annotations', lambda: True)
    assert module.import_from_dialog()['recordings']['rec_0001']['added'] == 1


def test_overwrite_extraction_protects_annotations(local):
    from services.frames import rebuild_extraction
    path = source(local, 1)
    import_annotations(path, confirmed=True)
    before = label().read_bytes()
    with pytest.raises(ValueError, match='etykiety'):
        rebuild_extraction('rec_0001')
    assert label().read_bytes() == before
