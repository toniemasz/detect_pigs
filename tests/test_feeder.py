import csv
import json
from types import SimpleNamespace

import pytest
import yaml

from services.datasets import prepare_dataset, verify_dataset
from services.feeder import detection_tables
from test_training import SPLIT, source


@pytest.fixture
def feeders(source):
    for ids in SPLIT.values():
        record = source / 'data/frames' / ids[0]
        folder = record / 'feeder'
        (folder / 'labels').mkdir(parents=True)
        (folder / 'classes.txt').write_text('pig\nFeeder\n')
        pig = sorted((record / 'labels').glob('*.txt'))[0]
        content = pig.read_bytes()
        if ids == SPLIT['train']:
            content += b'1 .5 .5 .3 .2\n1 .2 .2 .1 .1\n'
        (folder / 'labels' / pig.name).write_bytes(content)
    return source


def test_feeder_dataset(feeders):
    run = prepare_dataset('demo', SPLIT, feeder=True)
    config = yaml.safe_load(verify_dataset(run).read_text())
    assert config['names'] == {0: 'feeder'}
    assert run == feeders / 'results/feeder_detection/training/demo'
    folder = run / 'dataset'
    for part in SPLIT:
        entries = (folder / f'{part}.txt').read_text().splitlines()
        assert len(entries) == 1  # druga zatwierdzona klatka pig nie ma pliku feeder
        image = folder / entries[0]
        label = folder / 'labels' / part / image.with_suffix('.txt').name
        assert image.is_file() and not label.is_symlink()
        assert label.read_bytes() == (b'0 .5 .5 .3 .2\n0 .2 .2 .1 .1\n' if part == 'train' else b'')
    original = next((feeders / 'data/frames/rec_0001/feeder/labels').glob('*.txt'))
    assert original.read_bytes().endswith(b'1 .5 .5 .3 .2\n1 .2 .2 .1 .1\n')
    with pytest.raises(FileExistsError):
        prepare_dataset('demo', SPLIT, feeder=True)
    label.write_text('changed')
    with pytest.raises(ValueError, match='Zmieniono'):
        verify_dataset(run)


@pytest.mark.parametrize('damage', ['prefix', 'coordinates', 'classes', 'missing', 'orphan', 'split'])
def test_reject_invalid_feeder_dataset(feeders, damage):
    folder = feeders / 'data/frames/rec_0001/feeder'
    label = next((folder / 'labels').glob('*.txt'))
    split = SPLIT.copy()
    if damage == 'prefix':
        label.write_text('1 .5 .5 .1 .1\n')
    elif damage == 'coordinates':
        label.write_text('0 .5 .5 .2 .2\n1 .1 .1 .9 .9\n')
    elif damage == 'classes':
        (folder / 'classes.txt').write_text('Feeder\npig\n')
    elif damage == 'missing':
        label.unlink()
    elif damage == 'orphan':
        label.rename(label.with_name('orphan.txt'))
    else:
        split['val'] = split['train']
    with pytest.raises(ValueError):
        prepare_dataset('demo', split, feeder=True)
    assert not (feeders / 'results/feeder_detection/training/demo').exists()


@pytest.mark.parametrize('boxes', [[], [[2, 4, 6, 8, 0.75, 0]]])
def test_detection_tables(tmp_path, boxes):
    import torch

    result = SimpleNamespace(boxes=torch.tensor(boxes))
    with detection_tables(tmp_path) as write:
        write('test.mp4', 42, result)
    rows = json.loads((tmp_path / 'detections.json').read_text())
    with (tmp_path / 'detections.csv').open() as stream:
        csv_rows = list(csv.DictReader(stream))
    assert len(csv_rows) == len(rows) == len(boxes)
    if boxes:
        assert rows[0] == dict(source='test.mp4', frame=42, class_id=0, class_name='feeder',
                               confidence=0.75, x1=2, y1=4, x2=6, y2=8)
        assert csv_rows[0]['frame'] == '42'


@pytest.fixture
def manual_source(feeders):
    from services.recordings import read_registry, write_registry, source_signature

    ident = 'rec_0001'
    root = feeders / 'data/frames' / ident
    video = feeders / 'test.avi'
    video.write_bytes(b'original')
    records = read_registry()
    config = dict(roi=[4, 8, 16, 16], polygon=None)
    records[ident].update(filepath=str(video), extraction_roi=config['roi'], camera='A')
    write_registry(records)
    plan = json.loads((root / 'extraction.json').read_text())
    plan.update(source_metadata=dict(frame_width=32, frame_height=32), recording_snapshot=records[ident],
                source_signature=source_signature(video), config=config)
    (root / 'extraction.json').write_text(json.dumps(plan))
    for frame in plan['frames']:
        path = root / (frame + '.json')
        row = json.loads(path.read_text())
        row.update(recording_metadata=records[ident], extraction=config, source_signature=plan['source_signature'])
        path.write_text(json.dumps(row))
    reference = [[.35, .4, .65, .6], [.15, .15, .25, .25]]
    (root / 'feeder/reference.json').write_text(json.dumps(reference))
    return root, video


def test_roi_reference_and_frame_override(manual_source):
    from services.feeder import manual_layout

    root, video = manual_source
    original = next((root / 'feeder/labels').iterdir()).read_bytes()
    override = root / 'labels/rec_0001_F00000001.txt'
    (root / 'feeder/labels' / override.name).write_bytes(override.read_bytes() + b'1 .5 .5 .2 .2\n')
    boxes = manual_layout(video, (32, 32), recording_id=root.name)
    assert len(boxes(1)) == 1
    assert len(boxes(12)) == 2
    assert boxes(12)[0]['bbox'] == pytest.approx([9.6, 14.4, 14.4, 17.6])
    frame = root / 'rec_0001_F00000002.jpg'
    assert manual_layout(frame, (16, 16))(0)[0]['bbox'] == pytest.approx([5.6, 6.4, 10.4, 9.6])
    assert (root / 'feeder/labels/rec_0001_F00000000.txt').read_bytes() == original


@pytest.mark.parametrize('damage', ['missing', 'reference', 'roi', 'source', 'camera', 'size', 'foreign'])
def test_manual_refuses_unverified_input(manual_source, damage):
    from services.feeder import manual_layout
    from services.recordings import read_registry, write_registry

    root, video = manual_source
    size = (32, 32)
    if damage == 'missing':
        next((root / 'feeder/labels').iterdir()).unlink()
    elif damage == 'reference':
        (root / 'feeder/reference.json').write_text('[0,0,1,1]')
    elif damage in ('camera', 'roi'):
        records = read_registry()
        records[root.name]['camera' if damage == 'camera' else 'extraction_roi'] = 'B' if damage == 'camera' else None
        write_registry(records)
    elif damage == 'size':
        size = (16, 16)
    elif damage == 'foreign':
        video = root / 'another.avi'
    else:
        video.write_bytes(b'other video')
    with pytest.raises(ValueError):
        manual_layout(video, size, recording_id=root.name)
