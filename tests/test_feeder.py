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
