import csv
import json

import cv2
import numpy as np
import pytest

from services import eating
from services.eating_evaluation import metrics, validation_threshold


def test_only_contacts_and_assigned_feeder(tmp_path, monkeypatch):
    monkeypatch.setattr(eating, 'read_registry', lambda: {'rec_0001': {}})
    photo = tmp_path / 'photo.jpg'
    pig = dict(id=7, at_feeder=True, feeder_id=2, bbox=[1, 1, 8, 8])
    frame = dict(source=str(photo), frame=0, pigs=[pig, dict(id=4, at_feeder=False)],
                 feeders=[dict(id=1, bbox=[30, 30, 40, 40]), dict(id=2, bbox=[6, 4, 15, 12])])
    (tmp_path / 'parameters.json').write_text('{"method":"A"}')
    (tmp_path / 'contacts.json').write_text(json.dumps([frame]))
    photo_ids = {photo: ('rec_0001', 'rec_0001_F00000003')}
    cases, _ = eating.collect_cases([tmp_path], photo_ids)
    assert len(cases) == 1
    assert cases[0]['pig_id'] == 7 and cases[0]['frame_id'] == 'rec_0001_F00000003'
    assert cases[0]['feeder'] == frame['feeders'][1]['bbox']
    assert 'label' not in cases[0]
    with pytest.raises(ValueError, match='kilku wyników'):
        eating.collect_cases([tmp_path, tmp_path], photo_ids)


def test_target_and_context_near_border():
    frame = np.full((50, 80, 3), 10, dtype=np.uint8)
    views = eating.crops(frame, [-1, 0, 10, 15], [7, 10, 75, 48])
    assert views['pig_only'].shape == (15, 10, 3)
    context = views['pig_feeder']
    assert 10 < context.shape[1] < 75 and 15 < context.shape[0] < 48
    assert (context[0, 0] == (0, 215, 255)).all()
    assert (frame == 10).all()
    assert eating.classifier_image(context, 64).size == (64, 64)
    with pytest.raises(ValueError):
        eating.crops(frame, [90, 1, 100, 10], [1, 1, 20, 20])


def test_approved_pairs_and_recording_split(tmp_path, monkeypatch):
    from configs import settings
    from services.io import digest, write_json

    monkeypatch.setattr(settings, 'ROOT', tmp_path)
    monkeypatch.setattr(settings, 'DATA', tmp_path / 'data')
    records = {f'rec_{i:04}': dict(farm='A', building='B', pen=str(i)) for i in range(1, 4)}
    samples = {}
    monkeypatch.setattr(eating, 'read_registry', lambda: records)
    split = dict(zip(('train', 'val', 'test'), ([r] for r in records)))
    cases = []
    for rec in records:
        image = settings.DATA / 'frames' / rec / f'{rec}_F00000000.png'
        image.parent.mkdir(parents=True)
        assert cv2.imwrite(str(image), np.full((30, 40, 3), int(rec[-1]), dtype=np.uint8))
        samples[rec] = [dict(image=image.relative_to(tmp_path).as_posix(), image_sha256=digest(image))]
        for pig_id in range(1, 5):
            cases.append(dict(recording_id=rec, frame_id=f'{rec}_F00000000', pig_id=pig_id,
                              source=str(image), video=False, frame=0,
                              pig=[3, 3, 20, 20], feeder=[15, 15, 35, 25], feeder_id=1, image_sha256=digest(image)))
    review = tmp_path / 'review'
    path = eating.prepare_review(review, cases, {})
    assert eating.approved_cases(review) == []
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        i = int(row['pig_id']) - 1
        if i < 3:
            row.update(label=eating.CLASSES[i], approved='true')
        else:
            row['label'] = 'unknown'  # pole zatwierdzenia nadal puste
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    assert eating.prepare_review(review, cases, {}) == path
    item = dict(name='fixture', version=1, recordings=split, recording_metadata=records,
                samples=samples, purpose='training')
    write_json(settings.DATA / 'metadata/datasets.json', {'fixture': [item]})
    frozen = tmp_path / 'results/frozen/eating/demo/v1.json'
    eating.freeze_cases(review, frozen, 'fixture', 1)
    old = frozen.read_bytes()
    path.write_text(path.read_text().replace(',eating,', ',not_eating,'))
    assert frozen.read_bytes() == old
    binary, identity = eating.prepare_input(frozen, size=32, variant='pig_only')
    assert identity['counts'] == {'train': 2, 'val': 2, 'test': 2}
    assert identity['classes'] == {'not_eating': 0, 'eating': 1}
    assert eating.prepare_input(frozen, size=32, variant='pig_only') == (binary, identity)
    other, _ = eating.prepare_input(frozen, size=48, variant='pig_only')
    assert other != binary
    destination = eating.export_dataset(review, tmp_path / 'dataset', 32, frozen=frozen)
    manifest = json.loads((destination / 'manifest.json').read_text())
    assert len(manifest['cases']) == 9
    for case in manifest['cases']:
        assert case['recording_id'] in split[case['split']] and case['pig_id'] != 4
        for variant in eating.VARIANTS:
            crop = destination / variant / case['split'] / case['label'] / case['file']
            assert cv2.imread(str(crop)).shape == (32, 32, 3)
    with pytest.raises(FileExistsError):
        eating.export_dataset(review, destination, 32, frozen=frozen)
    next(binary.glob('train/*/*.png')).write_bytes(b'changed')
    with pytest.raises(ValueError, match='cache'):
        eating.prepare_input(frozen, size=32, variant='pig_only')


def test_unknown_low_confidence_and_metrics():
    scores = np.array([[.8, .1, .1], [.4, .35, .25], [.05, .05, .9]])
    truth = ['eating', 'not_eating', 'unknown']
    labels, _, rejected = eating.decisions(scores, .8)
    assert list(labels) == ['eating', 'unknown', 'unknown']
    assert list(rejected) == [False, True, False]
    report = metrics(truth, scores, .8)
    assert report['coverage'] == pytest.approx(2/3)
    assert report['decided_coverage'] == pytest.approx(1/3)
    assert report['accepted_accuracy'] == 1
    assert report['confusion_matrix'] == [[1, 0, 0], [0, 0, 1], [0, 0, 1]]
    assert metrics(truth, scores, 1)['accepted_accuracy'] is None
    selected, _ = validation_threshold(truth, scores, [.8, .5])
    assert selected['threshold'] == .5


def test_restore_binary_checkpoint_rebuilds_only_requested_input(tmp_path, monkeypatch):
    import shutil
    import yaml
    from configs import settings
    from services import huggingface as hf
    from services.io import digest, write_json
    from services.training import restore_training
    from types import SimpleNamespace

    origin, second, remote = (tmp_path / name for name in ('origin', 'second', 'remote'))
    monkeypatch.setattr(settings, 'ROOT', origin)
    monkeypatch.setattr(hf, 'ROOT', origin)
    cases = []
    split = {'train': ['rec_0001'], 'val': ['rec_0002'], 'test': []}
    for part, rec in [('train', 'rec_0001'), ('val', 'rec_0002')]:
        for index, label in enumerate(eating.BINARY_TARGET):
            frame = f'{rec}_F{index:08d}'
            image = origin / 'data/frames' / rec / (frame + '.jpg')
            image.parent.mkdir(parents=True, exist_ok=True)
            color = 50 * int(rec[-1]) + index
            assert cv2.imwrite(str(image), np.full((24, 24, 3), color, np.uint8))
            cases.append(dict(case_id=frame + '_P1', frame_id=frame, recording_id=rec, pig_id=1,
                              frame=index, video=False, source=image.relative_to(origin).as_posix(),
                              image_sha256=digest(image), split=part, approved=True, label=label,
                              pig=[1, 1, 12, 12], feeder=[9, 9, 16, 16]))
    manifest = origin / 'results/frozen/eating/demo/v1.json'
    write_json(manifest, dict(schema_version=1, purpose='training', split=split, cases=cases))
    _, identity = eating.prepare_input(manifest, size=32, variant='margin_0.5', mark_target=True)
    key = 'runs/eating_context/demo'
    run = origin / 'results' / key
    for name in ('weights/best.pt', 'weights/last.pt', 'results.csv', 'args.yaml'):
        target = run / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b'fixture')
    (run / 'model.yaml').write_text(yaml.safe_dump(dict(run_id='same', data=identity)))
    files = hf._local_results(run, f'results/{key}/')
    assert all('cache/' not in name for name in files)
    for name, path in files.items():
        (remote / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, remote / name)
    shutil.copytree(origin / 'data/frames', remote / 'frames')
    entries = {p.relative_to(remote).as_posix(): SimpleNamespace(size=p.stat().st_size, lfs={'sha256': digest(p)})
               for p in remote.rglob('*') if p.is_file()}
    monkeypatch.setattr(hf, 'remote_files', lambda revision: ('rev', entries))
    monkeypatch.setattr(hf, 'snapshot_download', lambda **kwargs: str(remote))
    monkeypatch.setattr(settings, 'ROOT', second)
    restored = restore_training(second / 'results' / key)
    assert yaml.safe_load((restored / 'model.yaml').read_text())['run_id'] == 'same'
    folder, reproduced = eating.prepare_input(second / 'results' / identity['manifest'], size=32,
                                             variant='margin_0.5', mark_target=True)
    assert reproduced == identity and len(list(folder.glob('*/*/*.png'))) == 4
