import csv
import json

import pytest

from services.contact import assign_contacts, contact_files
from services.contact_evaluation import METHODS, evaluate_frame, manual_reviews, match_pigs


def obj(id, bbox):
    return dict(id=id, bbox=bbox, confidence=.8)


PIG = obj(1, [0, 0, 10, 10])


@pytest.mark.parametrize('box,touch,ratio', [
    ([11, 0, 20, 10], False, 0), ([10, 1, 12, 9], True, 0),
    ([10, 10, 12, 12], True, 0), ([11, 11, 12, 12], False, 0),
    ([0, 0, 1, 5], True, .05), ([-1, -1, 12, 12], True, 1),
])
def test_geometry(box, touch, ratio):
    feeders = [obj(1, box)]
    for method, threshold in METHODS:
        row, = assign_contacts([PIG], feeders, method, threshold)
        expected = touch if method == 'A' else ratio >= threshold
        assert row['at_feeder'] is expected
        assert row['feeder_id'] == (1 if expected else None)
        assert row['overlap_ratio'] == ratio
        assert row['confidence'] == .8


def test_select_one_feeder_and_allow_shared_feeder():
    feeders = [obj(4, [10, 0, 20, 10]), obj(3, [0, 0, 8, 5]), obj(2, [0, 0, 4, 10])]
    rows = assign_contacts([PIG, obj(2, PIG['bbox'])], feeders, 'A', None)
    assert [(r['feeder_id'], r['overlap_ratio']) for r in rows] == [(2, .4), (2, .4)]
    assert assign_contacts([], feeders, 'A', None) == []
    row, = assign_contacts([PIG], [], 'B', .01)
    assert (row['at_feeder'], row['feeder_id'], row['overlap_ratio']) == (False, None, 0)


@pytest.mark.parametrize('box', [[0, 0, 0, 1], [1, 1, 2, 0], [0, 0, float('nan'), 1]])
def test_invalid_geometry(box):
    with pytest.raises(ValueError):
        assign_contacts([obj(1, box)], [], 'A', None)
    with pytest.raises(ValueError):
        assign_contacts([PIG], [obj(1, box)], 'B', .1)


def test_scoring_uses_review_and_counts_unmatched_pigs():
    truth = [False, True]
    boxes = [PIG['bbox'], [20, 0, 30, 10]]
    pigs = [PIG, obj(2, [40, 0, 50, 10])]
    assert evaluate_frame(pigs, [obj(1, [0, 0, 50, 10])], boxes, truth) == [(0, 2, 1)] * 6
    assert evaluate_frame([], [], boxes, truth) == [(0, 0, 1)] * 6
    assert evaluate_frame([PIG, PIG], [PIG], [PIG['bbox']], [True]) == [(1, 1, 0)] * 6
    assert match_pigs([PIG], [[0, 0, 5, 10]]) == {0: 0}


def test_manual_review_requires_complete_frame(tmp_path):
    path = tmp_path / 'reviews.csv'
    frames = {'frame': dict(image_hash='photo', label_hash='labels', boxes=[PIG['bbox']]*2)}
    assert manual_reviews(path, frames) == {}
    rows = path.read_text().splitlines()
    rows[1] += 'true'
    path.write_text('\n'.join(rows))
    assert manual_reviews(path, frames) == {}
    rows[2] += 'false'
    path.write_text('\n'.join(rows))
    assert manual_reviews(path, frames) == {'frame': [True, False]}
    frames['frame']['label_hash'] = 'changed'
    with pytest.raises(ValueError):
        manual_reviews(path, frames)


def test_export_empty_frame_and_unassigned_feeder(tmp_path):
    with contact_files(tmp_path) as write:
        write('video', 0, [], [])
        write('video', 1, [], [PIG])
    frames = json.loads((tmp_path / 'contacts.json').read_text())
    assert frames[0]['pigs'] == frames[0]['feeders'] == []
    assert frames[1]['feeders'] == [PIG]
    with (tmp_path / 'contacts.csv').open() as stream:
        row, = csv.DictReader(stream)
    assert row['object'] == 'feeder' and row['frame'] == '1'


@pytest.mark.parametrize('percent', [1, 5, 10, 15, 20])
def test_method_b_inclusive_threshold(percent):
    pig = obj(1, [0, 0, 100, 10])
    for width, expected in [(percent, True), (percent - .001, False)]:
        row, = assign_contacts([pig], [obj(3, [0, 0, width, 10])], 'B', percent / 100)
        assert row['at_feeder'] is expected
        assert row['feeder_id'] == (3 if expected else None)
