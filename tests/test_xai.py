import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from services import xai


class Tensor:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float32)
        self.shape, self.ndim = self.values.shape, self.values.ndim

    def cpu(self): return self
    def detach(self): return self
    def float(self): return self
    def numpy(self): return self.values
    def numel(self): return self.values.size


def result(rows):
    rows = np.asarray(rows, dtype=float).reshape(-1, 6)
    return SimpleNamespace(boxes=SimpleNamespace(xyxy=Tensor(rows[:, :4]), conf=Tensor(rows[:, 4]), cls=Tensor(rows[:, 5])))


class Layer:
    def __init__(self): self.hooks = []

    def register_forward_hook(self, callback):
        self.hooks.append(callback)
        return SimpleNamespace(remove=lambda: self.hooks.remove(callback))


class FeatureModel:
    def __init__(self, failure=None, invalid=False, skip=False):
        self.layers = [Layer(), Layer()]
        self.pre_hooks = []
        self.model = SimpleNamespace(model=self.layers, register_forward_pre_hook=self.register)
        self.failure, self.invalid, self.skip = failure, invalid, skip
        self.calls = []

    def register(self, callback):
        self.pre_hooks.append(callback)
        return SimpleNamespace(remove=lambda: self.pre_hooks.remove(callback))

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        if self.failure: raise self.failure
        if not self.skip:
            for callback in self.pre_hooks: callback(self.model, (Tensor(np.ones((1, 3, 8, 8))),))
            for layer in self.layers:
                for callback in layer.hooks:
                    values = np.arange(8).reshape(1, 2, 2, 2)
                    callback(layer, (), Tensor(values) if not self.invalid else [Tensor(values)])
        return [result([[0, 0, 4, 4, .8, 0]])]


class OcclusionModel:
    def __init__(self, ambiguous=False):
        self.calls = []
        self.ambiguous = ambiguous

    def predict(self, **kwargs):
        self.calls.append({**kwargs, 'source': kwargs['source'].copy()})
        confidence = .8 * float(kwargs['source'][:4, :4].mean()) / 100
        if self.ambiguous:
            return [result([[0, 0, 4, 4, confidence, 0], [0, 0, 4, 4, .7, 0]])]
        return [result([[0, 0, 4, 4, confidence, 0], [4, 4, 8, 8, .99, 0]])]


def test_eigencam_is_pca_not_mean_activation():
    pattern = np.array([[0., 1.], [2., 4.]], dtype=np.float32)
    activation = np.stack((pattern, -pattern))
    assert np.allclose(activation.mean(axis=0), 0)
    heat = xai.eigen_cam(activation)
    assert heat.shape == pattern.shape
    assert heat.min() == 0 and heat.max() == 1
    assert abs(np.corrcoef(heat.ravel(), pattern.ravel())[0, 1]) == pytest.approx(1)
    assert np.array_equal(xai.eigen_cam(np.ones((3, 2, 2))), np.zeros((2, 2)))
    with pytest.raises(ValueError): xai.eigen_cam(np.full((1, 2, 2), np.nan))


@pytest.mark.parametrize('portrait', [False, True])
def test_padding_removed_before_resizing_map(portrait):
    heat = np.ones((4, 4), dtype=np.float32)
    heat[[0, 3], :] = 100
    shape = (2, 4, 3)
    if portrait:
        heat = heat.T
        shape = (4, 2, 3)
    mapped = xai.to_original_map(heat, shape, (4, 4))
    assert mapped.shape == shape[:2] and np.allclose(mapped, 1)


def test_capture_features_and_cleanup():
    model = FeatureModel()
    _, maps, shape = xai.capture_features(model, np.zeros((8, 8, 3), dtype=np.uint8), [0, 1], {})
    assert shape == (8, 8) and set(maps) == {0, 1} and maps[0].shape == (2, 2, 2)
    assert model.pre_hooks == [] and all(not layer.hooks for layer in model.layers)
    assert model.calls[0]['save'] is False and model.calls[0]['visualize'] is False
    assert model.calls[0]['rect'] is False and model.calls[0]['quantize'] is None


@pytest.mark.parametrize('failure,invalid,skip,error', [(RuntimeError('forward error'), False, False, RuntimeError),
                                                      (None, True, False, ValueError), (None, False, True, RuntimeError)])
def test_capture_cleanup_on_error(failure, invalid, skip, error):
    model = FeatureModel(failure, invalid, skip)
    with pytest.raises(error): xai.capture_features(model, np.zeros((8, 8, 3), dtype=np.uint8), [0], {})
    assert model.pre_hooks == [] and all(not layer.hooks for layer in model.layers)


@pytest.mark.parametrize('indices', [[], [0, 0], [3], [-1], [True], [0, 1, 2, 3, 4]])
def test_invalid_layers_do_not_predict(indices):
    model = FeatureModel()
    with pytest.raises(ValueError): xai.capture_features(model, np.zeros((8, 8, 3), dtype=np.uint8), indices, {})
    assert model.calls == []


def test_matching_uses_iou_and_class_not_highest_confidence():
    target = np.array([0, 0, 4, 4, .8, 0])
    rows = np.array([[4, 4, 8, 8, .99, 0], [0, 0, 4, 4, .2, 0], [0, 0, 4, 4, .95, 1]])
    match = xai.match_detection(target, rows)
    assert match['status'] == 'matched' and match['confidence'] == .2 and match['iou'] == 1
    assert xai.match_detection(target, rows[[0, 2]])['status'] == 'missing'
    assert xai.match_detection(target, np.array([[0, 0, 4, 4, .8, 0], [0, 0, 4, 4, .7, 0]]))['status'] == 'ambiguous'
    assert np.allclose(xai.box_iou(target[:4], [[0, 0, 4, 4], [4, 4, 8, 8]]), [1, 0])


def test_grid_budget_boundaries_and_context():
    windows, total = xai.occlusion_windows((100, 180), 20, 10, 7)
    assert len(windows) == 7 and total > 7
    assert windows[0] == (0, 0, 20, 20) and windows[-1] == (160, 80, 180, 100)
    region = xai.context_box([1, 2, 6, 7], (10, 10), 1)
    assert region == (0, 1, 7, 8)
    windows, total = xai.occlusion_windows((10, 10), 50, 10, 7, region)
    assert windows == [region] and total == 1


@pytest.mark.parametrize('params', [{'patch_size': 0}, {'step': -1}, {'max_predictions': 257},
                                   {'max_predictions': True}, {'region': (4, 4, 2, 2)}])
def test_bad_occlusion_parameters_never_predict(params):
    model = OcclusionModel()
    with pytest.raises(ValueError):
        xai.occlusion_sensitivity(model, np.full((8, 8, 3), 100, np.uint8), np.array([0, 0, 4, 4, .8, 0]), {}, **params)
    assert model.calls == []


def test_occlusion_cost_effect_coverage_and_no_source_modification():
    image = np.full((8, 8, 3), 100, np.uint8)
    original = image.copy()
    model = OcclusionModel()
    report = xai.occlusion_sensitivity(model, image, np.array([0, 0, 4, 4, .8, 0]), {'conf': .25},
                                       patch_size=2, step=4, max_predictions=1, fill=(0, 0, 0))
    assert report['predictions'] == len(model.calls) == 1
    assert report['total_windows'] > 1
    assert np.array_equal(image, original)
    assert np.count_nonzero(report['coverage']) == 4
    assert np.isfinite(report['confidence_drop']).sum() == 4
    assert np.isnan(report['confidence_drop'][7, 7])
    row = report['records'][0]
    assert row['status'] == 'matched' and row['confidence'] == pytest.approx(.6)
    assert row['delta_confidence'] == pytest.approx(.2)
    assert row['iou'] == 1 and row['box'] == [0, 0, 4, 4]
    assert row['occluder_target_iou'] == pytest.approx(.25)
    assert model.calls[0]['conf'] == .001 and model.calls[0]['save'] is False


def test_ambiguous_matches_are_not_treated_as_zero_confidence():
    report = xai.occlusion_sensitivity(OcclusionModel(ambiguous=True), np.full((8, 8, 3), 100, np.uint8),
                                       np.array([0, 0, 4, 4, .8, 0]), {}, patch_size=8, max_predictions=1)
    assert report['records'][0]['status'] == 'ambiguous'
    assert report['records'][0]['confidence'] is None
    assert np.isnan(report['confidence_drop']).all()
    assert report['coverage'].all() and not report['valid_coverage'].any()


def notebook_cells():
    path = Path(__file__).resolve().parents[1] / 'xai_analysis.ipynb'
    notebook = json.loads(path.read_text())
    assert notebook['nbformat'] == 4
    return {cell['id']: cell for cell in notebook['cells'] if cell['cell_type'] == 'code'}


def test_notebook_import_and_parameters_do_not_load_models(monkeypatch):
    monkeypatch.setitem(sys.modules, 'ultralytics', None)
    def unexpected(*args, **kwargs): pytest.fail('Importy nie mogą uruchamiać predykcji.')
    monkeypatch.setattr(xai, 'predict_image', unexpected)
    monkeypatch.setattr(xai, 'capture_features', unexpected)
    scope = {'figures': {}}
    cells = notebook_cells()
    for name in ('xai-setup', 'xai-input', 'xai-method'):
        exec(compile(''.join(cells[name]['source']), name, 'exec'), scope)
    assert not any(name.startswith('RUN_') for name in scope)
    assert 'xai.detect(context)' in ''.join(cells['xai-detect']['source'])


@pytest.mark.parametrize('cell_id', ['xai-analysis', 'xai-eigen', 'xai-occlusion'])
def test_notebook_plots_service_results_without_saving(cell_id, tmp_path):
    import matplotlib.pyplot as plt
    cells = notebook_cells()
    scope = {'figures': {}}
    for name in ('xai-setup', 'xai-input', 'xai-method'):
        exec(''.join(cells[name]['source']), scope)
    image = np.full((8, 8, 3), 100, np.uint8)
    scope.update(PIG_INDEX=0, FEATURE_LAYERS=[0, 1], CAM_LAYER=0,
                 MAX_OCCLUSIONS=2, PATCH_SIZE=2, STEP=4, FILL_BGR=(0, 0, 0), OUTPUT_DIR=tmp_path / 'outputs')
    scope['context'] = {'model': OcclusionModel() if cell_id == 'xai-occlusion' else FeatureModel(),
                        'image': image, 'boxes': np.array([[0, 0, 4, 4, .8, 0]]), 'options': {},
                        'image_path': Path('synthetic.jpg'), 'model_path': Path('fake.pt')}
    try:
        exec(''.join(cells[cell_id]['source']), scope)
        assert scope['figures']
        assert not scope['OUTPUT_DIR'].exists()
    finally:
        plt.close('all')
