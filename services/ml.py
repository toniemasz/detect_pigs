"""Publiczne API notebooków. Zbiory i wyniki wskazują niezmienne wersje danych."""
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
from fnmatch import fnmatchcase
from functools import wraps
import json
from itertools import islice
from pathlib import Path
import re
import shutil
import subprocess
from uuid import uuid4
from tempfile import TemporaryDirectory
import warnings

from filelock import FileLock
import pandas as pd
import yaml

from configs import settings
from . import datasets as ds, huggingface as hf
from .datasets import Dataset, display_table
from .eating import EatingDataset, ExportedEatingDataset
from .io import digest, write_json
from .training import training_session

__all__ = ['Dataset', 'Result', 'list_datasets', 'load_dataset', 'new_dataset', 'prepare_dataset', 'save_result',
           'load_result', 'list_results', 'compare_results', 'enable_checkpoints', 'show_results']

ROOT = settings.ROOT / 'results'
TRAINING_FOLDERS = {'pig': 'training', 'feeder': 'feeder_detection/training',
                    'eating': 'eating_classification/training'}


def _result_group(group):
    if group is None:
        return None
    value = hf.relative_path(group)
    if value != str(group) or '/' in value:
        raise ValueError('Grupa musi być nazwą pojedynczego folderu, bez ścieżki.')
    return value


def _path_group(path):
    """Grupa ze struktury katalogu; stare metadane W&B odczytuje Result.group."""
    for folder in (*TRAINING_FOLDERS.values(), 'runs', 'experiments'):
        base = ROOT / folder
        if path.is_relative_to(base):
            parts = path.relative_to(base).parts
            if folder == 'experiments' and len(parts) == 2 and parts[-1] == 'result':
                return None
            if len(parts) == 2:
                return parts[0]
            if folder == 'experiments' and len(parts) == 3 and parts[-1] == 'result':
                return parts[0]
    return None


def _read(path):
    if not path.is_file():
        return {}
    text = path.read_text(encoding='utf-8')
    return json.loads(text) if path.suffix == '.json' else yaml.safe_load(text) or {}


def _protocols():
    protocols = {p.parent.name: p for p in (settings.DATA / 'datasets').glob('**/cases.json')}
    for folder in (ROOT / 'frozen/eating').glob('*'):
        files = [p for p in folder.glob('v*.json') if p.stem[1:].isdigit()] if folder.is_dir() else []
        if files:
            protocols.setdefault(folder.name, max(files, key=lambda p: int(p.stem[1:])))
    return protocols


def prepare_dataset(dataset, *, task=None, name=None, **representation):
    """Przygotuj raz wejście modelu i sprawdź jego niezmienność przy ponownym użyciu."""
    if isinstance(dataset, str):
        dataset = load_dataset(dataset, task=task, **representation)
    if name is not None and name != dataset.name:
        raise ValueError('Nowy skład zapisuj przez new_dataset(name, ...).')
    path = dataset.directory if dataset.task == 'eating' else dataset.create_yaml()
    folder = path if path.is_dir() else path.parent.parent
    if isinstance(dataset, Dataset):
        from .io import write_new
        definition = dict(item=dataset.snapshot, split=dataset.split, train_images=dataset.train_images, task=dataset.task)
        if dataset.prepare_splits is not None:
            definition['prepare_splits'] = list(dataset.prepare_splits)
        if not (folder / 'definition.json').is_file():
            write_new(folder / 'definition.json', json.dumps(definition, sort_keys=True).encode())
    receipt = _read(folder / 'prepared.json')
    ds.seal_dataset(folder, receipt.get('identity', dataset.identity))
    return path


def load_dataset(name, *, task=None, version=None, identity=None, prepare_splits=None, **representation):
    """Otwórz zbiór; jawna wersja i tożsamość muszą być potwierdzone bez fallbacku."""
    if version is not None and (task == 'eating' or representation):
        raise ValueError('Jawna wersja dotyczy nazwanych zbiorów detekcji.')
    dataset = _load_dataset(name, task=task, version=version,
                           metadata_only=prepare_splits is not None or identity is not None or version is not None,
                           **representation)
    if version is not None and (not isinstance(dataset, Dataset) or dataset.version != version):
        raise ValueError(f'Brak zbioru {name} w wersji {version}.')
    if identity is not None and dataset.identity != identity:
        raise ValueError('Nie można potwierdzić dokładnej tożsamości zbioru. Start zatrzymany.')
    if prepare_splits is not None:
        if not isinstance(dataset, Dataset):
            raise ValueError('prepare_splits dotyczy detekcji.')
        dataset = Dataset(dataset.snapshot, dataset.task, dataset.split, dataset.train_images,
                          prepare_splits=prepare_splits)
    return dataset


def _load_dataset(name, *, task=None, version=None, metadata_only=False, **representation):
    name = hf.relative_path(name)
    name = ds.dataset_aliases().get('names', {}).get(name, name)
    folder = settings.DATA / 'datasets' / name
    identity = _read(folder / 'identity.json')
    if identity.get('task') == 'eating' and (folder / 'prepared.json').is_file():
        ds.restore_dataset_reference(ds.dataset_reference_file(folder))
        return _dataset_from(identity, prepared=folder)
    definition = _read(folder / 'definition.json')
    if definition and not (folder / 'source.json').is_file():
        if not metadata_only:
            if not (folder / 'prepared.json').is_file():
                hf.download_named_dataset(name)
            ds.restore_dataset_reference(ds.dataset_reference_file(folder))
        item = dict(definition['item'], name=name)
        dataset = Dataset(item, task or definition['task'], definition['split'], definition['train_images'],
                          prepare_splits=definition.get('prepare_splits'))
        dataset._storage_name = name
        return dataset
    if (folder / 'cases.json').is_file():
        return EatingDataset(folder / 'cases.json', **representation)
    protocols = _protocols()
    if name in protocols and task in (None, 'eating'):
        return EatingDataset(protocols[name], **representation)
    export = settings.DATA / 'datasets' / name / 'manifest.json'
    if not export.is_file():
        export = ROOT / 'eating_classification/datasets' / name / 'manifest.json'
    if export.is_file() and task in (None, 'eating'):
        return ExportedEatingDataset(export, **representation)
    if task == 'eating':
        try:
            folder = hf.download_named_dataset(name)
        except FileNotFoundError:
            return EatingDataset(hf.download_protocol(name), **representation)
        if not any((folder / marker).is_file() for marker in ('cases.json', 'manifest.json', 'identity.json')):
            raise ValueError(f'{name}: wskaż konkretny zbiór wewnątrz grupy.')
        return load_dataset(name, task=task, **representation)
    if representation:
        raise ValueError('Parametry reprezentacji dotyczą klasyfikacji.')
    if version is not None:
        try:
            item = ds.load_dataset(name, version)
        except ValueError:
            hf.refresh_dataset_catalog()
            if (folder / 'definition.json').is_file() and not (folder / 'source.json').is_file():
                return _load_dataset(name, task=task, version=version, metadata_only=True)
            item = ds.load_dataset(name, version)
        return Dataset(item, task)
    catalog = ds.dataset_catalog()
    if name not in catalog and name + '_v1' in catalog:
        name += '_v1'
    if name not in catalog:
        if metadata_only:
            hf.refresh_dataset_catalog()
            if (folder / 'definition.json').is_file():
                return _load_dataset(name, task=task, version=version, metadata_only=True)
        else:
            hf.download_named_dataset(name)
        catalog = ds.dataset_catalog()
    if name not in catalog:
        try:
            item = hf.remote_dataset_version(name, None)
        except ValueError:
            if task is None:
                return EatingDataset(hf.download_protocol(name), **representation)
            raise
    else:
        item = catalog[name][-1]
    return Dataset(item, task)


def new_dataset(name, *, train=None, val=None, test=None, base=None, train_fraction=1, seed=42,
                task=None, review=None, validation_recording=None, **representation):
    """Zapisz nową nazwę. Udział treningowy losuje całe kojce ze stałym ziarnem."""
    if Path(hf.relative_path(name)).name != name:
        raise ValueError('Podaj nazwę bez ścieżki.')
    export = ROOT / 'eating_classification/datasets' / name / 'manifest.json'
    if name in ds.dataset_catalog() or name in _protocols() or export.is_file():
        raise FileExistsError(name)
    if isinstance(base, str):
        base = load_dataset(base)
    if review is None and not isinstance(base, EatingDataset) and task != 'eating':
        if representation or validation_recording is not None:
            raise ValueError('Reprezentacja i validation_recording dotyczą klasyfikacji.')
        return ds.create_named_dataset(name, train=train, val=val, test=test, base=base,
                                       train_fraction=train_fraction, seed=seed, task=task)
    from .eating import freeze_cases, subset_cases
    path = settings.DATA / 'datasets' / name / 'cases.json'
    path.parent.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent.parent) as tmp:
        stage = Path(tmp) / 'protocol'
        manifest = stage / path.name
        if review is not None and isinstance(base, Dataset):
            if train_fraction != 1 or any(part is not None for part in (train, val, test)):
                raise ValueError('Podział zatwierdzanych przypadków pochodzi z bazowego zbioru detekcji.')
            freeze_cases(review, manifest, base.name, base.version, validation_recording=validation_recording)
        elif isinstance(base, EatingDataset) and not isinstance(base, ExportedEatingDataset):
            subset_cases(base, manifest, train=train, val=val, test=test, train_fraction=train_fraction, seed=seed)
            representation = {**base.options, 'train_ids': None, **representation}
        else:
            raise ValueError('Wskaż zamrożony zbiór przypadków lub zbiór detekcji i katalog review.')
        EatingDataset(manifest, **representation)
        with FileLock(path.parent.parent / '.protocols.lock'):
            if path.parent.exists():
                raise FileExistsError(path.parent)
            stage.rename(path.parent)
    result = EatingDataset(path, **representation)
    try:
        hf.sync_named_dataset(path.parent)
    except Exception as exc:
        warnings.warn(f'Zbiór zapisany lokalnie. Błąd synchronizacji HF: {exc}')
    return result


def list_datasets():
    datasets = [Dataset(items[-1]) for items in ds.dataset_catalog().values() if items]
    datasets += [EatingDataset(path) for path in _protocols().values()]
    datasets += [ExportedEatingDataset(p) for p in (settings.DATA / 'datasets').glob('**/manifest.json')]
    for path in (settings.DATA / 'datasets').glob('**/definition.json'):
        if (path.parent / 'source.json').is_file():
            continue
        definition = _read(path)
        if definition.get('prepare_splits') is not None:
            continue
        item = dict(definition['item'], name=path.parent.relative_to(settings.DATA / 'datasets').as_posix())
        datasets.append(Dataset(item, definition['task'], definition['split'], definition['train_images']))
    rows = []
    for dataset in datasets:
        stats = dataset.statistics()
        rows.append(dict(name=dataset.name, version=dataset.version, task=dataset.task,
                         **stats.loc['total', ['recordings', 'images', 'objects']],
                         **stats.images.drop('total').to_dict()))
    return display_table(pd.DataFrame(rows))


def _dataset_from(identity, *, prepared=None):
    if identity.get('historical_run'):
        run = ROOT / hf.relative_path(identity['historical_run'])
        return ds.historical_dataset(run, split=identity.get('split'), train_images=identity.get('train_images'))
    if identity.get('export_path'):
        value = hf.relative_path(identity['export_path'])
        path = settings.ROOT / value if value.startswith('data/datasets/') else ROOT / value
        if not (path.is_relative_to(ROOT / 'eating_classification/datasets') or path.is_relative_to(settings.DATA / 'datasets')):
            raise ValueError(path)
        if not path.exists() and identity.get('frozen'):
            from .eating import export_dataset
            manifest = hf.restore_case_manifest(settings.ROOT, dict(manifest=identity['frozen'],
                                                dataset_sha256=identity['frozen_sha256']), hf.BRANCH)
            export_dataset(None, path, identity['size'], frozen=manifest)
        dataset = ExportedEatingDataset(path / 'manifest.json', identity['variant'])
        if dataset.identity['dataset_sha256'] != identity['dataset_sha256']:
            raise ValueError('Niezgodny eksport klasyfikacji.')
        return dataset
    if identity.get('manifest'):
        path = (settings.ROOT / identity['manifest'] if identity['manifest'].startswith('data/datasets/')
                else ROOT / hf.frozen_manifest_path(identity['manifest']))
        if not path.exists():
            hf.restore_case_manifest(settings.ROOT, identity, hf.BRANCH, sources=prepared is None)
        if digest(path) != identity['dataset_sha256']:
            raise ValueError('Zmieniony manifest klasyfikacji.')
        frozen = json.loads(path.read_text(encoding='utf-8'))
        if prepared is None and any(not (settings.ROOT / row['source']).is_file() for row in frozen['cases']):
            hf.restore_case_manifest(settings.ROOT, identity, hf.BRANCH)
        if identity.get('sequence_manifest'):
            raise ValueError('Wejście sekwencyjne odtwarza sequence_comparison na podstawie sequence_manifest.')
        recipe = dict(identity['representation'])
        if recipe.pop('version') != 1:
            raise ValueError('Nieznana wersja reprezentacji.')
        dataset = EatingDataset(path, **recipe, train_ids=identity.get('train_ids'))
        if prepared is not None:
            dataset._input = (prepared, identity)
        if dataset.identity != identity:
            raise ValueError('Niezgodne wejście klasyfikatora.')
        return dataset
    name = identity.get('dataset_name')
    if not name:
        raise ValueError('W zapisie historycznym brakuje nazwy zbioru.')
    hf.download_missing_data(settings.DATA, ['metadata/datasets.json'], hf.BRANCH)
    try:
        item = ds.load_dataset(name, identity.get('dataset_version'))
    except ValueError:
        hf.download_named_dataset(name)
        item = ds.load_dataset(name, identity.get('dataset_version'))
    dataset = Dataset(item, identity.get('task'), identity.get('split'), identity.get('train_images'))
    return dataset


def _run(name, task, group=None):
    group = _result_group(group)
    key = hf.relative_path(name)
    if '/' in key:
        roots = {'training', 'runs', 'feeder_detection', 'eating_classification', 'experiments', 'learning_curves'}
        portable = key.count('/') == 1 and Path(key).name.startswith('portable-')
        if key.split('/')[0] not in roots and not portable:
            raise ValueError(key)
        path = ROOT / key
        if group is not None and task in TRAINING_FOLDERS:
            for kind, folder in TRAINING_FOLDERS.items():
                if path.is_relative_to(ROOT / folder) and kind != task:
                    raise ValueError(f'{key}: katalog nie odpowiada zadaniu datasetu ({task}).')
        if group is not None and _path_group(path) != group and Result(path).group != group:
            raise ValueError(f'{key}: ścieżka nie odpowiada grupie {group}.')
        return path
    folder = ROOT / TRAINING_FOLDERS.get(task, 'experiments')
    return folder / group / key if group is not None else folder / key


def _input_identity(path):
    path = Path(path)
    folder = path.parent.parent if path.is_file() else path
    identity = _read(folder / 'identity.json')
    if not identity and path.is_file() and (path.parent / 'experiment.yaml').is_file():
        snapshot = _read(path.parent / 'experiment.yaml')
        identity = dict(task=snapshot['class_name'], split=snapshot['recordings'],
                        dataset_name=snapshot['dataset_name'], dataset_version=snapshot['dataset_version'])
    return identity


def enable_checkpoints(model, name, every=5, *, dataset=None, group=None):
    """Zapisuj bezpośrednio w katalogu zadania/grupy i zachowaj śledzenie W&B."""
    group = _result_group(group)
    if type(every) is not int or every < 0:
        raise ValueError('every musi być nieujemną liczbą całkowitą.')
    original = model.train
    if hasattr(original, '__wrapped__'):
        raise ValueError('Model ma już skonfigurowany trening.')
    source = model.ckpt_path or model.overrides['model']

    @wraps(original)
    def train(*args, **kwargs):
        resume = kwargs.pop('resume', False)
        selected = dataset
        if selected is None:
            data_arg = kwargs.get('data') or model.overrides.get('data')
            if not data_arg or not (identity := _input_identity(data_arg)):
                raise ValueError('Podaj dataset lub przygotowane przez niego wejście w model.train(data=...).')
            selected = _dataset_from(identity)
        run = _run(name, selected.task, group)
        if run.resolve() != run or not run.is_relative_to(ROOT):
            raise ValueError(f'Nieprawidłowy katalog runu: {run}')
        data = prepare_dataset(selected)
        if 'save_dir' in kwargs and Path(kwargs.pop('save_dir')).resolve() != run:
            raise ValueError('save_dir musi odpowiadać nazwie runu.')
        if 'project' in kwargs and Path(kwargs.pop('project')).resolve() != run.parent:
            raise ValueError('project musi odpowiadać katalogowi runu.')
        if kwargs.pop('name', run.name) != run.name:
            raise ValueError('name musi odpowiadać nazwie runu.')
        kwargs.pop('exist_ok', None)
        if Path(kwargs.pop('data', data)).resolve() != data.resolve():
            raise ValueError('Dane model.train różnią się od zbioru checkpointów.')
        info = _read(run / 'model.yaml') if resume else {}
        mode = 'resume' if resume else 'new'
        if not resume and Path(source).parent.name == 'weights' and Path(source).is_file():
            mode = 'finetune'
        parameters = dict(info.get('parameters', {}), **kwargs)
        callbacks = {event: list(items) for event, items in model.callbacks.items()}
        tracking_group = info.get('group') if resume and info.get('group') is not None else group
        try:
            with training_session(run, info.get('model', source), mode, parameters, model=model, data=data,
                                  identity=selected.identity, group=tracking_group) as (_, options):
                if every:
                    hf.notebook_checkpoints(model, run, mode, every)
                checkpoint = _read(run / 'checkpoint_config.json')
                if not checkpoint:
                    checkpoint['group'] = group if group is not None else _path_group(run)
                write_json(run / 'checkpoint_config.json', dict(checkpoint, every=every))
                return original(*args, **options)
        finally:
            model.callbacks.clear()
            model.callbacks.update(callbacks)

    model.train = train
    return model


class Result:
    def __init__(self, path):
        self.path = Path(path)
        self.card = _read(self.path / 'result.json') or _read(self.path / 'experiment.json')
        self.config = _read(self.path / 'model.yaml')
        self.name = self.card.get('name') or self.path.name

    @property
    def identity(self):
        return self.card.get('data') or self.config.get('data') or detection_data(self.path)

    @property
    def group(self):
        if 'group' in self.card:
            return self.card['group']
        checkpoint = _read(self.path / 'checkpoint_config.json')
        if 'group' in checkpoint:
            return checkpoint['group']
        if self.card.get('parent'):
            return Result(ROOT / hf.relative_path(self.card['parent'])).group
        return _path_group(self.path) or self.config.get('group')

    @property
    def task(self):
        task = self.identity.get('task') or self.config.get('task')
        if task in TRAINING_FOLDERS:
            return task
        for task, folder in TRAINING_FOLDERS.items():
            if self.path.is_relative_to(ROOT / folder):
                return task
        return self.parameters().get('task')

    def parameters(self):
        return self.card.get('parameters') or self.config.get('parameters') or _read(self.path / 'args.yaml')

    def history(self):
        path = self.path / 'results.csv'
        return pd.read_csv(path, skipinitialspace=True) if path.is_file() else pd.DataFrame()

    def metrics(self):
        if self.card.get('metrics') is not None:
            return self.card['metrics']
        outcome = _read(self.path / 'outcome.json')
        if outcome.get('best/val'):
            return outcome['best/val']
        for filename in ('metrics.json', 'metrics.yaml'):
            values = _read(self.path / filename)
            if values:
                return values.get('metrics', values)
        for filename in ('model_comparison.csv', 'learning_curve.csv'):
            table = self.path / filename
            if table.is_file():
                return {'table': pd.read_csv(table).to_dict(orient='records')}
        history = self.history()
        return history.filter(regex='^metrics/').iloc[-1].to_dict() if not history.empty else {}

    def summary(self):
        args = self.parameters()
        kind = self.card.get('type') or ('training' if (self.path / 'weights').is_dir() else 'analysis')
        summary = dict(name=self.name, group=self.group, kind=kind, task=self.task,
                    model=self.config.get('model') or args.get('model') or self.card.get('model'),
                    dataset=self.identity.get('dataset_name'), epochs=len(self.history()) or args.get('epochs'),
                    imgsz=args.get('imgsz'), status=_read(self.path / 'outcome.json').get('status') or self.card.get('status'),
                    date=self.config.get('started_at') or self.card.get('date'), parameters=args)
        identity = self.identity
        split = self.card.get('split') or identity.get('evaluated_split')
        if split is None and kind == 'training':
            split = 'val'
        signature = identity.get('dataset_sha256')
        if isinstance(signature, dict):
            signature = signature.get(split)
        summary.update(path=self.path.relative_to(ROOT).as_posix(), split=split,
                       dataset_version=identity.get('dataset_version'),
                       data_signature=json.dumps(signature, sort_keys=True) if signature else None)
        for key, value in self.metrics().items():
            summary[key if key not in summary else 'metric/' + key] = value
        return summary

    def info(self):
        details = {**self.config, **self.card, **_read(self.path / 'outcome.json'), **self.summary(),
                   'parameters': self.parameters(), 'data': self.identity}
        return display_table(pd.Series(details, name=self.name).to_frame())

    def load_dataset(self):
        reference = _read(self.path / 'dataset_ref.json')
        if reference:
            folder = ds.restore_dataset_reference(reference)
            definition = _read(folder / 'definition.json')
            if definition:
                dataset = Dataset(definition['item'], definition['task'], definition['split'], definition['train_images'],
                                  prepare_splits=definition.get('prepare_splits'))
                dataset._storage_name = folder.relative_to(settings.DATA / 'datasets').as_posix()
                expected = self.config.get('data') or self.card.get('data')
                if expected:
                    dataset.identity = expected
                return dataset
            identity = _read(folder / 'identity.json')
            return _dataset_from(identity, prepared=folder)
        identity = self.identity
        snapshot_path = self.path / 'dataset/experiment.yaml'
        if not identity.get('dataset_name') and (snapshot_path.is_file() or (self.path / 'config.yaml').is_file()):
            return ds.historical_dataset(self.path)
        if snapshot_path.is_file():
            snapshot = _read(snapshot_path)
            identity = {**identity, 'split': snapshot['recordings']}
            if snapshot.get('subset'):
                identity['train_images'] = [Path(s).name for s in (snapshot_path.parent / 'train.txt').read_text().splitlines()]
        dataset = _dataset_from(identity)
        if snapshot_path.is_file():
            prepared = _read(dataset.create_yaml().parent / 'experiment.yaml')
            if prepared['samples_sha256'] != snapshot['samples_sha256']:
                raise ValueError('Niezgodny historyczny zbiór detekcji.')
        if identity.get('task') in ('pig', 'feeder') and identity.get('purpose') and not snapshot_path.is_file() and dataset.identity != identity:
            raise ValueError('Niezgodny skład zapisanego zbioru.')
        return dataset

    def check_split(self, dataset, split):
        ds.check_model_split(self.path, dataset.split[split], dataset._item['recording_metadata'], split)

    def load_model(self, checkpoint='best'):
        from ultralytics import YOLO
        if checkpoint not in ('best', 'last'):
            raise ValueError(checkpoint)
        path = self.path / 'weights' / (checkpoint + '.pt')
        if self.identity.get('sequence_manifest'):
            raise ValueError('Ten checkpoint PyTorch wczytuje architektura ResNet18 w sequence_comparison.ipynb.')
        if not path.is_file() and self.card.get('parent'):
            parent = load_result(self.card['parent'])
            expected = self.card.get('checkpoint_sha256')
            if checkpoint == 'best' and expected and digest(parent.path / 'weights/best.pt') != expected:
                raise ValueError('Zmieniły się wagi zapisane dla tej ewaluacji.')
            return parent.load_model(checkpoint)
        if not path.is_file():
            for record in self.card.get('models') or []:
                candidate = Path(record['path'])
                if candidate.name == path.name and candidate.is_file() and digest(candidate) == record['sha256']:
                    return Result(candidate.parent.parent).load_model(checkpoint)
            hf.download_results(self.path.relative_to(ROOT).as_posix())
        model = YOLO(str(path))
        if checkpoint == 'last':
            if _read(self.path / 'outcome.json').get('status') == 'completed' or model.ckpt.get('optimizer') is None or model.ckpt.get('epoch', -1) < 0:
                train = model.train

                def train_from_weights(*args, **kwargs):
                    if kwargs.get('resume'):
                        raise ValueError('Trening zakończony lub checkpoint nie zawiera stanu optymalizatora.')
                    return train(*args, **kwargs)

                model.train = train_from_weights
                return model
            dataset = self.load_dataset()
            enable_checkpoints(model, self.path.relative_to(ROOT).as_posix(),
                               _read(self.path / 'checkpoint_config.json').get('every', 5), dataset=dataset, group=self.group)
        return model

    def plot(self):
        from IPython.display import Image, Video, display
        history = self.history()
        columns = list(history.filter(regex=r'^(metrics/|train/.*loss|val/.*loss)'))
        if columns:
            import matplotlib.pyplot as plt
            history.plot(x='epoch', y=columns, subplots=True, figsize=(9, 2 * len(columns)))
            plt.tight_layout()
            plt.show()
        for path in sorted(self.path.iterdir()):
            if path.is_file() and path.suffix.lower() in {'.png', '.jpg', '.jpeg'}:
                display(Image(filename=str(path), width=700))
        for filename in ('table.csv', 'model_comparison.csv', 'learning_curve.csv'):
            table = self.path / filename
            if table.is_file():
                display_table(pd.read_csv(table))
        for path in (self.path / 'artifacts').glob('*'):
            if path.suffix.lower() in {'.png', '.jpg', '.jpeg'}:
                display(Image(filename=str(path), width=700))
            elif path.suffix.lower() in {'.mp4', '.webm'}:
                display(Video(str(path)))


def _local_results():
    paths = {p.parent for p in ROOT.glob('*/portable-*/model.yaml')}
    paths.update(p for p, kind in historical_results().items() if kind == 'training')
    for folder in ('training', 'feeder_detection/training', 'eating_classification/training', 'runs',
                   'experiments', 'learning_curves'):
        for marker in ('model.yaml', 'args.yaml', 'result.json'):
            for path in (ROOT / folder).rglob(marker):
                parts = path.relative_to(ROOT / folder).parts[:-1]
                if len(parts) > 1 and Result(path.parent).group == parts[0]:
                    parts = parts[1:]  # nazwa grupy nie jest filtrem artefaktów (np. previous)
                if not any(part == 'previous' or part.startswith('.') for part in parts):
                    paths.add(path.parent)
    for pattern in ('*.v*/result/experiment.json', '*/*.v*/result/experiment.json'):
        for card in (ROOT / 'experiments').glob(pattern):
            namespace = card.parent.parent.parent
            index = _read(namespace / 'index.json')
            name = _read(card).get('name')
            item = index.get(name)
            current = next((v['path'] for v in item['versions'] if v['version'] == item['current']), None) if item else None
            if current is None or card.parent == namespace / current:
                paths.add(card.parent)
    paths.update(experiment_path(n) for n in experiment_index())
    for index in (ROOT / 'experiments').glob('*/index.json'):
        paths.update(experiment_path(n, group=index.parent.name) for n in experiment_index(group=index.parent.name))

    def visible(path):
        base = next((ROOT / folder for folder in (*TRAINING_FOLDERS.values(), 'runs', 'experiments', 'learning_curves')
                     if path.is_relative_to(ROOT / folder)), ROOT)
        parts = path.relative_to(base).parts
        if len(parts) > 1 and Result(path).group == parts[0]:
            parts = parts[1:]
        return not any(part == 'previous' or part.startswith('.') for part in parts)

    return sorted(path for path in paths if visible(path))


def _selected_results(*, task=None, group=None):
    group = _result_group(group)
    if task is not None and task not in TRAINING_FOLDERS:
        raise ValueError('Wybierz task: pig, feeder lub eating.')
    results = [Result(path) for path in _local_results()]
    return [r for r in results if (task is None or r.task == task) and (group is None or r.group == group)]


def load_result(name, *, group=None, task=None):
    """Wczytaj jednoznaczną nazwę w grupie lub pełną ścieżkę względem results/."""
    group = _result_group(group)
    if task is not None and task not in TRAINING_FOLDERS:
        raise ValueError('Wybierz task: pig, feeder lub eating.')
    name = hf.relative_path(name)
    direct = ROOT / name
    if '/' in name and direct.resolve() == direct and any((direct / marker).is_file() for marker in ('model.yaml', 'args.yaml', 'result.json', 'experiment.json', 'model_comparison.csv', 'learning_curve.csv')):
        result = Result(direct)
        if (group is not None and result.group != group) or (task is not None and result.task != task):
            raise ValueError(f'{name}: wynik nie odpowiada wskazanej grupie lub zadaniu.')
        return result
    results = _selected_results(task=task, group=group)
    matches = [r.path for r in results if r.path.relative_to(ROOT).as_posix() == name or r.name == name]
    if not matches:
        key = hf.remote_result_key(name, group=group, task=task)
        revision = hf.training_status(key)['revision']
        hf.download_results(key, revision=revision)
        path = ROOT / key
        if key.startswith('eating_classification/training/') and len(Path(key).parts) == 4:
            hf.download_classifier_info(key, ROOT, revision)
        if (path / 'weights/last.pt').is_file():
            checksum = digest(path / 'weights/last.pt')
            write_json(path / '.restored.json', dict(checkpoint_sha256=checksum))
            write_json(path / '.hf_checkpoint.json', dict(revision=revision))
        matches = [path]
    if len(matches) != 1:
        choices = ', '.join(p.relative_to(ROOT).as_posix() for p in matches)
        raise ValueError(f'Niejednoznaczna nazwa {name}: {choices}. Podaj task, group lub ścieżkę względem results/.')
    return Result(matches[0])


def list_results(*, task=None, group=None):
    """Pokaż lokalne wyniki z grupą, parametrami i metrykami; bez filtrów pokaż wszystkie."""
    rows = [r.summary() for r in _selected_results(task=task, group=group)]
    frame = pd.DataFrame(rows) if rows else pd.DataFrame(columns=[
        'name', 'group', 'kind', 'task', 'model', 'dataset', 'epochs', 'imgsz', 'parameters', 'path'])
    with pd.option_context('display.max_columns', None, 'display.max_colwidth', None):
        return display_table(frame)


def compare_results(names=None, *, task=None, group=None):
    """Porównaj nazwy/wzorce albo całą grupę głównych wyników (bez ocen potomnych)."""
    patterns = [] if names is None else [names] if isinstance(names, str) else list(names)
    local = _selected_results(task=task, group=group)
    results = {r.path: r for r in local if not r.card.get('parent')} if names is None else {}
    for pattern in patterns:
        matches = [r for r in local if fnmatchcase(r.name, pattern) or fnmatchcase(r.path.relative_to(ROOT).as_posix(), pattern)]
        if len(matches) > 1 and not any(ch in pattern for ch in '*?['):
            matches = [load_result(pattern, task=task, group=group)]
        if not matches:
            if any(ch in pattern for ch in '*?['):
                raise ValueError(f'Brak lokalnych wyników pasujących do {pattern}.')
            matches = [load_result(pattern, task=task, group=group)]
        results.update({r.path: r for r in matches})
    signatures = {(r.identity.get('task'), r.identity.get('dataset_name'), r.identity.get('dataset_version'),
                   r.card.get('split') or r.identity.get('evaluated_split'), json.dumps(r.identity.get('dataset_sha256'), sort_keys=True))
                  for r in results.values()}
    classes = {json.dumps(r.identity.get('classes'), sort_keys=True) for r in results.values()}
    training_cases = {tuple(r.identity.get('train_ids', [])) for r in results.values()}
    if len(signatures) > 1 or len(classes) > 1 or len(training_cases) > 1 or any(s[-1] == 'null' for s in signatures):
        warnings.warn('Różne lub nieznane zbiory, zadania lub części zbioru. Wyniki nie są bezpośrednio porównywalne.')
    rows = []
    histories = {}
    for result in results.values():
        rows.append(dict(result.parameters(), **result.summary()))
        history = result.history()
        if not history.empty:
            histories[result.path.relative_to(ROOT).as_posix()] = history
    frame = pd.DataFrame(rows)
    if histories:
        history = pd.concat(histories, names=['result', 'row']).droplevel('row')
        display_table(history)
        frame.attrs['history'] = history.to_dict(orient='split')
    return display_table(frame)


def show_results(result):
    from IPython.display import display
    from PIL import Image
    if isinstance(result, Result):
        result.info()
        result.plot()
    elif hasattr(result, 'results_dict'):
        display_table(pd.DataFrame([result.results_dict]))
        if getattr(result, 'save_dir', None):
            folder = Path(result.save_dir)
            if folder.is_dir():
                Result(folder).plot()
    elif hasattr(result, 'plot') and hasattr(result, 'orig_img'):
        display(Image.fromarray(result.plot()[..., ::-1]))
    elif isinstance(result, (tuple, list)):
        for prediction in islice(result, 5):
            display(Image.fromarray(prediction.plot()[..., ::-1]))
    else:
        display(result)


def save_result(name, *, model=None, dataset=None, metrics=None, predictions=None, table=None,
                files=(), parameters=None, split=None, parent=None, kind=None, metadata=None, stage=None, overwrite=False,
                group=None, **card_options):
    """Zapisz natywny trening albo niezależny wynik analizy i opublikuj jego pliki."""
    group = _result_group(group)
    if stage is not None:
        path = save_experiment(stage, mode='overwrite' if overwrite else 'create', name=name, kind=kind or 'analysis',
                               parameters=parameters, metrics=metrics, group=group, **card_options)
        try:
            hf.upload_results(path, path.relative_to(ROOT).as_posix(), dry_run=False, overwrite=overwrite)
        except FileExistsError:
            raise
        except Exception as exc:
            warnings.warn(f'Wynik zapisany w {path}. Błąd synchronizacji HF: {exc}')
        return Result(path)
    if card_options:
        raise TypeError(f'Nieznane opcje: {sorted(card_options)}')
    identity = dataset.identity if dataset is not None else {}
    trainer = getattr(model, 'trainer', None)
    if table is not None or files:
        kind = kind or ('evaluation' if metrics is not None else 'analysis')
    kind = kind or ('prediction' if predictions is not None else 'evaluation' if metrics is not None else
                    'training' if trainer is not None else 'analysis')
    source = Path(trainer.save_dir).resolve() if trainer is not None and kind == 'training' else None
    if kind == 'training' and source is None:
        raise ValueError('Zapis treningu wymaga modelu po model.train().')
    if source and not identity:
        data_path = Path(trainer.args.data)
        identity = _read(source / 'model.yaml').get('data') or _input_identity(data_path)
    if parent is None and model is not None and not source:
        weights = Path(getattr(model, 'ckpt_path', '') or '')
        if weights.parent.name == 'weights' and weights.resolve().is_relative_to(ROOT):
            parent = Result(weights.resolve().parent.parent)
        elif trainer is not None and Path(trainer.save_dir).resolve().is_relative_to(ROOT):
            parent = Result(Path(trainer.save_dir).resolve())
    if parent is not None:
        parent = load_result(parent, group=group) if isinstance(parent, str) else parent
        if group is not None and parent.group != group:
            raise ValueError('Grupa ewaluacji musi odpowiadać grupie jej eksperymentu.')
        group = parent.group
        if '/' in hf.relative_path(name):
            raise ValueError('Nazwa ewaluacji nie może zawierać ścieżki.')
        run = parent.path / 'evaluations' / name
    else:
        task = identity.get('task') or ('eating' if getattr(model, 'task', None) == 'classify' else 'pig')
        if source and source.is_relative_to(ROOT) and name == source.name and group is None and _path_group(source) is not None:
            run = source  # trening już zapisuje w grupie: uzupełnij jego kartę bez kopiowania
        else:
            run = _run(name, task if kind == 'training' else None, group)
    if run.resolve() != run or not run.is_relative_to(ROOT):
        raise ValueError(f'Nieprawidłowy katalog wyniku: {run}')
    if source and source != run and group is not None:
        raise ValueError('Trening grupy musi zapisywać bezpośrednio w jej katalogu. '
                         'Użyj enable_checkpoints(..., group=...) przed model.train().')
    if group is None:
        group = Result(run).group
    key = run.relative_to(ROOT).as_posix()
    args = parameters or {}
    values = metrics.results_dict if hasattr(metrics, 'results_dict') else metrics
    if source and dataset is not None:
        expected = prepare_dataset(dataset)
        if Path(trainer.args.data).resolve() != expected.resolve():
            raise ValueError('Zbiór różni się od danych treningowych modelu.')
    if dataset is not None:
        data_path = prepare_dataset(dataset)
        data_folder = data_path if data_path.is_dir() else data_path.parent.parent
        reference = ds.dataset_reference_file(data_folder)
    else:
        reference = None
    native = source == run
    exists = (run / 'result.json').is_file() or (run.exists() and not native)
    if exists and not overwrite:
        raise FileExistsError(f'{name}: wynik już istnieje. Użyj overwrite=True, aby świadomie nadpisać wynik lokalnie i na Hugging Face.')
    if native and _read(run / 'model.yaml').get('data', identity) != identity:
        raise ValueError('Niezgodne dane treningu.')
    run.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=run.parent) as tmp:
        stage = Path(tmp) / 'result'
        stage.mkdir()
        if source and not native:
            for path in source.iterdir():
                if path.is_file() and (hf.is_result(path.name) or path.suffix in {'.png', '.jpg'}):
                    shutil.copy2(path, stage / path.name)
            shutil.copytree(source / 'weights', stage / 'weights', ignore=shutil.ignore_patterns('epoch*.pt'))
        if table is not None:
            table.to_csv(stage / 'table.csv', index=False)
        if predictions is not None:
            payload = []
            stream = [predictions] if hasattr(predictions, 'orig_img') else predictions
            for index, prediction in enumerate(stream):
                prediction.save(filename=str(stage / f'prediction_{index:05}.jpg'))
                payload.append(dict(source=Path(prediction.path).name, objects=prediction.summary()))
            write_json(stage / 'predictions.json', payload)
        attachments = [files] if isinstance(files, (str, Path)) else list(files)
        artifact_hashes = {}
        if hasattr(metrics, 'save_dir') and metrics.save_dir:
            attachments += [p for p in Path(metrics.save_dir).glob('*') if p.is_file()
                            and p.suffix.lower() in {'.png', '.jpg', '.csv', '.json'} and p not in attachments]
        for path in attachments:
            path = Path(path)
            target = stage / 'artifacts' / path.name
            if target.exists() or path.is_symlink() or not path.is_file():
                raise ValueError(path)
            target.parent.mkdir(exist_ok=True)
            shutil.copy2(path, target)
            artifact_hashes[target.relative_to(stage).as_posix()] = digest(target)
        elapsed = None
        if source:
            elapsed = _read(source / 'outcome.json').get('training_seconds')
            if elapsed is None and (source / 'results.csv').is_file():
                history = pd.read_csv(source / 'results.csv', skipinitialspace=True)
                if 'time' in history and not history.empty:
                    elapsed = float(history.iloc[-1]['time'])
            args = parameters or _read(source / 'args.yaml')
            measured = getattr(model, 'metrics', None)
            if values is None and hasattr(measured, 'results_dict'):
                values = measured.results_dict
        card = dict(name=Path(name).name, group=group, type=kind, status='completed', date=datetime.now(timezone.utc).isoformat(),
                    data=identity, split=split, metrics=values, parameters=args, metadata=metadata, artifacts=artifact_hashes,
                    model=str(getattr(model, 'ckpt_path', '') or args.get('model', '')) or None,
                    device=str(trainer.device) if trainer is not None else args.get('device'),
                    training_seconds=elapsed,
                    parent=parent.path.relative_to(ROOT).as_posix() if parent else None,
                    checkpoint_sha256=digest(parent.path / 'weights/best.pt') if parent and (parent.path / 'weights/best.pt').is_file() else None)
        write_json(stage / 'result.json', card)
        if reference:
            write_json(stage / 'dataset_ref.json', reference)
        if native and (attachments or table is not None or predictions is not None):
            raise ValueError('Zapisz dodatkowe artefakty jako osobny wynik.')
        if native:
            write_json(run / 'result.json', card)
            if reference:
                write_json(run / 'dataset_ref.json', reference)
        else:
            if run.exists():
                backup = run.with_name('.' + run.name + '.previous.' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f'))
                run.rename(backup)
                try:
                    stage.rename(run)
                except BaseException:
                    backup.rename(run)
                    raise
            else:
                stage.rename(run)
    try:
        receipt = _read(run / '.hf_checkpoint.json')
        if overwrite:
            hf.upload_results(run, key, dry_run=False, overwrite=True)
        elif source and receipt.get('status') != 'completed' and all((run / 'weights' / n).is_file() for n in ('best.pt', 'last.pt')):
            revision = receipt.get('revision')
            if revision is None:
                status = hf.training_status(key)
                if status['status'] != 'new':
                    raise FileExistsError(f'Zajęta nazwa treningu HF: {key}')
                revision = status['revision']
            hf.upload_checkpoint(run, key, completed=True, dry_run=False, previous_revision=revision)
        else:
            hf.upload_results(run, key, dry_run=False)
    except FileExistsError:
        raise
    except Exception as exc:
        warnings.warn(f'Wynik zapisany w {run}. Błąd synchronizacji HF: {exc}')
    return Result(run)


def _root(group=None):
    root = settings.ROOT / 'results/experiments'
    group = _result_group(group)
    if group is not None:
        root /= group
    if root.resolve() != root or any((root / name).is_symlink() for name in ('index.json', '.lock')):
        raise ValueError(f'Niedozwolone dowiązanie w rejestrze: {root}')
    return root


def experiment_index(*, group=None):
    path = _root(group) / 'index.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


@contextmanager
def _edit_index(group=None):
    root = _root(group)
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / '.lock'):
        yield experiment_index(group=group)


def _write_index(index, group=None):
    write_json(_root(group) / 'index.json', index)


def _ask(question):
    try:
        return input(question).strip()
    except (EOFError, OSError) as exc:
        raise RuntimeError('Zapis wymaga odpowiedzi użytkownika. Uruchom komórkę interaktywnie.') from exc
    except Exception as exc:
        if type(exc).__name__ != 'StdinNotImplementedError':
            raise
        raise RuntimeError('Ten notebook nie obsługuje pytań. Przerwano zapis.') from exc


def _version_path(item, version=None, *, group=None):
    number = item['current'] if version is None else version
    entry = next((v for v in item['versions'] if v['version'] == number), None)
    if entry is None:
        raise ValueError(f'Nieznana wersja eksperymentu: {number}')
    path = _root(group) / entry['path']
    if path.resolve() != path or not path.is_relative_to(_root(group)) or '..' in path.parts:
        raise ValueError('Nieprawidłowa ścieżka wersji w indeksie.')
    return path


def experiment_path(name, version=None, *, group=None):
    return _version_path(experiment_index(group=group)[name], version, group=group)


def _group(path):
    if path.name in ('metrics.csv', 'metrics.json', 'metrics.yaml', 'validation.json', 'contact_validation.json', 'test.json', 'metryki.csv', 'podsumowanie.csv'):
        return 'metrics'
    if path.suffix.lower() in ('.csv', '.json', '.txt'):
        return 'tables'
    if path.suffix.lower() in ('.png', '.jpg', '.jpeg', '.svg', '.webp'):
        return 'images'
    if path.suffix.lower() == '.mp4':
        return 'video'
    return None


def save_experiment(stage, *, mode, name, keep, kind, notebook, note='', models=(),
                    feeder_source=None, data=None, parameters=None, metrics=None, references=(), historical=False, original_date=None,
                    group=None):
    """Kopiuj wybrane pliki z katalogu roboczego dopiero po decyzji o zapisie."""
    if mode not in ('none', 'ask', 'save', 'create', 'overwrite'):
        raise ValueError('SAVE_MODE musi mieć wartość ask, save lub none.')
    if mode == 'none' or (mode == 'ask' and _ask('Zachować ten wynik? [tak/N] ').lower() != 'tak'):
        return None
    stage = Path(stage).resolve(strict=True)
    if mode == 'ask':
        name = _ask(f'Nazwa eksperymentu [{name or ""}]: ') or name
        available = {_group(path) for path in stage.rglob('*') if path.is_file()} - {None}
        if metrics is not None:
            available.add('metrics')
        keep = [group for group in keep if group in available]
        groups = _ask(f'Dostępne grupy: {", ".join(sorted(available))}. Domyślnie: {", ".join(keep)}. '
                      'Enter zachowuje wybór, minus zapisuje samą kartę: ')
        if groups:
            keep = [] if groups == '-' else groups.replace(',', ' ').split()
            if set(keep) - available:
                raise ValueError('Wybrana grupa jest niedostępna dla tego wyniku.')
    if isinstance(keep, str) or set(keep) - {'metrics', 'tables', 'images', 'video'}:
        raise ValueError('Wybierz grupy metrics, tables, images lub video.')
    if not name:
        name = _ask('Nazwa eksperymentu: ')
    group = _result_group(group)
    with _edit_index(group) as index:
        while True:
            if not re.fullmatch(r'[\w-][\w. -]{0,99}', name) or name.endswith(('.', ' ')):
                raise ValueError('Podaj nazwę do 100 znaków, bez ścieżki.')
            previous = index.get(name)
            if previous is None:
                break
            if mode == 'create':
                raise FileExistsError(f'{name}: wynik już istnieje. Użyj overwrite=True, aby świadomie nadpisać wynik lokalnie i na Hugging Face.')
            if mode == 'overwrite':
                old = _version_path(previous, group=group)
                break
            print(f'Eksperyment o nazwie {name} już istnieje. Co chcesz zrobić?')
            action = _ask('1. Podaj inną nazwę  2. Zastąp wcześniejszy wynik  3. Anuluj zapis [3]: ')
            if action == '1':
                name = _ask('Nowa nazwa: ')
                continue
            if action != '2':
                return None
            old = _version_path(previous, group=group)
            print(f'Zastępujesz aktywną wersję {previous["current"]} w {old}')
            print('\n'.join(str(p.relative_to(old)) for p in sorted(old.rglob('*')) if p.is_file()))
            if _ask(f'Aby potwierdzić zastąpienie, wpisz dokładnie „{name}”: ') != name:
                return None
            break

        root = _root(group)
        version = len(previous['versions']) + 1 if previous else 1
        revision = root / f'{name}.v{version}.{uuid4().hex[:12]}'
        date = datetime.now(timezone.utc).isoformat(timespec='seconds')
        with TemporaryDirectory(dir=root) as tmp:
            package = Path(tmp) / 'version'
            result = package / 'result'
            result.mkdir(parents=True)
            files = {}
            for path in sorted(stage.rglob('*')):
                artifact_group = _group(path)
                if not path.is_file() or artifact_group not in keep:
                    continue
                relative = path.relative_to(stage)
                if path.resolve() != path or relative == Path('experiment.json'):
                    raise ValueError(f'Niedozwolony plik wyniku: {path}')
                target = result / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
                files[str(relative)] = artifact_group
            commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=settings.ROOT,
                                    capture_output=True, text=True).stdout.strip() or None
            model_info = [{'path': str(p), 'sha256': digest(p) if Path(p).is_file() else None}
                          for p in models if p is not None]
            card = dict(name=name, group=group, version=version, date=original_date if historical else date, registered_at=date, type=kind, notebook=notebook,
                        git_commit=None if historical else commit, historical=historical, models=model_info or None, feeder_source=feeder_source,
                        data=data, parameters=parameters, metrics=metrics if 'metrics' in keep else None,
                        files=files, references=list(map(str, references)), note=note)
            write_json(result / 'experiment.json', card)
            if previous:
                shutil.copytree(old, package / 'previous')
            package.rename(revision)
        item = index.setdefault(name, dict(versions=[], notes=[]))
        item['current'] = version
        item['versions'].append(dict(version=version, date=date, path=str((revision / 'result').relative_to(root))))
        try:
            if group is None:
                _write_index(index)
            else:
                _write_index(index, group)
        except OSError:
            shutil.rmtree(revision)  # własna nowa paczka, jeszcze niewidoczna w indeksie
            raise
    print(f'Zapisano {name}, wersja {version}: {revision / "result"}')
    return revision / 'result'


def add_note(name, text, version=None, *, group=None):
    if not text.strip():
        raise ValueError('Wpisz treść notatki.')
    with _edit_index(group) as index:
        item = index[name]
        number = item['current'] if version is None else version
        if number not in [v['version'] for v in item['versions']]:
            raise ValueError('Nieznana wersja.')
        item['notes'].append(dict(version=number, date=datetime.now(timezone.utc).isoformat(), text=text))
        if group is None:
            _write_index(index)
        else:
            _write_index(index, group)


def restore_version(name, version, *, confirmed=False, group=None):
    with _edit_index(group) as index:
        item = index[name]
        card = _version_path(item, version, group=group) / 'experiment.json'
        if not card.is_file():
            raise FileNotFoundError(card)
        if confirmed or _ask(f'Uaktywnić {name} v{version} zamiast v{item["current"]}? [tak/N] ').lower() == 'tak':
            item['current'] = version
            if group is None:
                _write_index(index)
            else:
                _write_index(index, group)


def detection_data(run, part=None):
    """Tożsamość zbioru ze snapshotu użytego podczas treningu."""
    from .datasets import detection_folder
    folder = detection_folder(run)
    path = folder / 'experiment.yaml'
    reference = {}
    if path.is_file():
        snapshot = yaml.safe_load(path.read_text(encoding='utf-8'))
        split = snapshot['recordings']
        reference = {key: snapshot[key] for key in ('dataset_name', 'dataset_version') if key in snapshot}
        signatures = snapshot.get('samples_sha256', {})
        task = snapshot.get('class_name', 'pig')
    elif (run / 'config.yaml').is_file():
        split = yaml.safe_load((run / 'config.yaml').read_text(encoding='utf-8'))['split']
        signatures = {}
        task = 'pig'
    else:
        return dict(evaluated_split=part)
    counts = {}
    for key in split:
        listing = folder / f'{key}.txt'
        if listing.is_file():
            counts[key] = len(listing.read_text(encoding='utf-8').splitlines())
        else:
            counts[key] = len(list((folder / 'images' / key).glob('*.jpg')))
    metadata = snapshot.get('recording_metadata', {}) if path.is_file() else {}
    ids = [ident for group in split.values() for ident in group]
    recordings = ({i: {'pen': metadata[i].get('pen')} for i in ids}
                  if all(i in metadata for i in ids) else recording_data(ids))
    return dict(**reference, task=task, split=split, recordings=recordings,
                counts=counts, evaluated_split=part,
                dataset_sha256=signatures.get(part) if part else signatures or None)


def recording_data(ids, photos=()):
    from .recordings import read_registry
    ids = set(ids)
    for photo in photos:
        if photo and Path(photo).resolve().parent.parent == (settings.DATA / 'frames').resolve():
            ids.add(Path(photo).resolve().parent.name)
    if not ids:
        return {}
    try:
        registry = read_registry()
    except FileNotFoundError:
        registry = {}
    return {ident: {'pen': registry.get(ident, {}).get('pen')} for ident in sorted(ids)}


def save_training_card(run, *, mode, name, keep, notebook, note='', data=None, feeder_source=None):
    """Checkpointy i historia epok pozostają w katalogu treningu."""
    from .training import last_metrics

    if mode == 'none':
        return None
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        history = run / 'results.csv'
        if mode == 'ask' or 'tables' in keep:
            shutil.copyfile(history, stage / history.name)
        if mode == 'ask' or 'images' in keep:
            import pandas as pd
            import matplotlib.pyplot as plt
            epochs = pd.read_csv(history, skipinitialspace=True)
            epochs.columns = epochs.columns.str.strip()
            losses = [c for c in epochs if c.endswith('loss')]
            if losses:
                axis = epochs.plot(x='epoch', y=losses, xlabel='Epoka', ylabel='Strata')
                axis.figure.savefig(stage / 'loss.png', bbox_inches='tight')
                plt.close(axis.figure)
        args = yaml.safe_load((run / 'args.yaml').read_text(encoding='utf-8'))
        models = sorted((run / 'weights').glob('*.pt'))
        source = run / 'model.yaml'
        if source.is_file():
            args['initial_model'] = yaml.safe_load(source.read_text(encoding='utf-8'))
        if data is None:
            data = detection_data(run, 'val')
        return save_experiment(stage, mode=mode, name=name, keep=keep, notebook=notebook,
                               kind='training', note=note, data=data, models=models,
                               feeder_source=feeder_source, parameters=args,
                               references=[run, history, *models],
                               metrics={'last_epoch': last_metrics(run)})


def historical_results():
    """Odkrywanie tylko do odczytu, wyłącznie w znanych katalogach wyników."""
    root = settings.ROOT / 'results'
    patterns = {
        'training': ['runs/*/*/results.csv', 'eating_classification/epoch_experiments/*/results.csv',
                     'eating_classification/*_comparison/*/*/results.csv',
                     'eating_classification/sequence_comparison/*/resnet18/*/*/results.csv',
                     'eating_classification/learning_curves/*/*/results.csv', 'learning_curves/*/*/run_*/results.csv', 'training/*/results.csv', 'feeder_detection/training/*/results.csv',
                     'eating_classification/training/*/*/results.csv'],
        'evaluation': ['training/*/*/metrics.yaml', 'training/*/*/metryki.csv', 'feeder_detection/training/*/*/metrics.yaml',
                       'pig_feeder_contact/evaluation/*/metrics.json', 'eating_classification/evaluation/*/validation.json'],
        'tracking': ['tracking/*.mp4'],
        'prediction': ['training/*/video*/*.mp4', 'predictions/*.mp4', 'feeder_detection/predictions/*/detections.json',
                       'xai/*/measurements.json'],
        'contact': ['pig_feeder_contact/predictions/*/contacts.json'],
        'eating': ['eating_classification/predictions/*/predictions.json'],
    }
    return {(p if p.suffix == '.mp4' else p.parent): kind for kind, globs in patterns.items()
            for pattern in globs for p in sorted(root.glob(pattern))}


def import_historical(path, name, *, keep=('metrics',), note=''):
    """Karta wskazuje oryginał. Kopiujemy tylko jawnie wybrane artefakty."""
    path = Path(path)
    kind = historical_results()[path]
    models, data, parameters, metrics, feeder_source = [], None, None, None, None
    original_date = None
    files = [path] if path.is_file() else sorted(p for p in path.iterdir() if p.is_file())
    if kind == 'training':
        from .training import last_metrics
        models = sorted((path / 'weights').glob('*.pt'))
        metrics = {'last_epoch': last_metrics(path)}
        if (path / 'args.yaml').is_file():
            parameters = yaml.safe_load((path / 'args.yaml').read_text(encoding='utf-8'))
        if (path / 'dataset').is_dir():
            data = detection_data(path, 'val')
    elif (path / 'metrics.yaml').is_file():
        report = yaml.safe_load((path / 'metrics.yaml').read_text(encoding='utf-8'))
        metrics = report.get('metrics')
        checkpoint = report.get('checkpoint')
        if checkpoint:
            models = [path.parent / 'weights' / checkpoint]
        part = re.match(r'(?:ocena_)?(val|test)(?:_|$)', path.name)
        if part and (path.parent / 'dataset').is_dir():
            data = detection_data(path.parent, part[1])
    elif (path / 'metrics.json').is_file():
        report = json.loads((path / 'metrics.json').read_text(encoding='utf-8'))
        metrics = report.get('metrics')
    elif (path / 'metryki.csv').is_file():
        with (path / 'metryki.csv').open(encoding='utf-8-sig', newline='') as stream:
            metrics = {row['Metryka']: float(row['Wynik']) for row in csv.DictReader(stream)}
    elif (path / 'test.json').is_file():
        report = json.loads((path / 'test.json').read_text(encoding='utf-8'))
        metrics = {v: row['selected'] for v, row in report['variants'].items()}
    if (path / 'summary.json').is_file():
        summary = json.loads((path / 'summary.json').read_text(encoding='utf-8'))
        original_date = summary.get('started_at')
    if (path / 'parameters.json').is_file():
        parameters = json.loads((path / 'parameters.json').read_text(encoding='utf-8'))
        feeder_source = parameters.get('feeder_source', 'model') if kind == 'contact' else None
        models = [parameters.get(k) for k in ('pig_model', 'feeder_model')]
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for file in files:
            if file.name != 'experiment.json' and _group(file) in keep:
                shutil.copyfile(file, stage / file.name)
        return save_experiment(stage, mode='create', name=name, keep=keep, kind=kind,
                               notebook=None, note=note, references=[path], models=models,
                               parameters=parameters, metrics=metrics, data=data, feeder_source=feeder_source,
                               historical=True, original_date=original_date)


def comparison(names):
    """Porównaj metryki tej samej operacji na tych samych zweryfikowanych próbkach."""
    rows = {}
    keys = []
    for name in names:
        card = json.loads((experiment_path(name) / 'experiment.json').read_text(encoding='utf-8'))
        data = card['data'] or {}
        if card['type'] in ('training', 'evaluation') or data.get('dataset_sha256'):
            signature = data.get('dataset_sha256')
            if not signature or not card['metrics']:
                raise ValueError(f'{name}: brak metryk lub tożsamości ocenianego zbioru.')
            keys.append((card['type'], data.get('task') or card['notebook'], data.get('evaluated_split'),
                         signature, data.get('review_sha256')))
            rows[name] = card['metrics']
        else:
            if not data or not card['notebook']:
                raise ValueError(f'{name}: brak danych źródłowych do porównania.')
            inputs = dict(data)
            if 'photos' in inputs:
                inputs['photos'] = [photo['photo'] for photo in inputs['photos']]
            params = card['parameters'] or {}
            keys.append((card['type'], card['notebook'], inputs, params.get('start'), params.get('duration')))
            rows[name] = dict(parameters=params, models=card['models'], feeder_source=card['feeder_source'],
                              files=list(card['files']), metrics=card['metrics'])
    if len(rows) < 2 or any(key != keys[0] for key in keys):
        raise ValueError('Wybierz co najmniej dwa zgodne wyniki dla tego samego zbioru i zadania.')
    return rows


def dataset_experiments(dataset_name, dataset_version=None):
    """Wyniki wszystkich zapisanych wersji eksperymentów dla danego zbioru."""
    rows = []
    for name, item in experiment_index().items():
        for revision in item['versions']:
            folder = _version_path(item, revision['version'])
            card = json.loads((folder / 'experiment.json').read_text(encoding='utf-8'))
            data = card.get('data') or {}
            if data.get('dataset_name') != dataset_name:
                continue
            if dataset_version is not None and data.get('dataset_version') != dataset_version:
                continue
            rows.append({'Eksperyment': name, 'Wersja wyniku': card['version'],
                         'Wersja zbioru': data.get('dataset_version'), 'Typ': card['type'],
                         'Część': data.get('evaluated_split'), 'Data': card['date'],
                         'Model': ', '.join(Path(m['path']).parent.parent.name for m in card.get('models') or []),
                         'Wynik': str(folder), **{k: v for k, v in (card.get('metrics') or {}).items()
                                                if isinstance(v, (int, float))}})
    for folder, kind in historical_results().items():
        if kind != 'training' or not (folder / 'model.yaml').is_file():
            continue
        model = yaml.safe_load((folder / 'model.yaml').read_text(encoding='utf-8'))
        data = model.get('data') or {}
        if data.get('dataset_name') != dataset_name or dataset_version not in (None, data.get('dataset_version')):
            continue
        outcome_path = folder / 'outcome.json'
        outcome = json.loads(outcome_path.read_text(encoding='utf-8')) if outcome_path.exists() else {}
        scores = outcome.get('best/val', {})
        labels = {'metrics/precision(B)': 'Precision', 'metrics/recall(B)': 'Recall',
                  'metrics/mAP50(B)': 'mAP50', 'metrics/mAP50-95(B)': 'mAP50–95'}
        rows.append({'Eksperyment': folder.name, 'Wersja zbioru': data.get('dataset_version'),
                     'Typ': model['task'], 'Część': 'val', 'Data': model['started_at'],
                     'Model': model['model'], 'Wynik': str(folder), 'Status': outcome.get('status'),
                     **{labels.get(k, k): v for k, v in scores.items()}})
    return rows


def run_path(group, name, source, parameters, identity, *, legacy_groups=()):
    """Stabilny adres w grupie zadania; istniejące warianty runs/ pozostają na miejscu."""
    import hashlib

    group = _result_group(group)
    if not re.fullmatch(r'[\w.-]+', name) or name in ('.', '..'):
        raise ValueError(f'Nieprawidłowa nazwa wariantu: {name}')
    source_path = Path(source)
    source_name = source_path.relative_to(settings.ROOT).as_posix() if source_path.is_relative_to(settings.ROOT) else str(source)
    explicit_weights = source_path.is_absolute() or source_path.parent != Path('.')
    config = dict(source=source_name, parameters={k: v for k, v in parameters.items() if k != 'device'},
                  data=identity, weights=digest(source_path) if explicit_weights and source_path.is_file() else None)
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:20]
    run = _run(f'{name}-{key}', identity['task'], group)
    if group is not None:
        candidates = [run, *(ROOT / 'runs' / _result_group(g) / run.name for g in (group, *legacy_groups))]
        if name.startswith('portable-'):
            candidates.append(ROOT / group / run.name)
        existing = sorted({path for path in candidates if path.is_dir()})
        if len(existing) > 1:
            raise ValueError(f'Niejednoznaczny wariant: {existing}. Wskaż konkretny wynik przez load_result().')
        if existing:
            run = existing[0]
    if not explicit_weights and source_path.is_file() and (run / 'model.yaml').exists():
        original = yaml.safe_load((run / 'model.yaml').read_text(encoding='utf-8'))
        if original.get('source_sha256') and digest(source_path) != original['source_sha256']:
            raise ValueError('Plik startowy zmienił się. Podaj pełną ścieżkę, aby utworzyć nowy wariant.')
    return run


def compare_evaluations(paths):
    """Czytaj samodzielne oceny także z historycznych katalogów treningów."""
    import warnings

    reports = {str(path): json.loads(Path(path).read_text(encoding='utf-8')) for path in paths}
    protocols = {(r['name'], r.get('dataset_sha256'), json.dumps(r.get('parameters'), sort_keys=True))
                 for r in reports.values()}
    if len(protocols) > 1 or any(not r.get('dataset_sha256') or 'parameters' not in r for r in reports.values()):
        warnings.warn('Różne zbiory, podziały, parametry predykcji lub niepełne pochodzenie ocen.')
    return {path: r['metrics'] for path, r in reports.items()}


def annotation_classifiers():
    """Gotowe klasyfikatory YOLO ze znaną reprezentacją pojedynczego obrazu."""
    models = []
    for run, kind in historical_results().items():
        if kind != 'training' or not (run / 'model.yaml').is_file() or not (run / 'weights/best.pt').is_file():
            continue
        info = yaml.safe_load((run / 'model.yaml').read_text(encoding='utf-8'))
        data = info.get('data') or {}
        if data.get('task') != 'eating' or '-cls' not in str(info.get('model', '')):
            continue
        outcome_file = run / 'outcome.json'
        if not outcome_file.is_file() or json.loads(outcome_file.read_text())['status'] != 'completed':
            continue
        representation = data.get('representation')
        if representation is None:
            manifest_file = run.parent / 'manifest.json'
            if not manifest_file.is_file():
                continue
            manifest = json.loads(manifest_file.read_text(encoding='utf-8'))
            variant = data.get('variant')
            if data.get('resolution'):
                variant = 'pig_only' if manifest['margin'] == 0 else f"margin_{manifest['margin']}"
            if not variant or 'mark_target' not in manifest:
                continue
            representation = dict(variant=variant, size=info['parameters']['imgsz'],
                                  mark_target=manifest['mark_target'], classes='binary')
        if representation.get('classes') != 'binary':
            continue
        models.append(dict(run=run, name=run.relative_to(settings.ROOT / 'results').as_posix(),
                           representation={k: representation[k] for k in ('variant', 'size', 'mark_target')}))
    return models


def classifier_evaluations(run, checkpoint_sha256):
    """Accuracy z osobnych ocen; historyczne best/val pozostaje walidacją."""
    rows = []
    for path in sorted((run / 'evaluations').glob('*.json')):
        report = json.loads(path.read_text(encoding='utf-8'))
        part = report['name'].rsplit('/', 1)[-1]
        accuracy = report['metrics'].get('accuracy')
        if part in ('val', 'test') and accuracy is not None and report.get('checkpoint_sha256') == checkpoint_sha256:
            rows.append(dict(split=part, accuracy=float(accuracy), source=report['name']))
    if not any(row['split'] == 'val' for row in rows):
        path = run / 'outcome.json'
        if path.is_file():
            outcome = json.loads(path.read_text(encoding='utf-8'))
            best = outcome.get('best/val', {})
            accuracy = best.get('metrics/accuracy_top1', best.get('accuracy'))
            if accuracy is not None and outcome.get('best_sha256') in (None, checkpoint_sha256):
                rows.append(dict(split='val', accuracy=float(accuracy), source='best/val (historia treningu)'))
    return rows
