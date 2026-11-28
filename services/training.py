"""Treningi YOLO, odtwarzanie checkpointów i bezpieczna ewaluacja."""
from contextlib import contextmanager, nullcontext
import csv
from datetime import datetime, timezone
from importlib.metadata import version
import json
import platform
import subprocess
import time
from uuid import uuid4
from pathlib import Path
import shutil
from tempfile import mkdtemp, TemporaryDirectory

import yaml

from configs import settings
from . import huggingface as hf
from .datasets import load_dataset, verify_dataset, write_detection_dataset, dataset_config, training_history, check_model_split
from .io import atomic_write, digest, training_lock, write_json, write_new


def restore_training(run, *, revision=hf.BRANCH):
    """Pobierz do pustego katalogu i odtwórz wyłącznie sprawdzoną wersję danych."""
    run = Path(run).resolve()
    key = run.relative_to(settings.ROOT / 'results').as_posix()
    if run.exists():
        raise FileExistsError(run)
    status = hf.training_status(key, revision=revision)
    if status['status'] != 'checkpoint':
        raise ValueError(f"{key}: oczekiwano checkpointu, stan {status['status']}.")
    run.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=run.parent) as tmp:
        stage = Path(tmp)
        hf.download_results(key, results_root=stage, revision=status['revision'])
        copy = stage / key
        folder = copy / 'dataset'
        if folder.is_dir():
            snapshot = yaml.safe_load((folder / 'experiment.yaml').read_text(encoding='utf-8'))
            dataset = load_dataset(snapshot['dataset_name'], snapshot['dataset_version'])
            split = snapshot['recordings']
            rebuilt = stage / 'rebuilt'
            write_detection_dataset(rebuilt, dataset, split, feeder=snapshot['class_name'] == 'feeder')
            prepared = rebuilt / 'dataset'
            reproduced = yaml.safe_load((prepared / 'experiment.yaml').read_text(encoding='utf-8'))
            if reproduced != snapshot:
                raise ValueError('Lokalna wersja zbioru nie odtwarza snapshotu checkpointu.')
            verify_dataset(rebuilt)
            for part, ids in split.items():
                if ids and (folder / f'{part}.txt').read_text() != (prepared / f'{part}.txt').read_text():
                    raise ValueError(f'Niezgodna lista {part}.')
            for name in ('images', 'labels'):
                (prepared / name).rename(folder / name)
            config = dataset_config(run / 'dataset', split, snapshot['class_name'])
            original = yaml.safe_load((folder / 'dataset.yaml').read_text(encoding='utf-8'))
            if {**original, 'path': config['path']} != config:
                raise ValueError('Konfiguracja YOLO różni się od zamrożonego podziału.')
            atomic_write(folder / 'dataset.yaml', yaml.safe_dump(config, sort_keys=False))
        if key.startswith('eating_classification/training/') and run.name in ('pig_only', 'pig_feeder'):
            hf.download_classifier_info(key, stage, status['revision'])
            write_new(run.parent / 'experiment.json', (copy.parent / 'experiment.json').read_bytes())
        write_json(copy / '.restored.json', {'revision': status['revision'],
                   'checkpoint_sha256': digest(copy / 'weights/last.pt')})
        write_json(copy / '.hf_checkpoint.json', dict(revision=status['revision'], url=hf.result_url(key, status['revision'])))
        copy.rename(run)
    return run


def verify_resume_checkpoint(model, run, data):
    if model.ckpt.get('optimizer') is None or model.ckpt.get('epoch', -1) < 0:
        raise ValueError('Checkpoint nie zawiera stanu umożliwiającego wznowienie.')
    args = model.ckpt['train_args']
    if Path(args['save_dir']).resolve() == run.resolve() and Path(args['data']).resolve() == data.resolve():
        return
    receipt = run / '.restored.json'
    if receipt.is_file() and json.loads(receipt.read_text())['checkpoint_sha256'] == digest(run / 'weights/last.pt'):
        return
    raise ValueError('Checkpoint pochodzi z innego eksperymentu lub zbioru.')


def load_resume_model(run, data):
    from ultralytics import YOLO
    last = run / 'weights/last.pt'
    if not last.is_file():
        raise FileNotFoundError(last)
    model = YOLO(str(last))
    verify_resume_checkpoint(model, run, data)
    return model


def detection_identity(run):
    from .experiments import detection_data
    identity = detection_data(run)
    identity.pop('recordings', None)
    return identity


def _lineage(source, run):
    parent = Path(source).resolve().parent.parent
    current = yaml.safe_load((run / 'dataset/experiment.yaml').read_text(encoding='utf-8'))
    for part in ('val', 'test'):
        check_model_split(parent, current['recordings'][part], current['recording_metadata'], part)
    return training_history(parent)


@contextmanager
def training_session(run, source, mode, parameters, *, data=None, identity=None, checkpoint_every=0):
    """Przygotuj model i argumenty dla jawnego model.train() w notebooku."""
    from ultralytics import YOLO
    if mode not in ('new', 'resume', 'finetune'):
        raise ValueError('Wybierz new, resume lub finetune.')
    run = Path(run).resolve()
    task = 'classify' if identity and identity.get('task') == 'eating' else 'detect'
    with training_lock(run):
        data = Path(data).resolve() if data is not None else verify_dataset(run)
        identity = identity if identity is not None else detection_identity(run)
        info_path = run / 'model.yaml'
        if mode == 'resume':
            model = load_resume_model(run, data)
            info = yaml.safe_load(info_path.read_text(encoding='utf-8')) if info_path.exists() else {}
            if info.get('data') is not None and info['data'] != identity:
                raise ValueError('Dane różnią się od zapisanych na początku treningu.')
            options = dict(resume=True, data=str(data), save_dir=str(run), device=parameters.get('device'))
        else:
            if any((run / name).exists() for name in ('args.yaml', 'weights', 'model.yaml', 'config.yaml', 'results.csv')):
                raise FileExistsError(f'{run}: wybierz nową nazwę albo resume.')
            if mode == 'finetune' and (Path(source).suffix != '.pt' or not Path(source).is_file()):
                raise ValueError('Fine-tuning wymaga ścieżki do wcześniejszych wag .pt.')
            lineage = _lineage(source, run) if mode == 'finetune' and task == 'detect' else []
            model = YOLO(str(source), task=task)
            if model.task != task:
                raise ValueError(f'Model powinien obsługiwać zadanie {task}.')
            weights = Path(model.ckpt_path or source)
            try:
                commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=settings.ROOT,
                                        capture_output=True, text=True).stdout.strip() or None
            except FileNotFoundError:
                commit = None
            info = dict(model=str(source), source_sha256=digest(weights) if weights.is_file() else None,
                        ultralytics=version('ultralytics'), run_id=uuid4().hex, mode=mode,
                        started_at=datetime.now(timezone.utc).isoformat(), git_commit=commit,
                        platform=platform.platform(), task=identity['task'], data=identity,
                        parameters=parameters, lineage=lineage, hf_repo=hf.REPO_ID,
                        hf_catalog_revision=hf.catalog_revision(settings.DATA, online=bool(checkpoint_every)))
            options = dict(data=str(data), project=str(run.parent), name=run.name, exist_ok=True, **parameters)
        outcome_path = run / 'outcome.json'
        previous = json.loads(outcome_path.read_text()) if mode == 'resume' and outcome_path.exists() else {}
        elapsed = previous.get('training_seconds', 0)
        started = time.monotonic()
        outcome = dict(status='running', training_seconds=elapsed)

        def finish(status):
            outcome.update(status=status, training_seconds=elapsed + time.monotonic() - started)
            write_json(outcome_path, outcome)

        def final_validation(trainer):
            if trainer.best.is_file() and not trainer.validator.training:
                outcome['best/val'] = {k: float(v) for k, v in trainer.metrics.items()}
            finish('completed')

        def configure_trainer(trainer):
            for callbacks in trainer.callbacks.values():
                callbacks[:] = [cb for cb in callbacks if getattr(cb, '__module__', '') != 'ultralytics.utils.callbacks.wb']
            outcome['device'] = str(trainer.device)
            if trainer.device.type == 'cuda':
                import torch
                outcome['hardware'] = torch.cuda.get_device_name(trainer.device)
            else:
                outcome['hardware'] = platform.processor() or platform.machine()
            finish('running')

        model.add_callback('on_pretrain_routine_start', configure_trainer)
        model.add_callback('on_model_save', lambda _: finish('running'))
        model.add_callback('on_train_end', final_validation)
        if checkpoint_every:
            key = run.relative_to(settings.ROOT / 'results').as_posix()
            hf.attach_checkpoints(model, run, key, mode, checkpoint_every)
        if mode != 'resume':
            atomic_write(info_path, yaml.safe_dump(info, sort_keys=False))
        finish('running')
        from .wandb_tracking import tracking
        with tracking(run, model):
            try:
                yield model, options
            except BaseException as exc:
                finish('interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed')
                raise


@contextmanager
def new_training(run, source):
    """Dotychczasowe API treningu detekcji."""
    with training_session(run, source, 'new', {}) as (model, options):
        yield model, Path(options['data'])


def last_metrics(run):
    with (run / 'results.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError('Historia treningu jest pusta.')
    return rows[-1]


@contextmanager
def evaluation_dataset(data, part):
    """YOLO może zapisać cache etykiet lub naprawić JPG. Pracuj na kopii ocenianej części."""
    config = yaml.safe_load(data.read_text())
    if part not in ('val', 'test') or part not in config:
        raise ValueError(f'Brak zbioru do oceny: {part}')
    folder = Path(config.get('path', data.parent))
    listing = folder / config[part]
    images = ([folder / line for line in listing.read_text().splitlines()] if listing.is_file()
              else sorted(listing.glob('*.jpg')))
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        image_dir = stage / 'images' / part
        label_dir = stage / 'labels' / part
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        for image in images:
            label = folder / 'labels' / part / image.with_suffix('.txt').name
            shutil.copyfile(image, image_dir / image.name)
            shutil.copyfile(label, label_dir / label.name)
        paths = {key: str(folder / config[key]) for key in ('train', 'val', 'test') if config.get(key)}
        paths[part] = str(image_dir)
        path = stage / 'dataset.yaml'
        path.write_text(yaml.safe_dump({**config, **paths, 'path': tmp}))
        yield path


def validate_checkpoint(run, part, *, device=None, plots=False, output=None, **options):
    """Oceń best.pt na zapisanym podziale i zwróć wynik Ultralytics oraz katalog oceny."""
    from ultralytics import YOLO

    data = verify_dataset(run)
    if part not in ('val', 'test') or part not in yaml.safe_load(data.read_text(encoding='utf-8')):
        raise ValueError(f'Brak zbioru do oceny: {part}')
    best = run / 'weights/best.pt'
    if not best.is_file():
        raise FileNotFoundError(best)
    dataset = evaluation_dataset(data, part) if output is not None else nullcontext(data)
    if output is None and options.get('save_txt'):  # YOLO dopisuje detekcje do istniejących plików etykiet.
        output = Path(mkdtemp(prefix=f'{part}_', dir=run))
    output = Path(output) if output is not None else run / f'ocena_{part}'
    with dataset as evaluation:
        metrics = YOLO(str(best)).val(data=str(evaluation), split=part, device=device,
                                      project=str(output.parent), name=output.name, exist_ok=True, plots=plots, **options)
    values = {key: float(metrics.results_dict[key]) for key in metrics.keys}
    atomic_write(output / 'metrics.yaml', yaml.safe_dump({'checkpoint': best.name, 'metrics': values}))
    if (run / 'model.yaml').exists() and (run / 'dataset/experiment.yaml').exists():
        from .wandb_tracking import record_evaluation
        identity = detection_identity(run)
        record_evaluation(run, identity.get('dataset_name'), identity.get('dataset_version'), part,
                          values, identity['dataset_sha256'][part])
    return metrics, output


def evaluate(run, part, device=None, *, output=None):
    metrics, _ = validate_checkpoint(run, part, device=device, output=output)
    return {key: float(metrics.results_dict[key]) for key in metrics.keys}
