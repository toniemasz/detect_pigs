"""Treningi YOLO, odtwarzanie checkpointów i bezpieczna ewaluacja."""
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import platform
import subprocess
import time
from uuid import uuid4
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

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
        info_path = copy / 'model.yaml'
        info = yaml.safe_load(info_path.read_text(encoding='utf-8')) if info_path.is_file() else {}
        folder = copy / 'dataset'
        if folder.is_dir():
            snapshot = yaml.safe_load((folder / 'experiment.yaml').read_text(encoding='utf-8'))
            revision = info.get('hf_catalog_revision') or status['revision']
            hf.download_missing_data(settings.DATA, ['metadata/datasets.json'], revision)
            dataset = load_dataset(snapshot['dataset_name'], snapshot['dataset_version'])
            split = snapshot['recordings']
            images = [line.rsplit('/', 1)[-1] for part, ids in split.items() if ids
                      for line in (folder / f'{part}.txt').read_text(encoding='utf-8').splitlines()]
            hf.download_missing_data(settings.DATA, [f"frames/{name.split('_F')[0]}/{name}" for name in images], revision)
            rebuilt = stage / 'rebuilt'
            feeder = snapshot['class_name'] == 'feeder'
            if snapshot.get('subset'):
                from .datasets import detection_subset
                names = [Path(line).name for line in (folder / 'train.txt').read_text(encoding='utf-8').splitlines()]
                detection_subset(rebuilt, dataset, split, names, feeder=feeder)
            else:
                write_detection_dataset(rebuilt, dataset, split, feeder=feeder)
            prepared = rebuilt / 'dataset'
            reproduced = yaml.safe_load((prepared / 'experiment.yaml').read_text(encoding='utf-8'))
            if reproduced != snapshot:
                raise ValueError('Lokalna wersja zbioru nie odtwarza snapshotu checkpointu.')
            verify_dataset(rebuilt)
            for part, ids in split.items():
                if ids and (folder / f'{part}.txt').read_text(encoding='utf-8') != (prepared / f'{part}.txt').read_text(encoding='utf-8'):
                    raise ValueError(f'Niezgodna lista {part}.')
            for name in ('images', 'labels'):
                (prepared / name).rename(folder / name)
            config = dataset_config(run / 'dataset', split, snapshot['class_name'])
            original = yaml.safe_load((folder / 'dataset.yaml').read_text(encoding='utf-8'))
            if {**original, 'path': config['path']} != config:
                raise ValueError('Konfiguracja YOLO różni się od zamrożonego podziału.')
            atomic_write(folder / 'dataset.yaml', yaml.safe_dump(config, sort_keys=False))
        identity = info.get('data') or {}
        if identity.get('frozen'):
            from .eating import export_dataset
            manifest = hf.restore_case_manifest(settings.ROOT, dict(manifest=identity['frozen'],
                                              dataset_sha256=identity['frozen_sha256']), status['revision'])
            relative = hf.relative_path(identity['export_path'])
            if not relative.startswith('eating_classification/datasets/'):
                raise ValueError('Nieprawidłowa ścieżka eksportu.')
            exported = settings.ROOT / 'results' / relative
            if not exported.exists():
                export_dataset(None, exported, identity['size'], frozen=manifest)
            if digest(exported / 'manifest.json') != identity['dataset_sha256']:
                raise ValueError('Eksport nie odtwarza manifestu treningu.')
        if identity.get('manifest') and info.get('group') == 'eating_sequence':
            hf.restore_case_manifest(settings.ROOT, identity, status['revision'])
        if identity.get('manifest') and identity.get('representation', {}).get('version'):
            from .eating import prepare_input
            manifest = hf.restore_case_manifest(settings.ROOT, identity, status['revision'])
            recipe = dict(identity['representation'])
            if recipe.pop('version') != 1:
                raise ValueError('Nieobsługiwana wersja reprezentacji.')
            _, rebuilt = prepare_input(manifest, **recipe, train_ids=identity.get('train_ids'))
            if rebuilt != identity:
                raise ValueError('Odtworzone wejście różni się od użytego w treningu.')
        if key.startswith('eating_classification/training/'):
            hf.download_classifier_info(key, stage, status['revision'])
            parent_info = copy.parent / 'experiment.json'
            if parent_info.is_file():
                write_new(run.parent / 'experiment.json', parent_info.read_bytes())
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
    if receipt.is_file() and json.loads(receipt.read_text(encoding='utf-8'))['checkpoint_sha256'] == digest(run / 'weights/last.pt'):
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
    from .ml import detection_data
    identity = detection_data(run)
    identity.pop('recordings', None)
    return identity


def _lineage(source, dataset_folder):
    parent = Path(source).resolve().parent.parent
    current = yaml.safe_load((dataset_folder / 'experiment.yaml').read_text(encoding='utf-8'))
    for part in ('val', 'test'):
        check_model_split(parent, current['recordings'][part], current['recording_metadata'], part)
    return training_history(parent)


def next_mode(run):
    outcome = run / 'outcome.json'
    if outcome.is_file() and json.loads(outcome.read_text(encoding='utf-8'))['status'] == 'completed':
        if not (run / 'weights/best.pt').is_file():
            raise FileNotFoundError(run / 'weights/best.pt')
        return None
    return 'resume' if (run / 'weights/last.pt').is_file() else 'new'


def inspect_training(key):
    """Wybierz new/resume/completed po ścisłej kontroli lokalnej i HF, bez zapisu."""
    key = hf.relative_path(key)
    run = settings.ROOT / 'results' / key
    if run.resolve() != run or not run.is_relative_to(settings.ROOT / 'results'):
        raise ValueError(f'Nieprawidłowy katalog runu: {run}')
    revision, files = hf.remote_files()
    remote = hf.training_status(key, revision=revision)['status']
    prefix = f'results/{key}/'
    selected = {p.removeprefix(prefix): item for p, item in files.items() if p.startswith(prefix)}
    required = ('weights/best.pt', 'weights/last.pt', 'results.csv', 'model.yaml', 'args.yaml')
    if selected and (remote not in {'checkpoint', 'completed'} or
                     any(name not in selected or not selected[name].size for name in required)):
        raise ValueError(f'{key}: niepełny run HF.')
    local = None
    if run.exists():
        if any(not (run / name).is_file() or not (run / name).stat().st_size for name in required):
            raise ValueError(f'{key}: niepełny run lokalny.')
        local = 'completed' if next_mode(run) is None or (run / 'completed.txt').is_file() else 'checkpoint'
        card = run / 'result.json'
        if card.is_file():
            if json.loads(card.read_text(encoding='utf-8'))['status'] != 'completed':
                raise ValueError(f'{key}: niepełna karta wyniku.')
            local = 'completed'
        if selected:
            if remote == 'completed' and local != 'completed':
                raise RuntimeError(f'{key}: HF zakończony, lokalny checkpoint nieukończony.')
            if not hf.same_file(run / 'model.yaml', selected['model.yaml']):
                raise RuntimeError(f'{key}: konflikt konfiguracji lokalnej i HF.')
            differences = any(not (run / name).is_file() or not hf.same_file(run / name, item)
                              for name, item in selected.items())
            if differences:
                receipt = run / '.hf_checkpoint.json'
                previous = json.loads(receipt.read_text(encoding='utf-8')).get('revision') if receipt.is_file() else None
                if not previous or remote == 'completed':
                    raise RuntimeError(f'{key}: konflikt plików lokalnych i HF.')
                _, baseline = hf.remote_files(previous)
                baseline = {p.removeprefix(prefix): item for p, item in baseline.items() if p.startswith(prefix)}
                if not baseline or set(baseline) != set(selected) or any(
                        baseline[name].blob_id != selected[name].blob_id for name in baseline):
                    raise RuntimeError(f'{key}: inny proces zmienił run HF.')
    state = local or (remote if selected else None)
    mode = {'checkpoint': 'resume', 'completed': 'completed', None: 'new'}[state]
    return dict(mode=mode, path=run, local=local, remote=remote, revision=revision)


@contextmanager
def run_session(run, source, mode, parameters, identity, group, *, weights=None, lineage=None,
                model=None, checkpoint_every=0, architecture=None):
    """Zapis cyklu życia wspólny dla natywnego treningu PyTorch i Ultralytics."""
    from .wandb_tracking import tracking

    run = Path(run).resolve()
    if identity.get('purpose') == 'evaluation':
        raise ValueError('Wybrany zbiór służy wyłącznie do oceny.')
    if mode not in ('new', 'resume', 'finetune'):
        raise ValueError('Wybierz new, resume lub finetune.')
    run.mkdir(parents=True, exist_ok=True)
    source_path = Path(source)
    source_name = source_path.relative_to(settings.ROOT).as_posix() if source_path.is_relative_to(settings.ROOT) else str(source)
    with training_lock(run):
        info_path = run / 'model.yaml'
        outcome_path = run / 'outcome.json'
        previous = json.loads(outcome_path.read_text(encoding='utf-8')) if outcome_path.exists() else {}
        if previous.get('status') == 'completed':
            raise FileExistsError(f'{run}: trening został zakończony.')
        if mode == 'resume':
            if not (run / 'weights/last.pt').is_file():
                raise FileNotFoundError(run / 'weights/last.pt')
            info = yaml.safe_load(info_path.read_text(encoding='utf-8')) if info_path.exists() else {}
            if info.get('data') is not None and info['data'] != identity:
                raise ValueError('Dane różnią się od zapisanych na początku treningu.')
            saved = info.get('parameters', {})
            if 'group' in info and {k: v for k, v in saved.items() if k not in {'device', 'plots'}} != {
                    k: v for k, v in parameters.items() if k not in {'device', 'plots'}}:
                raise ValueError('Zmiana parametrów wymaga nowego treningu.')
            if info.get('group') and (info['group'] != group or info['model'] != source_name):
                raise ValueError('Zmiana modelu lub grupy wymaga nowego treningu.')
        else:
            if previous or any((run / n).exists() for n in ('args.yaml','weights','model.yaml','config.yaml','results.csv')):
                raise FileExistsError(f'{run}: wybierz nową nazwę albo resume.')
            try:
                commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=settings.ROOT,
                                        capture_output=True, text=True).stdout.strip() or None
                changed = subprocess.run(['git', 'status', '--porcelain'], cwd=settings.ROOT,
                                         capture_output=True, text=True)
                dirty = bool(changed.stdout) if changed.returncode == 0 else None
            except FileNotFoundError:
                commit = dirty = None
            parent = Path(source).parent.parent / 'model.yaml'
            parent_id = None
            if mode == 'finetune' and parent.is_file():
                parent_id = yaml.safe_load(parent.read_text(encoding='utf-8')).get('run_id')
            libraries = {}
            for package in ('torch', 'torchvision', 'numpy', 'pillow', 'opencv-python', 'ultralytics', 'albumentations'):
                try:
                    libraries[package] = version(package)
                except PackageNotFoundError:
                    continue
            info = dict(schema_version=1, model=source_name, architecture=architecture, source_sha256=digest(weights) if weights and weights.is_file() else None,
                        ultralytics=libraries.get('ultralytics'), libraries=libraries, python=platform.python_version(),
                        run_id=uuid4().hex, name=run.name, group=group, mode=mode, parent_run_id=parent_id,
                        started_at=datetime.now(timezone.utc).isoformat(), git_commit=commit, git_dirty=dirty,
                        platform=platform.platform(), task=identity['task'], data=identity,
                        parameters=parameters, lineage=lineage or [], hf_repo=hf.REPO_ID,
                        hf_catalog_revision=hf.catalog_revision(settings.DATA))
            atomic_write(info_path, yaml.safe_dump(info, sort_keys=False))
        elapsed = previous.get('training_seconds', 0)
        started = time.monotonic()
        outcome = dict(status='running', training_seconds=elapsed, device=parameters.get('device'))

        def finish(status):
            outcome.update(status=status, training_seconds=elapsed + time.monotonic() - started)
            write_json(outcome_path, outcome)

        finish('running')
        with tracking(run, model):
            try:
                yield outcome, finish
                if outcome['status'] == 'running':
                    finish('interrupted')
            except BaseException as exc:
                if outcome['status'] != 'completed':
                    finish('interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed')
                raise


@contextmanager
def training_session(run, source, mode, parameters, *, data=None, identity=None, checkpoint_every=0, group=None, model=None):
    """Przygotuj model i argumenty dla jawnego model.train() w notebooku."""
    from ultralytics import YOLO

    run = Path(run).resolve()
    data = Path(data).resolve() if data is not None else verify_dataset(run)
    identity = identity if identity is not None else detection_identity(run)
    from .datasets import dataset_reference_file
    prepared = data if data.is_dir() else data.parent.parent
    task = 'classify' if identity['task'] == 'eating' else 'detect'
    group = group or {'eating': 'eating_models', 'feeder': 'feeder_detection', 'pig': 'detection_models'}[identity['task']]
    if mode not in ('new', 'resume', 'finetune'):
        raise ValueError('Wybierz new, resume lub finetune.')
    if mode == 'resume':
        checkpoint_hash = digest(run / 'weights/last.pt')
        if model is None:
            model = load_resume_model(run, data)
        else:
            verify_resume_checkpoint(model, run, data)
        options = dict(resume=True, data=str(data), save_dir=str(run), device=parameters.get('device'),
                       plots=parameters.get('plots', True))
    else:
        if mode == 'finetune' and (Path(source).suffix != '.pt' or not Path(source).is_file()):
            raise ValueError('Fine-tuning wymaga ścieżki do wcześniejszych wag .pt.')
        if model is None:
            model = YOLO(str(source), task=task)
        if model.task != task:
            raise ValueError(f'Model powinien obsługiwać zadanie {task}.')
        options = dict(data=str(data), project=str(run.parent), name=run.name, exist_ok=True, **parameters)
    lineage = _lineage(source, data.parent) if mode == 'finetune' and task == 'detect' else []
    weights = Path(model.ckpt_path or source)
    config = getattr(model.model, 'yaml', {})
    architecture = config.get('yaml_file') if isinstance(config, dict) else None
    with run_session(run, source, mode, parameters, identity, group, weights=weights, lineage=lineage,
                     model=model, checkpoint_every=checkpoint_every, architecture=architecture or Path(source).stem) as (outcome, finish):
        if (prepared / 'prepared.json').is_file():
            reference = dataset_reference_file(prepared)
            path = run / 'dataset_ref.json'
            if path.is_file() and json.loads(path.read_text(encoding='utf-8')) != reference:
                raise ValueError('Referencja zbioru różni się od zapisanej w treningu.')
            write_json(path, reference)
        if mode == 'resume' and digest(run / 'weights/last.pt') != checkpoint_hash:
            raise RuntimeError('Checkpoint zmienił się podczas otwierania treningu.')

        def final_validation(trainer):
            if trainer.best.is_file() and not trainer.validator.training:
                outcome['best_sha256'] = digest(trainer.best)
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
        yield model, options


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
    config = yaml.safe_load(data.read_text(encoding='utf-8'))
    if part not in ('val', 'test') or part not in config:
        raise ValueError(f'Brak zbioru do oceny: {part}')
    folder = Path(config.get('path', data.parent))
    listing = folder / config[part]
    images = ([folder / line for line in listing.read_text(encoding='utf-8').splitlines()] if listing.is_file()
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
        path.write_text(yaml.safe_dump({**config, **paths, 'path': tmp}), encoding='utf-8')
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
    output = Path(output) if output is not None else run / f'ocena_{part}_{uuid4().hex}'
    if output.is_dir() and any(output.iterdir()):
        raise FileExistsError(f'{output}: wybierz pusty katalog oceny.')
    with evaluation_dataset(data, part) as evaluation:
        metrics = YOLO(str(best)).val(data=str(evaluation), split=part, device=device,
                                      project=str(output.parent), name=output.name, exist_ok=True, plots=plots, **options)
    values = {key: float(metrics.results_dict[key]) for key in metrics.keys}
    atomic_write(output / 'metrics.yaml', yaml.safe_dump({'checkpoint': best.name, 'metrics': values}))
    if (run / 'dataset/experiment.yaml').exists() or (run / 'config.yaml').exists():
        from .wandb_tracking import record_evaluation
        identity = detection_identity(run)
        record_evaluation(run, identity.get('dataset_name'), identity.get('dataset_version'), part,
                          values, (identity.get('dataset_sha256') or {}).get(part),
                          parameters=dict(options, device=device, plots=plots))
    return metrics, output


def evaluate(run, part, device=None, *, output=None):
    metrics, _ = validate_checkpoint(run, part, device=device, output=output)
    return {key: float(metrics.results_dict[key]) for key in metrics.keys}
