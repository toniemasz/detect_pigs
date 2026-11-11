"""Obsługa eksperymentu dla notebooka 05. Import nie ładuje modeli."""
from contextlib import contextmanager
import csv
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp

import yaml

from .datasets import verify_dataset
from .io import atomic_write, digest, training_lock


@contextmanager
def new_training(run, source):
    """Zarezerwuj nowy trening i zapisz pochodzenie modelu."""
    from ultralytics import YOLO

    data = verify_dataset(run)
    with training_lock(run):
        if any((run / name).exists() for name in ('args.yaml', 'weights', 'model.yaml', 'config.yaml')):
            raise FileExistsError(f'{run}: wybierz wznowienie lub nowy eksperyment.')
        model = YOLO(str(source), task='detect')
        if model.task != 'detect':
            raise ValueError('Wybierz model do detekcji.')
        path = Path(model.ckpt_path or source)
        info = {'model': str(source), 'ultralytics': version('ultralytics'),
                'source_sha256': digest(path) if path.is_file() else None}
        atomic_write(run / 'model.yaml', yaml.safe_dump(info, sort_keys=False))
        yield model, data


def load_resume_model(run, data):
    from ultralytics import YOLO

    last = run / 'weights/last.pt'
    if not last.is_file():
        raise FileNotFoundError(last)
    model = YOLO(str(last))
    verify_resume_checkpoint(model, run, data)
    return model


def verify_resume_checkpoint(model, run, data):
    if model.ckpt.get('optimizer') is None or model.ckpt.get('epoch', -1) < 0:
        raise ValueError('Checkpoint nie zawiera stanu umożliwiającego wznowienie.')
    args = model.ckpt['train_args']
    if Path(args['save_dir']).resolve() != run.resolve() or Path(args['data']).resolve() != data.resolve():
        raise ValueError('Checkpoint pochodzi z innego eksperymentu lub zbioru.')


def last_metrics(run):
    with (run / 'results.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError('Historia treningu jest pusta.')
    return rows[-1]


def validate_checkpoint(run, part, *, device=None, plots=False, **options):
    """Oceń best.pt na zapisanym podziale i zwróć wynik Ultralytics oraz katalog oceny."""
    from ultralytics import YOLO

    data = verify_dataset(run)
    if part not in ('val', 'test') or part not in yaml.safe_load(data.read_text(encoding='utf-8')):
        raise ValueError(f'Brak zbioru do oceny: {part}')
    best = run / 'weights/best.pt'
    if not best.is_file():
        raise FileNotFoundError(best)
    output = run / f'ocena_{part}'
    if options.get('save_txt'):  # YOLO dopisuje detekcje do istniejących plików etykiet.
        output = Path(mkdtemp(prefix=f'{part}_', dir=run))
    metrics = YOLO(str(best)).val(data=str(data), split=part, device=device,
                                  project=str(run), name=output.name, exist_ok=True, plots=plots, **options)
    values = {key: float(metrics.results_dict[key]) for key in metrics.keys}
    atomic_write(output / 'metrics.yaml', yaml.safe_dump({'checkpoint': best.name, 'metrics': values}))
    return metrics, output


def evaluate(run, part, device=None):
    metrics, _ = validate_checkpoint(run, part, device=device)
    return {key: float(metrics.results_dict[key]) for key in metrics.keys}
