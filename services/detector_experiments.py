from contextlib import contextmanager
from copy import deepcopy
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
import tomllib
from unittest.mock import patch

import pandas as pd
import yaml

from configs import settings
from .io import digest


GROUP = 'detekcja_swin'
CONFIGURATIONS = {
    'yolo11n-640': ('yolo11n.pt', 640),
    'yolo11s-640': ('yolo11s.pt', 640),
    'yolo26n-640': ('yolo26n.pt', 640),
    'yolo26s-640': ('yolo26s.pt', 640),
    'yolo11n-480': ('yolo11n.pt', 480),
    'yolo11n-960': ('yolo11n.pt', 960),
    'yolo26n-480': ('yolo26n.pt', 480),
    'yolo26n-960': ('yolo26n.pt', 960),
}
SEEDS = (42, 43, 44)
SPACE = {'lr0': (0.0002, 0.003), 'lrf': (0.01, 0.1), 'weight_decay': (0.0001, 0.001)}
GEOMETRY = 'degrees translate scale shear perspective flipud fliplr mosaic mixup cutmix copy_paste'.split()
LIGHTING = 'hsv_h hsv_s hsv_v'.split()
AUGMENTATION_KEYS = [*GEOMETRY, *LIGHTING, 'bgr', 'close_mosaic', 'augmentations']


def check_ultralytics():
    requirements = tomllib.loads((settings.ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['project']['optional-dependencies']['train']
    pinned = next(item.split('==')[1] for item in requirements if item.startswith('ultralytics=='))
    if version('ultralytics') != pinned:
        raise ValueError(f'Wymagany Ultralytics {pinned}.')
    return pinned


def check_device(device):
    import torch
    from ultralytics.utils.torch_utils import select_device

    value = str(device)
    cuda = type(device) is int and device >= 0 or value.isdecimal() or value.startswith('cuda:') and value[5:].isdecimal()
    if not cuda and value not in ('cpu', 'mps'):
        raise ValueError('Wybierz jedną kartę, np. DEVICE = 0, albo jawnie cpu lub mps.')
    try:
        selected = select_device(device, verbose=False)
        if cuda:
            if selected.type != 'cuda':
                raise RuntimeError('Wybrane urządzenie nie obsługuje CUDA.')
            torch.ones(1, device=selected).sum().item()
            properties = torch.cuda.get_device_properties(selected)
            name, memory_gb = properties.name, round(properties.total_memory / 1024 ** 3, 2)
        else:
            if selected.type != value:
                raise RuntimeError('Wybrane urządzenie jest niedostępne.')
            name, memory_gb = platform.processor() or platform.machine(), None
    except Exception as error:
        raise RuntimeError('Kontrola urządzenia nie powiodła się. Sprawdź kernel, sterownik NVIDIA i PyTorch CUDA według 00_START_WINDOWS_NVIDIA.txt.') from error
    return dict(device=str(selected), name=name, memory_gb=memory_gb, torch=str(torch.__version__), cuda=torch.version.cuda)


def augmentation_parameters(variant):
    from ultralytics.cfg import DEFAULT_CFG_DICT

    standard = {key: deepcopy(DEFAULT_CFG_DICT.get(key)) for key in AUGMENTATION_KEYS}
    disabled = {key: 0.0 for key in [*GEOMETRY, *LIGHTING, 'bgr']}
    disabled.update(close_mosaic=0, augmentations=[])
    if variant == 'standard':
        return standard
    if variant == 'none':
        return disabled
    if variant == 'geometry':
        return disabled | {key: standard[key] for key in [*GEOMETRY, 'close_mosaic']}
    if variant == 'lighting':
        return disabled | {key: standard[key] for key in LIGHTING}
    raise ValueError('Wybierz standard, none, geometry lub lighting.')


def detector_parameters(configuration, augmentation='standard', *, epochs=50, seed=42, batch=8, device='cpu'):
    from ultralytics.cfg import DEFAULT_CFG_DICT, get_cfg

    check_ultralytics()
    if configuration not in CONFIGURATIONS:
        raise ValueError('Nieznana konfiguracja detektora.')
    if any(type(value) is not int or value <= 0 for value in (epochs, batch)):
        raise ValueError('Epoki i batch muszą być dodatnimi liczbami całkowitymi.')
    if seed not in SEEDS or isinstance(device, (list, tuple)) or ',' in str(device):
        raise ValueError('Wybierz seed 42, 43 lub 44 i jedno urządzenie.')
    names = '''time cache workers pretrained cls_remap verbose deterministic single_cls rect cos_lr amp profile
freeze multi_scale compile channels_last conf iou max_det quantize nms visualize agnostic_nms momentum
warmup_epochs warmup_momentum warmup_bias_lr distill_model dis box cls cls_pw dfl nbs copy_paste_mode'''.split()
    parameters = {key: deepcopy(DEFAULT_CFG_DICT[key]) for key in names}
    parameters.update(task='detect', mode='train', epochs=epochs, patience=0, time=None, batch=batch,
                      imgsz=CONFIGURATIONS[configuration][1], seed=seed, device=device, optimizer='AdamW',
                      lr0=0.001, lrf=0.01, weight_decay=0.0005, deterministic=True, workers=0,
                      save=True, save_period=-1, plots=True, val=True, split='val', fraction=1.0,
                      classes=None, cfg=None, augment=False, auto_augment=None, erasing=0.0)
    parameters.update(augmentation_parameters(augmentation))
    get_cfg(overrides=parameters)
    return parameters


def augmentation_environment():
    packages = {}
    for package in ('ultralytics', 'albumentations', 'albucore', 'opencv-python', 'numpy', 'torch', 'torchvision'):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return packages


def detector_run_name(configuration, augmentation, parameters, tuned_path=None):
    variant = 'baseline' if tuned_path is None else 'tuned-' + digest(Path(tuned_path))[:8]
    return f"{configuration}-{augmentation}-{variant}-e{parameters['epochs']}-b{parameters['batch']}-s{parameters['seed']}"


def detector_tuning_name(winner, iterations, epochs):
    metadata = winner.card['metadata']
    parameters = winner.config['parameters']
    return f"{metadata['configuration']}-{metadata['augmentation']}-tune-adamw-i{iterations}-e{epochs}-b{parameters['batch']}-s{parameters['seed']}"


def same_environment(result):
    current = augmentation_environment()
    recorded = (result.card.get('metadata') or {}).get('environment')
    if recorded is not None:
        return recorded == current
    libraries = result.config.get('libraries', {})
    return all(libraries.get(key) == value for key, value in current.items() if key != 'albucore')


def validate_winner(result, dataset, configuration, parameters):
    expected = {key: value for key, value in parameters.items() if key != 'seed'}
    actual = {key: value for key, value in result.config.get('parameters', {}).items() if key != 'seed'}
    for key in AUGMENTATION_KEYS:
        expected.pop(key, None)
        actual.pop(key, None)
    if (result.identity != dataset.identity or result.group != GROUP or
            Path(result.config.get('model', '')).name != CONFIGURATIONS[configuration][0] or actual != expected or
            result.config.get('ultralytics') != check_ultralytics() or not same_environment(result)):
        raise ValueError('Zwycięzca ma inny model, rozdzielczość, dane lub stałe parametry.')
    if result.summary()['status'] != 'completed' or len(result.history()) != parameters['epochs']:
        raise ValueError('Wskaż ukończony trening z pełnym budżetem epok.')


def matching_result(candidates, dataset, model, parameters):
    from .ml import load_result

    matches = []
    for path in candidates.get('path', []):
        result = load_result(path, group=GROUP, task='pig')
        if (result.identity == dataset.identity and result.config.get('parameters') == parameters and
                Path(result.config.get('model', '')).name == model and result.summary()['status'] == 'completed' and
                len(result.history()) == parameters['epochs'] and same_environment(result)):
            matches.append(result)
    if len(matches) > 1:
        raise ValueError('Kilka identycznych wyników: wybierz jawnie istniejący RUN_NAME.')
    return matches[0] if matches else None


def validate_existing(result, dataset, model, parameters):
    if (result.identity != dataset.identity or Path(result.config.get('model', '')).name != model or
            result.config.get('parameters') != parameters or result.config.get('ultralytics') != check_ultralytics()):
        raise ValueError('Istniejący run ma inną konfigurację. Wybierz nowy RUN_NAME.')
    if not same_environment(result):
        raise ValueError('Zmieniło się środowisko treningowe, w tym opcjonalne Albumentations.')
    if result.summary()['status'] == 'completed' and len(result.history()) != parameters['epochs']:
        raise ValueError('Istniejący run nie wykorzystał pełnego budżetu epok.')


def read_tuned_parameters(path, winner, dataset):
    path = Path(path).resolve()
    protocol = json.loads((path.parent / 'protocol.json').read_text(encoding='utf-8'))
    if (not protocol.get('completed') or protocol['model'] != winner.config['model'] or protocol['data'] != dataset.identity or
            protocol['baseline_parameters'] != winner.config['parameters'] or
            protocol['source_sha256'] != winner.config['source_sha256'] or
            protocol['environment'] != augmentation_environment() or protocol['best_sha256'] != digest(path)):
        raise ValueError('Wynik tunera nie odpowiada wybranemu baseline lub zmieniono pliki.')
    parameters = yaml.safe_load(path.read_text(encoding='utf-8'))
    if set(parameters) != set(SPACE):
        raise ValueError('Tuner może zmieniać tylko lr0, lrf i weight_decay.')
    if any(type(parameters[key]) not in (int, float) or not low <= parameters[key] <= high
           for key, (low, high) in SPACE.items()):
        raise ValueError('Hiperparametry poza ustalonym zakresem.')
    return parameters


@contextmanager
def local_tuning():
    from ultralytics.utils import SETTINGS

    saved = dict(SETTINGS)
    isolated = {key: False if isinstance(value, bool) else value for key, value in saved.items()}
    isolated.update(api_key='', openai_api_key='')
    with TemporaryDirectory(prefix='detector-tuning-') as folder:
        Path(folder, 'settings.json').write_text(json.dumps(isolated), encoding='utf-8')
        environment = dict(YOLO_CONFIG_DIR=folder, ULTRALYTICS_API_KEY='', WANDB_MODE='disabled',
                           COMET_MODE='DISABLED', YOLO_AUTOINSTALL='false')
        try:
            for key, value in isolated.items():
                dict.__setitem__(SETTINGS, key, value)
            with patch.dict('os.environ', environment):
                yield
        finally:
            for key, value in saved.items():
                dict.__setitem__(SETTINGS, key, value)


def tuning_trials(directory):
    records = [json.loads(line) for line in Path(directory, 'tune_results.ndjson').read_text(encoding='utf-8').splitlines() if line.strip()]
    return pd.json_normalize(records)
