"""XAI oraz przygotowanie figur Matplotlib; predykcja, rysowanie i zapis są osobnymi operacjami."""
import numpy as np


def predict_image(model, image, options):
    return model.predict(source=image, **{**options, 'rect': False, 'quantize': None,
                                         'save': False, 'save_txt': False, 'save_crop': False,
                                         'visualize': False, 'verbose': False, 'augment': False, 'embed': None, 'show': False})[0]


def detections(result):
    if result.boxes is None:
        raise ValueError('Wynik nie zawiera ramek detection; nie jest to poprawny pusty wynik detekcji.')
    boxes = result.boxes
    return np.column_stack((boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy()))


def capture_features(model, image, layer_ids, options):
    network = model.model
    if hasattr(model, 'predictor'):
        if model.predictor is None:
            raise ValueError('Najpierw wywołaj detect(context), aby przygotować predyktor YOLO.')
        backend = model.predictor.model
        if getattr(backend, 'format', None) != 'pt':
            raise ValueError('Mapy cech wymagają natywnego backendu PyTorch .pt.')
        network = getattr(getattr(backend, 'backend', None), 'model', None)
        if network is None:
            raise RuntimeError('Nie można znaleźć sieci używanej przez predyktor; hooki nie zostały podpięte.')
    layers = network.model
    if (not layer_ids or len(layer_ids) > 4 or len(set(layer_ids)) != len(layer_ids)
            or any(type(i) is not int or not 0 <= i < len(layers) for i in layer_ids)):
        raise ValueError('Wybierz od 1 do 4 różnych, istniejących indeksów warstw.')
    features, geometry, handles = {}, {}, []

    def input_hook(module, inputs):
        geometry['input_shape'] = tuple(inputs[0].shape[-2:])

    def hook_for(index):
        def hook(module, inputs, output):
            if getattr(output, 'ndim', None) != 4 or output.shape[0] != 1:
                raise ValueError(f'Warstwa {index} nie zwraca pojedynczego tensora NCHW. Wybierz warstwę cech przed Detect.')
            if output.numel() > 8_000_000:
                raise ValueError('Mapa cech jest zbyt duża. Wybierz późniejszą warstwę lub mniejsze imgsz.')
            features[index] = output.detach().float().cpu().numpy()[0].copy()
        return hook

    try:
        handles.append(network.register_forward_pre_hook(input_hook))
        for index in layer_ids:
            handles.append(layers[index].register_forward_hook(hook_for(index)))
        result = predict_image(model, image, options)
    finally:
        for handle in handles:
            handle.remove()
    if set(features) != set(layer_ids) or 'input_shape' not in geometry:
        raise RuntimeError('Backend nie wywołał hooków. Użyj lokalnego modelu PyTorch .pt, bez eksportu/compile.')
    return result, features, geometry['input_shape']


def eigen_cam(activation):
    """EigenCAM: pierwszy komponent PCA wycentrowanych wektorów cech, nie Grad-CAM."""
    if activation.ndim != 3 or not np.isfinite(activation).all():
        raise ValueError('Oczekiwano skończonej mapy C×H×W.')
    channels, height, width = activation.shape
    matrix = activation.reshape(channels, -1).T.astype(np.float32)
    matrix -= matrix.mean(axis=0, keepdims=True)
    if not np.any(matrix):
        return np.zeros((height, width), dtype=np.float32)
    _, _, directions = np.linalg.svd(matrix, full_matrices=False)
    projection = matrix @ directions[0]
    # Znak wektora własnego jest dowolny; orientacja deterministyczna do porównywania rysunków.
    if projection[np.argmax(np.abs(projection))] < 0:
        projection = -projection
    span = float(np.ptp(projection))
    return ((projection - projection.min()) / span).reshape(height, width) if span else np.zeros((height, width), dtype=np.float32)


def to_original_map(heat, original_shape, input_shape):
    """Cofnij centrowany LetterBox (rect=False), zanim mapa trafi na oryginalny obraz."""
    import cv2
    height, width = original_shape[:2]
    input_h, input_w = input_shape
    gain = min(input_h / height, input_w / width)
    resized_w, resized_h = max(round(width * gain), 1), max(round(height * gain), 1)
    left = round((input_w - resized_w) / 2 - .1)
    top = round((input_h - resized_h) / 2 - .1)
    padded = cv2.resize(heat.astype(np.float32), (input_w, input_h), interpolation=cv2.INTER_LINEAR)
    cropped = padded[top:top + resized_h, left:left + resized_w]
    return cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LINEAR)


def context_box(box, image_shape, margin=160):
    if type(margin) is not int or margin < 0:
        raise ValueError('Margines musi być nieujemną liczbą całkowitą.')
    height, width = image_shape[:2]
    x1, y1, x2, y2 = np.asarray(box, dtype=float)
    if not np.isfinite([x1, y1, x2, y2]).all() or x2 <= x1 or y2 <= y1:
        raise ValueError('Niepoprawna ramka wybranej detekcji.')
    region = (max(0, int(np.floor(x1)) - margin), max(0, int(np.floor(y1)) - margin),
              min(width, int(np.ceil(x2)) + margin), min(height, int(np.ceil(y2)) + margin))
    if region[2] <= region[0] or region[3] <= region[1]:
        raise ValueError('Ramka nie przecina obrazu.')
    return region


def box_iou(box, candidates):
    candidates = np.asarray(candidates, dtype=float).reshape(-1, 4)
    intersection = np.maximum(0, np.minimum(box[2:], candidates[:, 2:])
                              - np.maximum(box[:2], candidates[:, :2])).prod(axis=1)
    area = np.maximum(0, np.asarray(box[2:]) - box[:2]).prod()
    other = np.maximum(0, candidates[:, 2:] - candidates[:, :2]).prod(axis=1)
    return intersection / np.maximum(area + other - intersection, 1e-12)


def match_detection(target, candidates, min_iou=.3, ambiguity_margin=.05):
    if not 0 < min_iou <= 1 or not 0 <= ambiguity_margin <= 1:
        raise ValueError('Próg IoU musi być w (0,1], margines niejednoznaczności w [0,1].')
    candidates = candidates[candidates[:, 5] == target[5]]
    if not len(candidates):
        return {'status': 'missing', 'confidence': None, 'iou': None, 'box': None}
    overlaps = box_iou(target[:4], candidates[:, :4])
    order = np.argsort(-overlaps, kind='stable')
    best = int(order[0])
    if overlaps[best] < min_iou:
        return {'status': 'missing', 'confidence': None, 'iou': None, 'box': None}
    if (len(order) > 1 and overlaps[order[1]] >= min_iou
            and overlaps[best] - overlaps[order[1]] <= ambiguity_margin):
        return {'status': 'ambiguous', 'confidence': None, 'iou': None, 'box': None}
    return {'status': 'matched', 'confidence': float(candidates[best, 4]),
            'iou': float(overlaps[best]), 'box': candidates[best, :4].tolist()}


def occlusion_windows(shape, patch_size=128, step=64, max_predictions=48, region=None):
    for value in (patch_size, step, max_predictions):
        if type(value) is not int or value <= 0:
            raise ValueError('Rozmiar, krok i limit predykcji muszą być dodatnimi liczbami całkowitymi.')
    if max_predictions > 256:
        raise ValueError('Limit bezpieczeństwa: maksymalnie 256 predykcji zasłoniętych obrazów.')
    height, width = shape[:2]
    left, top, right, bottom = region if region is not None else (0, 0, width, height)
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError('Niepoprawny obszar zasłaniania.')

    def starts(begin, end):
        last = max(begin, end - patch_size)
        return list(range(begin, last, step)) + [last]

    xs, ys = starts(left, right), starts(top, bottom)
    total = len(xs) * len(ys)
    # Nie twórz całej wielkiej siatki tylko po to, by wybrać kilkadziesiąt prób.
    indices = np.linspace(0, total - 1, min(total, max_predictions), dtype=int)
    windows = [(xs[index % len(xs)], ys[index // len(xs)],
                min(right, xs[index % len(xs)] + patch_size),
                min(bottom, ys[index // len(xs)] + patch_size)) for index in indices]
    return windows, total


def occlusion_sensitivity(model, image, target, options, *, patch_size=128, step=64,
                          max_predictions=48, region=None, fill=None, min_iou=.3, ambiguity_margin=.05):
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError('Oczekiwano obrazu BGR uint8.')
    target = np.asarray(target, dtype=float)
    if target.shape != (6,) or not np.isfinite(target).all() or not 0 <= target[4] <= 1:
        raise ValueError('Oczekiwano detekcji [x1, y1, x2, y2, confidence, class].')
    context_box(target[:4], image.shape, 0)
    # Walidacja progów przed pierwszą kosztowną predykcją.
    match_detection(target, np.empty((0, 6)), min_iou, ambiguity_margin)
    windows, total = occlusion_windows(image.shape, patch_size, step, max_predictions, region)
    fill = image.mean(axis=(0, 1)) if fill is None else np.asarray(fill, dtype=float)
    if fill.shape != (3,) or not np.isfinite(fill).all() or (fill < 0).any() or (fill > 255).any():
        raise ValueError('Wypełnienie musi zawierać trzy wartości BGR z zakresu 0–255.')
    fill = np.rint(fill).astype(np.uint8)
    height, width = image.shape[:2]
    confidence_sum = np.zeros((height, width), dtype=np.float32)
    location_sum = np.zeros_like(confidence_sum)
    valid = np.zeros((height, width), dtype=np.uint16)
    coverage = np.zeros_like(valid)
    records = []
    for x1, y1, x2, y2 in windows:
        masked = image.copy()
        masked[y1:y2, x1:x2] = fill
        # Niski próg pozwala śledzić osłabione detekcje, zamiast gubić je już przy 0.25.
        result = predict_image(model, masked, {**options, 'conf': min(options.get('conf', .25), .001)})
        match = match_detection(target, detections(result), min_iou, ambiguity_margin)
        delta = None
        if match['status'] != 'ambiguous':
            effective_score = match['confidence'] if match['status'] == 'matched' else 0.
            effective_iou = match['iou'] if match['status'] == 'matched' else 0.
            delta = float(target[4] - effective_score)
            confidence_sum[y1:y2, x1:x2] += delta
            location_sum[y1:y2, x1:x2] += 1 - effective_iou
            valid[y1:y2, x1:x2] += 1
        coverage[y1:y2, x1:x2] += 1
        records.append({'window': (x1, y1, x2, y2), **match, 'delta_confidence': delta,
                        'occluder_target_iou': float(box_iou(target[:4], [[x1, y1, x2, y2]])[0])})

    def average(values):
        return np.divide(values, valid, out=np.full_like(values, np.nan), where=valid > 0)

    return {'confidence_drop': average(confidence_sum), 'iou_drop': average(location_sum),
            'coverage': coverage, 'valid_coverage': valid, 'records': records,
            'predictions': len(windows), 'total_windows': total, 'fill_bgr': fill.tolist()}


def select_device(device='auto'):
    import re
    if device != 'auto':
        if device not in ('cpu', 'mps') and not re.fullmatch(r'(?:cuda:)?[0-9]+', str(device)):
            raise ValueError('Urządzenie: auto, cpu, mps lub numer CUDA (np. 0).')
        return str(device).removeprefix('cuda:')
    import torch
    if torch.cuda.is_available():
        return '0'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def open_image(model_path, image_path, *, device='auto', imgsz=640, conf=.25, iou=.7):
    """Jawne otwarcie lokalnego modelu i obrazu, bez predykcji."""
    import cv2
    from .io import absolute
    from ultralytics import YOLO
    from .annotations import class_mapping
    if model_path is None or image_path is None:
        raise ValueError('Wskaż ścieżkę modelu i zdjęcia przed otwarciem kontekstu XAI.')
    model_path, image_path = absolute(model_path), absolute(image_path)
    if model_path.suffix != '.pt' or not model_path.is_file() or not image_path.is_file():
        raise FileNotFoundError(f'Wymagane lokalne pliki .pt i zdjęcie: {model_path}, {image_path}')
    if type(imgsz) is not int or imgsz <= 0 or imgsz % 32:
        raise ValueError('imgsz musi być dodatnią wielokrotnością 32.')
    if not 0 < conf < 1 or not 0 < iou <= 1:
        raise ValueError('Niepoprawny próg confidence lub IoU.')
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f'Nie można odczytać obrazu: {image_path}')
    model = YOLO(str(model_path), task='detect')
    if model.task != 'detect':
        raise ValueError(f'{model_path}: wymagany model detekcji.')
    class_mapping({'names': model.names})
    return {'model': model, 'image': image, 'image_path': image_path, 'model_path': model_path,
            'options': {'device': select_device(device), 'imgsz': imgsz, 'conf': conf, 'iou': iou}}


def detect(context):
    result = predict_image(context['model'], context['image'], context['options'])
    context['result'], context['boxes'] = result, detections(result)
    return result


def target(context, pig_index):
    if 'boxes' not in context:
        raise ValueError('Najpierw wywołaj detect(context).')
    if type(pig_index) is not int or not 0 <= pig_index < len(context['boxes']):
        raise ValueError('Wybierz istniejący indeks detekcji.')
    return context['boxes'][pig_index].copy()


def feature_maps(context, layer_ids, *, channels=6):
    if type(channels) is not int or not 1 <= channels <= 12:
        raise ValueError('Liczba kanałów: od 1 do 12.')
    _, activations, shape = capture_features(context['model'], context['image'], layer_ids, context['options'])
    maps = []
    for layer, activation in activations.items():
        selected = np.argsort(-activation.var(axis=(1, 2)), kind='stable')[:channels]
        maps.append({'layer': layer, 'channels': [
            {'channel': int(channel), 'heat': to_original_map(activation[channel], context['image'].shape, shape)}
            for channel in selected]})
    return maps


def eigen_map(context, layer_id):
    _, activations, shape = capture_features(context['model'], context['image'], [layer_id], context['options'])
    return to_original_map(eigen_cam(activations[layer_id]), context['image'].shape, shape)


def occlusion(context, pig_index, *, region=None, patch_size=128, step=64, max_predictions=48,
              fill=None, min_iou=.3, ambiguity_margin=.05):
    from collections import Counter
    chosen = target(context, pig_index)
    result = occlusion_sensitivity(context['model'], context['image'], chosen, context['options'],
        region=region, patch_size=patch_size, step=step, max_predictions=max_predictions,
        fill=fill, min_iou=min_iou, ambiguity_margin=ambiguity_margin)
    result['status_counts'] = dict(Counter(row['status'] for row in result['records']))
    return result


def save_figures(directory, figures):
    """Osobne, jawne zapisanie wskazanych figur PNG do nowego katalogu."""
    from pathlib import Path
    from datetime import datetime, timezone
    from .io import absolute
    if not figures:
        raise ValueError('Brak figur do zapisania. Najpierw wykonaj wybraną analizę.')
    if any(Path(name).name != name or not name.endswith('.png') for name in figures):
        raise ValueError('Nazwy figur muszą być nazwami plików PNG bez ścieżek.')
    destination = absolute(directory) / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    destination.mkdir(parents=True, exist_ok=False)
    for name, figure in figures.items():
        figure.savefig(destination / name, dpi=160, bbox_inches='tight')
    return destination


def describe_layers(context):
    return [(index, type(layer).__name__) for index, layer in enumerate(context['model'].model.model)]


def analysis_region(context, pig_index, *, margin=160):
    return context_box(target(context, pig_index)[:4], context['image'].shape, margin)


def _outline(ax, box, *, color='yellow', linestyle='-'):
    from matplotlib.patches import Rectangle
    x1, y1, x2, y2 = box[:4]
    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linestyle=linestyle, linewidth=2))


def _overlay(ax, rgb, heat, chosen, title, *, cmap='inferno', vmin=0, vmax=1, crop=None):
    from matplotlib import pyplot as plt
    if crop is None:
        crop = (0, 0, rgb.shape[1], rgb.shape[0])
    x1, y1, x2, y2 = crop
    ax.imshow(rgb)
    palette = plt.get_cmap(cmap).with_extremes(bad='gray')
    artist = ax.imshow(np.ma.masked_invalid(heat), cmap=palette, vmin=vmin, vmax=vmax, alpha=.6)
    _outline(ax, chosen)
    ax.set_xlim(x1, x2)
    ax.set_ylim(y2, y1)
    ax.set_title(title)
    ax.axis('off')
    return artist


def plot_detections(context):
    """Rysuje zapisany wynik detect; nie wykonuje nowej predykcji ani zapisu."""
    from matplotlib import pyplot as plt
    if 'result' not in context:
        raise ValueError('Najpierw wywołaj detect(context).')
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.imshow(context['result'].plot()[:, :, ::-1])
    for index, box in enumerate(context['boxes']):
        ax.text(box[0], box[1], f'ID {index}', color='black', backgroundcolor='yellow')
    ax.set_title(f"{context['image_path'].name} — detekcje, bez trackingu")
    ax.axis('off')
    return {'detections.png': fig}


def plot_feature_maps(context, maps, pig_index, *, margin=160):
    """Przedstawia już obliczone kanały; skale kanałów są niezależne."""
    from matplotlib import pyplot as plt
    chosen = target(context, pig_index)
    crop = analysis_region(context, pig_index, margin=margin)
    rgb = context['image'][:, :, ::-1]
    if not maps or any(not layer['channels'] for layer in maps):
        raise ValueError('Brak map cech do wyświetlenia.')
    figures = {}
    for layer in maps:
        channels = layer['channels']
        fig, axes = plt.subplots(1, len(channels), figsize=(3.3 * len(channels), 3.8), squeeze=False)
        for ax, channel in zip(axes[0], channels):
            heat = channel['heat']
            _overlay(ax, rgb, heat, chosen, f"warstwa {layer['layer']}, kanał {channel['channel']}",
                     crop=crop, vmin=float(heat.min()), vmax=float(heat.max()))
        fig.suptitle(f'Feature Maps — kontekst ID {pig_index}; niezależne skale kanałów')
        fig.tight_layout()
        figures[f"features_layer_{layer['layer']}.png"] = fig
    return figures


def plot_eigen_map(context, heat, pig_index, *, layer_id, margin=160):
    """Globalny EigenCAM oraz powiększenie; nie przedstawia mapy jako CAM instancji."""
    from matplotlib import pyplot as plt
    chosen = target(context, pig_index)
    crop = analysis_region(context, pig_index, margin=margin)
    rgb = context['image'][:, :, ::-1]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    artist = _overlay(axes[0], rgb, heat, chosen, f'EigenCAM globalny, warstwa {layer_id}')
    _overlay(axes[1], rgb, heat, chosen, f'Kontekst ID {pig_index} — nie CAM instancji', crop=crop)
    fig.colorbar(artist, ax=axes, label='Względna projekcja PCA [0,1]', shrink=.7)
    return {'eigencam.png': fig}


def plot_occlusion(context, report, pig_index, *, patch_size, step):
    """Trzy widoki gotowych pomiarów: confidence, lokalizacja oraz pokrycie próbami."""
    from matplotlib import pyplot as plt
    chosen = target(context, pig_index)
    rgb = context['image'][:, :, ::-1]
    heat = report['confidence_drop']
    finite = heat[np.isfinite(heat)]
    scale = max(float(np.abs(finite).max()), .001) if len(finite) else .001
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    artist = _overlay(axes[0], rgb, heat, chosen, 'Spadek confidence: czerwony + / niebieski −',
                      cmap='coolwarm', vmin=-scale, vmax=scale)
    fig.colorbar(artist, ax=axes[0], shrink=.65)
    artist = _overlay(axes[1], rgb, report['iou_drop'], chosen, 'Utrata lokalizacji: 1 − IoU')
    fig.colorbar(artist, ax=axes[1], shrink=.65)
    coverage = report['coverage'].astype(float)
    coverage[coverage == 0] = np.nan
    finite_coverage = coverage[np.isfinite(coverage)]
    maximum = max(float(finite_coverage.max()), 1) if len(finite_coverage) else 1
    artist = _overlay(axes[2], rgb, coverage, chosen, 'Pokrycie próbami; szare = brak pomiaru',
                      cmap='viridis', vmax=maximum)
    fig.colorbar(artist, ax=axes[2], shrink=.65)
    fig.suptitle(f'Occlusion ID {pig_index}; patch={patch_size}, krok={step}; '
                 f"predykcje={report['predictions']}/{report['total_windows']}, fill BGR={report['fill_bgr']}")
    fig.tight_layout()
    return {'occlusion.png': fig}


def compare_regions(context, pig_index, regions, *, fill=None, min_iou=.3, ambiguity_margin=.05):
    """Porównanie nazwanych, ręcznie wskazanych prostokątów; jeden przebieg na region."""
    chosen = target(context, pig_index)
    image = context['image']
    if not regions or len(regions) > 16:
        raise ValueError('Wskaż od 1 do 16 nazwanych regionów.')
    windows = {}
    for name, window in regions.items():
        if len(window) != 4 or any(type(value) is not int for value in window):
            raise ValueError(f'{name}: wymagane całkowite x1,y1,x2,y2.')
        x1, y1, x2, y2 = window
        if not (0 <= x1 < x2 <= image.shape[1] and 0 <= y1 < y2 <= image.shape[0]):
            raise ValueError(f'{name}: region poza obrazem.')
        windows[name] = tuple(window)
    color = image.mean(axis=(0, 1)) if fill is None else np.asarray(fill, dtype=float)
    if color.shape != (3,) or not np.isfinite(color).all() or (color < 0).any() or (color > 255).any():
        raise ValueError('Niepoprawne wypełnienie BGR.')
    color = np.rint(color).astype(np.uint8)
    match_detection(chosen, np.empty((0, 6)), min_iou, ambiguity_margin)
    rows = []
    for name, (x1, y1, x2, y2) in windows.items():
        masked = image.copy()
        masked[y1:y2, x1:x2] = color
        result = predict_image(context['model'], masked, {**context['options'], 'conf': min(context['options']['conf'], .001)})
        match = match_detection(chosen, detections(result), min_iou, ambiguity_margin)
        rows.append({'name': name, 'window': [x1, y1, x2, y2], 'fill': color.tolist(),
                     'baseline_confidence': float(chosen[4]), **match})
    return rows


def plot_region_comparison(image, baseline, rows, *, margin=120):
    """Porównanie oryginału z zapisanymi wynikami perturbacji; bez nowych predykcji."""
    from matplotlib import pyplot as plt
    crop = context_box(baseline[:4], image.shape, margin)
    left, top, right, bottom = crop
    count = len(rows) + 1
    fig, axes = plt.subplots(1, count, figsize=(5 * count, 4), squeeze=False)
    original = {'name': 'Oryginał', 'confidence': float(baseline[4]), 'status': 'matched', 'box': list(baseline[:4])}
    for ax, row in zip(axes[0], [original, *rows]):
        view = image.copy()
        if 'window' in row:
            x1, y1, x2, y2 = row['window']
            view[y1:y2, x1:x2] = row['fill']
        ax.imshow(view[top:bottom, left:right, ::-1], extent=(left, right, bottom, top))
        _outline(ax, baseline, color='orange', linestyle='--')
        if row['box'] is not None:
            _outline(ax, row['box'], color='lime')
        score = f"confidence = {row['confidence']:.3f}" if row['confidence'] is not None else 'brak dopasowania'
        ax.set_title(f"{row['name']}\n{score}")
        ax.axis('off')
    fig.tight_layout()
    return {'region_comparison.png': fig}


def read_explanation(directory):
    """Odczyt wykonanego przypadku analizy, bez ładowania modelu lub nowych obliczeń XAI."""
    import json
    from .io import absolute
    directory = absolute(directory)
    report = json.loads((directory / 'measurements.json').read_text(encoding='utf-8'))
    controls = json.loads((directory / 'controlled_regions.json').read_text(encoding='utf-8'))
    return {'directory': directory, 'measurements': report, 'controls': controls,
            'plots': [directory / name for name in ('detections.png', 'eigencam.png', 'occlusion.png', 'region_comparison.png')
                      if (directory / name).is_file()]}
