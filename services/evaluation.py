"""Analiza zapisanych detekcji z walidacji YOLO, bez ponownej predykcji."""
from pathlib import Path


def evaluated_images(run, part, image_metrics):
    """Odczytaj listę konkretnego splitu i upewnij się, że YOLO oceniło każdą klatkę."""
    from .datasets import detection_folder
    folder = detection_folder(run)
    listing = folder / f'{part}.txt'
    if listing.is_file():
        images = [folder / line for line in listing.read_text(encoding='utf-8').splitlines()]
    else:  # Starszy układ eksperymentu: dataset/images/<split>.
        images = sorted((folder / 'images' / part).glob('*.jpg'))
    expected = {image.name for image in images}
    differences = expected.symmetric_difference(image_metrics)
    if not images or len(expected) != len(images) or differences:
        raise ValueError(f'Lista klatek i wyniki walidacji są niespójne: {sorted(differences)[:5]}')
    return images


def _boxes(path, columns, count):
    import torch

    lines = [line.split() for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if len(lines) != count or any(len(line) != columns for line in lines):
        raise ValueError(f'{path}: ramki są niespójne z wynikiem walidacji.')
    boxes = torch.tensor([[float(x) for x in line] for line in lines], dtype=torch.float32)
    return boxes.reshape(count, columns)


def frame_comparison(image, output, native, confidence):
    """Dopasuj ramki do GT przy wybranym confidence i IoU > 0.5 (jedna klasa)."""
    import torch
    from PIL import Image
    from ultralytics.data.utils import img2label_paths
    from ultralytics.utils.metrics import ConfusionMatrix
    from ultralytics.utils.ops import xywh2xyxy

    if not 0.001 <= confidence <= 1:
        raise ValueError('Próg podglądu musi mieścić się w zakresie 0.001–1.')
    gt = _boxes(Path(img2label_paths([str(image)])[0]), 5, native['tp'] + native['fn'])
    pred_path = output / 'labels' / image.with_suffix('.txt').name
    n_pred = native['tp'] + native['fp']
    # Ultralytics pomija plik TXT dla obrazu bez detekcji.
    pred = (_boxes(pred_path, 6, n_pred) if n_pred or pred_path.exists()
            else torch.empty((0, 6)))
    if (gt[:, 0] != 0).any() or (pred[:, 0] != 0).any():
        raise ValueError(f'{image.name}: oczekiwano jednej klasy 0.')
    with Image.open(image) as source:
        w, h = source.size
    scale = torch.tensor([w, h, w, h])
    matrix = ConfusionMatrix(names={0: 'object'}, save_matches=True)
    matrix.process_batch(
        {'cls': pred[:, 0], 'bboxes': xywh2xyxy(pred[:, 1:5]) * scale, 'conf': pred[:, 5]},
        {'cls': gt[:, 0], 'bboxes': xywh2xyxy(gt[:, 1:5]) * scale},
        conf=confidence, iou_thres=0.5)
    return matrix.matches


def plot_comparison(image, matches, *, missed='pominięta świnia'):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image

    with Image.open(image) as source:
        rgb = source.convert('RGB')
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), layout='constrained')
    for ax, title, groups in [
        (axes[0], f'Adnotacje · niebieski = {missed}', [('GT', 'limegreen'), ('FN', 'deepskyblue')]),
        (axes[1], 'Predykcje · zielony = trafienie, czerwony = błędna detekcja',
         [('TP', 'limegreen'), ('FP', 'red')]),
    ]:
        ax.imshow(rgb)
        for group, color in groups:
            for i, box in enumerate(matches[group].get('bboxes', [])):
                x, y, right, bottom = box.tolist()
                ax.add_patch(Rectangle((x, y), right - x, bottom - y, fill=False, ec=color, lw=2))
                if group in ('TP', 'FP'):
                    ax.text(x, y, f"{matches[group]['conf'][i]:.2f}", color='white',
                            backgroundcolor=color, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.axis('off')
    fig.suptitle(image.name)
    return fig


def count_thresholds(confidences, counts, thresholds):
    import numpy as np
    import pandas as pd

    if not confidences or len(confidences) != len(counts):
        raise ValueError('Wymagane sparowane predykcje i etykiety wszystkich klatek.')
    rows = []
    for threshold in thresholds:
        predicted = [int((np.asarray(values) >= threshold).sum()) for values in confidences]
        rows.append(dict(confidence=float(threshold), count_mae=float(np.abs(np.asarray(predicted) - counts).mean())))
    return pd.DataFrame(rows).sort_values(['count_mae', 'confidence'], ignore_index=True)


def evaluate_detector(result, dataset, *, split='val', device='cpu', output, confidence=None,
                      thresholds=tuple(i / 100 for i in range(5, 96, 5)), repeats=3):
    import platform

    import numpy as np
    import pandas as pd
    import torch

    from .ml import prepare_dataset

    if split not in ('val', 'test') or (split == 'test' and confidence is None):
        raise ValueError('Test wymaga progu wybranego wcześniej na walidacji.')
    if split == 'val' and dataset.identity != result.identity:
        raise ValueError('Walidacja musi używać identycznego zamrożonego zbioru jak trening.')
    thresholds = tuple(thresholds) if confidence is None else (confidence,)
    if not thresholds or any(not 0.001 <= value <= 1 for value in thresholds) or type(repeats) is not int or repeats < 1:
        raise ValueError('Nieprawidłowe progi lub liczba powtórzeń.')
    result.check_split(dataset, split)
    data = prepare_dataset(dataset)
    images, labels = dataset.get_images(split), dataset.get_labels(split)
    if not images or len(images) != len(labels):
        raise ValueError('Pusta lub niespójna część oceny.')
    counts = []
    for label in labels:
        rows = [line.split() for line in label.splitlines() if line.strip()]
        if any(len(row) != 5 or row[0] != '0' for row in rows):
            raise ValueError('Ocena wymaga etykiet YOLO jednej klasy świń 0.')
        counts.append(len(rows))
    model = result.load_model('best')
    parameters = dict(imgsz=result.parameters()['imgsz'], device=device, batch=1, half=False, workers=0,
                      rect=False, augment=False, iou=0.7, max_det=300, verbose=False)
    native = model.val(data=str(data), split=split, conf=0.001, plots=True,
                       project=str(output), name='ultralytics', exist_ok=False, **parameters)
    confidences = []
    predictions = model.predict(source=[str(image) for image in images], stream=True, conf=min(thresholds),
                                save=False, **parameters)
    for image, prediction in zip(images, predictions, strict=True):
        if Path(prediction.path).resolve() != image.resolve():
            raise ValueError('Predykcje nie odpowiadają kolejności klatek.')
        boxes = prediction.boxes
        confidences.append(boxes.conf[boxes.cls == 0].cpu().numpy())
    scan = count_thresholds(confidences, counts, thresholds)
    chosen = float(scan.iloc[0]['confidence'])
    predicted = [int((values >= chosen).sum()) for values in confidences]
    frames = pd.DataFrame(dict(image=[str(image) for image in images], actual=counts, predicted=predicted))
    frames['absolute_error'] = (frames['predicted'] - frames['actual']).abs()
    recall_curve = np.asarray(getattr(native.box, 'r_curve', []))
    recall = float(np.interp(chosen, native.box.px, recall_curve[0])) if recall_curve.size else 0.0
    model.predict(source=str(images[0]), conf=chosen, save=False, **parameters)
    inference, total = [], []
    for _ in range(repeats):
        for prediction in model.predict(source=[str(image) for image in images], stream=True,
                                        conf=chosen, save=False, **parameters):
            inference.append(prediction.speed['inference'])
            total.append(sum(prediction.speed.values()))
    actual_device = next(model.model.parameters()).device
    hardware = torch.cuda.get_device_name(actual_device) if actual_device.type == 'cuda' else platform.processor() or platform.machine()
    protocol = dict(device=str(actual_device), hardware=hardware, host=platform.node(), platform=platform.platform(),
                    torch=torch.__version__, threads=torch.get_num_threads(), repeats=repeats, warmup_frames=1,
                    batch=1, half=False, workers=0, rect=False, augment=False, iou=0.7, max_det=300,
                    confidence_grid=list(thresholds) if confidence is None else None,
                    threshold_rule='min_count_mae_then_lowest_confidence',
                    latency='Ultralytics speed, mean ms/frame, excludes file IO')
    metrics = dict(map50_95=float(native.box.map), recall=recall, recall_best_f1=float(native.box.mr),
                   count_mae=float(frames['absolute_error'].mean()), confidence=chosen,
                   inference_ms=float(np.mean(inference)), inference_std_ms=float(np.std(inference)),
                   pipeline_ms=float(np.mean(total)))
    return dict(metrics=metrics, frames=frames, thresholds=scan, protocol=protocol,
                files=sorted(Path(native.save_dir).glob('*.png')))


def compare_detector_evaluations(results):
    import json

    import pandas as pd

    from .io import digest
    from .ml import load_result

    protocols, identities, rows = set(), set(), []
    for result in results:
        metadata = result.card.get('metadata') or {}
        protocol = dict(metadata['evaluation_protocol'])
        parent = load_result(result.card['parent'])
        if digest(parent.path / 'weights/best.pt') != result.card['checkpoint_sha256']:
            raise ValueError('Zmieniły się wagi ocenianego modelu.')
        protocols.add(json.dumps(protocol, sort_keys=True))
        identities.add(json.dumps(dict(data=result.identity, split=result.card['split']), sort_keys=True))
        rows.append(dict(run=parent.name, model=parent.config['model'], imgsz=parent.parameters()['imgsz'],
                         seed=parent.parameters()['seed'], epochs=parent.parameters()['epochs'],
                         evaluation=result.name, **result.metrics()))
    if len(protocols) > 1 or len(identities) > 1:
        raise ValueError('Porównuj te same dane, split, sprzęt i protokół pomiaru.')
    return pd.DataFrame(rows)


def compare_detector_seeds(results):
    import json

    from .detector_experiments import SEEDS, SPACE
    from .ml import load_result

    table = compare_detector_evaluations(results)
    variants, signatures, settings = [], set(), {'baseline': set(), 'tuned': set()}
    for evaluation in results:
        parent = load_result(evaluation.card['parent'])
        parameters = dict(parent.config['parameters'])
        variant = 'tuned' if (parent.card.get('metadata') or {}).get('tuning') else 'baseline'
        variants.append(variant)
        parameters.pop('seed')
        settings[variant].add(json.dumps({key: parameters.pop(key) for key in SPACE}, sort_keys=True))
        signatures.add(json.dumps(dict(model=parent.config['model'], source=parent.config['source_sha256'],
                                       libraries=parent.config.get('libraries'),
                                       parameters=parameters), sort_keys=True))
    table['variant'] = variants
    pairs = set(zip(table['variant'], table['seed']))
    if (len(table) != 6 or pairs != {(variant, seed) for variant in settings for seed in SEEDS} or
            len(signatures) != 1 or any(len(values) != 1 for values in settings.values())):
        raise ValueError('Wymagane pary baseline/tuned dla seedów 42, 43, 44; różnić mogą się tylko trzy strojone liczby.')
    metrics = ['map50_95', 'recall', 'count_mae', 'inference_ms']
    summary = table.groupby('variant')[metrics].agg(['mean', 'std'])
    paired = table.pivot(index='seed', columns='variant', values=metrics)
    differences = paired.xs('tuned', axis=1, level=1) - paired.xs('baseline', axis=1, level=1)
    return table, summary, differences
