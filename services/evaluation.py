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
