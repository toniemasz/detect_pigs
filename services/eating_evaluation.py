"""Porównanie wariantów na wspólnych przypadkach, z odrzuceniem niskiej pewności."""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from .eating import CLASSES, decisions, probabilities


def split_scores(model, dataset, manifest, variant, part, *, device=None, batch_size=32, cache=None):
    from .io import digest
    cases = [c for c in manifest['cases'] if c['split'] == part]
    paths = [dataset / variant / part / c['label'] / c['file'] for c in cases]
    if not paths:
        raise ValueError(f'Brak przypadków w {part}.')
    for case, path in zip(cases, paths):
        if case.get('crop_sha256') and digest(path) != case['crop_sha256'][variant]:
            raise ValueError(f'{path}: wycinek zmienił się od eksportu.')
    return [c['label'] for c in cases], probabilities(model, paths, manifest['size'], device=device,
                                                    batch_size=batch_size, cache=cache)


def classification_metrics(truth, predicted, classes):
    """classes mapuje czytelne nazwy na wartości użyte w truth i predicted."""
    labels = list(classes.values())
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=labels, average=None, zero_division=0)
    return dict(class_order=list(classes), accuracy=float(accuracy_score(truth, predicted)),
                balanced_accuracy=float(recall[support > 0].mean()), precision=float(precision.mean()),
                recall=float(recall.mean()), macro_f1=float(f1.mean()),
                per_class={name: dict(precision=float(p), recall=float(r), f1=float(f))
                           for name, p, r, f in zip(classes, precision, recall, f1)},
                confusion_matrix=confusion_matrix(truth, predicted, labels=labels).tolist())


def metrics(truth, scores, threshold):
    truth = np.asarray(truth)
    labels, _, rejected = decisions(scores, threshold)
    kept = ~rejected
    decided = labels != 'unknown'
    return dict(threshold=threshold, n=len(labels), **classification_metrics(truth, labels, {c: c for c in CLASSES}),
                coverage=float(np.mean(kept)), accepted=int(kept.sum()),
                accepted_accuracy=float(np.mean(labels[kept] == truth[kept])) if kept.any() else None,
                decided_coverage=float(np.mean(decided)),
                decided_accuracy=float(np.mean(labels[decided] == truth[decided])) if decided.any() else None)


def validation_threshold(truth, scores, thresholds):
    reports = [metrics(truth, scores, t) for t in thresholds]
    return max(reports, key=lambda r: (r['macro_f1'], -r['threshold'])), reports


def evaluate_binary(run, folder, identity, part, *, size, device, batch):
    """Oceń best.pt w kolejności klas 0=not_eating, 1=eating."""
    from pathlib import Path
    import hashlib
    import json
    from ultralytics import YOLO
    from .wandb_tracking import record_evaluation

    checkpoint = run / 'weights/best.pt'
    model = YOLO(str(checkpoint))
    if set(model.names.values()) != {'0', '1'}:
        raise ValueError('Oczekiwano modelu binarnego o klasach 0 i 1.')
    images = sorted((folder / part).glob('*/*.png'))
    if not images:
        raise ValueError(f'Pusty podział {part}.')
    truth, predicted = [], []
    for start in range(0, len(images), batch):
        paths = images[start:start + batch]
        outputs = model.predict(list(map(str, paths)), imgsz=size, device=device, verbose=False)
        for path, result in zip(paths, outputs, strict=True):
            if Path(result.path).resolve() != path.resolve():
                raise ValueError('Predykcja nie odpowiada oczekiwanemu przypadkowi.')
            truth.append(int(path.parent.name))
            predicted.append(int(model.names[result.probs.top1]))
    metrics = classification_metrics(truth, predicted, identity['classes'])
    cases = [(path.stem, label) for path, label in zip(images, truth)]
    signature = hashlib.sha256(json.dumps([identity['dataset_sha256'], cases]).encode()).hexdigest()
    record_evaluation(run, identity['dataset_name'], identity['dataset_version'], part, metrics, signature,
                      parameters=dict(imgsz=size, device=device, batch=batch))
    return metrics
