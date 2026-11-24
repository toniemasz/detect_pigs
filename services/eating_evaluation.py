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


def metrics(truth, scores, threshold):
    truth = np.asarray(truth)
    labels, _, rejected = decisions(scores, threshold)
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, labels, labels=list(CLASSES), average=None, zero_division=0)
    kept = ~rejected
    decided = labels != 'unknown'
    return dict(threshold=threshold, n=len(labels), accuracy=float(accuracy_score(truth, labels)),
                precision=float(precision.mean()), recall=float(recall.mean()), macro_f1=float(f1.mean()),
                per_class={name: dict(precision=float(p), recall=float(r), f1=float(f))
                           for name, p, r, f in zip(CLASSES, precision, recall, f1)},
                confusion_matrix=confusion_matrix(truth, labels, labels=list(CLASSES)).tolist(),
                coverage=float(np.mean(kept)), accepted=int(kept.sum()),
                accepted_accuracy=float(np.mean(labels[kept] == truth[kept])) if kept.any() else None,
                decided_coverage=float(np.mean(decided)),
                decided_accuracy=float(np.mean(labels[decided] == truth[decided])) if decided.any() else None)


def validation_threshold(truth, scores, thresholds):
    reports = [metrics(truth, scores, t) for t in thresholds]
    return max(reports, key=lambda r: (r['macro_f1'], -r['threshold'])), reports
