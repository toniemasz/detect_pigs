"""Publikacja metadanych i metryk. CSV Ultralytics pozostaje źródłem historii epok."""
from contextlib import ExitStack, contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import yaml

from configs import settings
from .io import digest, write_json, write_new

PROJECT = 'detect_pigs'


def _private_project(entity, key):
    import requests

    variables = {'entity': entity, 'name': PROJECT}

    def request(query):
        response = requests.post('https://api.wandb.ai/graphql', auth=('api', key), timeout=5,
                                 json={'query': query, 'variables': variables})
        response.raise_for_status()
        payload = response.json()
        if payload.get('errors'):
            raise RuntimeError('W&B: nie udało się potwierdzić prywatności projektu.')
        return payload['data']

    project = request('query($entity: String!, $name: String!) { project(entityName: $entity, name: $name) { access } }')['project']
    if project is None:
        project = request('mutation($entity: String!, $name: String!) { upsertModel(input: '
                          '{entityName: $entity, name: $name, access: "private"}) { model { access } } }')['upsertModel']['model']
    if project['access'].lower() != 'private':
        raise ValueError('Ustaw widoczność projektu detect_pigs na Private.')


def _run_config(folder):
    from .experiments import detection_data

    card_path = folder / 'experiment.json'
    relative = folder.relative_to(settings.ROOT / 'results').as_posix()
    historical_id = hashlib.sha256(relative.encode()).hexdigest()[:32]
    if card_path.exists() and 'experiments' == Path(relative).parts[0]:
        card = json.loads(card_path.read_text(encoding='utf-8'))
        data = card.get('data') or {}
        return dict(run_id=historical_id, task=data.get('task') or card['type'],
                    job_type=card['type'], historical=True, date=card.get('date'), models=card.get('models'),
                    git_commit=card.get('git_commit'), data={k: data[k] for k in
                    ('counts', 'dataset_name', 'dataset_version', 'dataset_sha256', 'evaluated_split') if k in data})
    path = folder / 'model.yaml'
    info = yaml.safe_load(path.read_text(encoding='utf-8')) if path.is_file() else {}
    if 'run_id' in info:
        return {k: v for k, v in info.items() if k != 'lineage'}
    task = ('eating' if relative.startswith('eating_classification/') else 'feeder' if relative.startswith('feeder_detection/')
            else 'pig' if relative.startswith(('training/', 'learning_curves/')) else 'unknown')
    data = detection_data(folder) if (folder / 'dataset/experiment.yaml').exists() else {}
    if task == 'eating' and (folder.parent / 'experiment.json').exists():
        parent = json.loads((folder.parent / 'experiment.json').read_text(encoding='utf-8'))
        data.update(variant=folder.name, dataset_sha256=parent.get('manifest_sha256'))
    return dict(info, run_id=historical_id, task=task, data=data,
                historical=True, git_commit=None)


def _numeric(values):
    result = {}
    for key, value in values.items():
        try:
            result[key.strip()] = float(value)
        except (ValueError, TypeError):
            continue
    return result


def _summary(folder):
    summary = {}
    outcome = folder / 'outcome.json'
    if outcome.is_file():
        summary.update(json.loads(outcome.read_text(encoding='utf-8')))
        summary.update({f'best/val/{k}': v for k, v in summary.pop('best/val', {}).items()})
    for path in sorted((folder / 'evaluations').glob('*.json')):
        evaluation = json.loads(path.read_text(encoding='utf-8'))
        summary[f"evaluation/{evaluation['name']}/{path.stem[:10]}"] = evaluation
    receipt = folder / '.hf_checkpoint.json'
    if receipt.is_file():
        summary['hf_results'] = json.loads(receipt.read_text())['url']
    if (folder / 'experiment.json').is_file() and folder.is_relative_to(settings.ROOT / 'results/experiments'):
        card = json.loads((folder / 'experiment.json').read_text(encoding='utf-8'))
        summary['archived_metrics'] = card.get('metrics') or {}
    return summary


@contextmanager
def tracking(folder, model=None, *, required=False):
    """Otwórz jeden run. Import historyczny i trening korzystają z tego samego czytnika CSV."""
    folder = Path(folder).resolve()
    try:
        from dotenv import load_dotenv
    except ModuleNotFoundError as exc:
        if exc.name != 'dotenv':
            raise
    else:
        load_dotenv(settings.ROOT / '.env', override=False)
    entity, key = os.getenv('WANDB_ENTITY'), os.getenv('WANDB_API_KEY')
    online = os.getenv('WANDB_MODE', 'online') == 'online'
    if not (online and entity and key):
        if required:
            raise ValueError('Synchronizacja wymaga WANDB_ENTITY, WANDB_API_KEY i trybu online.')
        yield
        return

    with ExitStack() as stack:
        active = None
        try:
            import wandb
            config = _run_config(folder)
            _private_project(entity, key)
            active = wandb.init(project=PROJECT, entity=entity, group=config.get('group', config['task']), job_type=config.get('job_type', 'training'),
                                name=config.get('name') or folder.relative_to(settings.ROOT / 'results').as_posix(), tags=[config['task']],
                                id=config['run_id'], resume='allow', mode='online', reinit='create_new', config=config,
                                dir=stack.enter_context(TemporaryDirectory()), save_code=False,
                                settings=wandb.Settings(init_timeout=15, disable_git=True, console='off',
                                                        base_url='https://api.wandb.ai'))
        except Exception as exc:
            if required:
                raise
            warnings.warn(f'W&B niedostępny ({type(exc).__name__}). Metryki pozostają lokalnie.')
        if active is None:
            yield
            return

        if not config.get('historical'):
            write_json(folder / '.wandb.json', dict(status='connected', url=str(active.url)))
        rows = None
        history = folder / 'results.csv'
        def publish(_trainer=None):
            nonlocal rows
            if rows is None and history.is_file():
                rows = csv.DictReader(stack.enter_context(history.open(encoding='utf-8-sig', newline='')),
                                      skipinitialspace=True)
            last = {}
            if rows is not None:
                for row in rows:
                    last = _numeric(row)
                    epoch = int(last['epoch'])
                    if epoch >= active.step:
                        active.log(last, step=epoch, commit=True)
            if last:
                active.summary.update({f'last_epoch/{k}': v for k, v in last.items()})

        deferred = False

        def optional_publish(trainer):
            nonlocal deferred
            if deferred:
                return
            try:
                publish(trainer)
            except Exception as exc:
                deferred = True
                warnings.warn(f'W&B: metryki można zsynchronizować z results.csv ({type(exc).__name__}).')

        if model is not None:
            model.add_callback('on_fit_epoch_end', optional_publish)
        failed = False
        try:
            yield
        except BaseException:
            failed = True
            raise
        finally:
            summary = {}
            try:
                try:
                    if not deferred:
                        publish()
                    args = folder / 'args.yaml'
                    if args.is_file():
                        active.config.update({'yolo': yaml.safe_load(args.read_text(encoding='utf-8'))},
                                             allow_val_change=True)
                    summary = _summary(folder)
                    active.summary.update(summary)
                finally:
                    active.finish(exit_code=1 if failed or summary.get('status') in ('failed', 'interrupted') else 0)
                if not config.get('historical'):
                    write_json(folder / '.wandb.json', dict(status='pending' if deferred else 'synced', url=str(active.url)))
            except Exception as exc:
                if required and not failed:
                    raise
                warnings.warn(f'W&B: dokończ synchronizację z plików treningu ({type(exc).__name__}).')


def record_evaluation(folder, dataset_name, version, part, metrics, signature, *, checkpoint=None, parameters=None):
    folder = Path(folder)
    name = f'{dataset_name}/v{version}/{part}'
    checkpoint = Path(checkpoint or folder / 'weights/best.pt')
    identity = dict(name=name, dataset_sha256=signature, checkpoint=checkpoint.name,
                    checkpoint_sha256=digest(checkpoint), parameters=parameters or {})
    aliases = {'Precision': 'precision', 'Recall': 'recall', 'mAP50–95': 'mAP50-95',
               'metrics/precision(B)': 'precision', 'metrics/recall(B)': 'recall',
               'metrics/mAP50(B)': 'mAP50', 'metrics/mAP50-95(B)': 'mAP50-95'}
    metrics = {aliases.get(k, k): v for k, v in metrics.items()}
    payload = json.dumps(dict(identity, metrics=metrics), sort_keys=True, allow_nan=False).encode()
    key = hashlib.sha256(payload).hexdigest()
    evaluations = folder / 'evaluations'
    evaluations.mkdir(exist_ok=True)
    write_new(evaluations / f'{key}.json', payload)
    with tracking(folder):
        pass


def sync_training(folder):
    folder = Path(folder).resolve()
    card = folder.name == 'experiment.json' and folder.is_file() and folder.is_relative_to(settings.ROOT / 'results/experiments')
    if card:
        folder = folder.parent
    elif not (folder / 'results.csv').is_file():
        raise FileNotFoundError(folder / 'results.csv')
    with tracking(folder, required=True):
        pass


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Wyślij metryki treningu do prywatnego projektu W&B.')
    parser.add_argument('run', type=Path)
    sync_training(parser.parse_args().run)
