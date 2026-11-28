"""Dotychczasowy interfejs skryptowy. Implementacja znajduje się w services.huggingface."""
import argparse
from services.huggingface import (BRANCH, REPO_ID, ROOT, REPORT, RESULT_FILES,
                                  download_snapshot as download, inventory, is_result,
                                  relative_path, remote_files, same_file)
from services.huggingface import upload_results as _upload_results


def upload_results(run, experiment, *, dry_run=True, expected_revision=None):
    if not dry_run and expected_revision is None:
        raise ValueError('Najpierw wykonaj podgląd i podaj jego rewizję.')
    report = _upload_results(run, experiment, dry_run=dry_run, expected_revision=expected_revision)
    return report['revision']


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['inventory', 'download-data', 'download-results'])
    parser.add_argument('--experiment')
    parser.add_argument('--revision', default=BRANCH)
    args = parser.parse_args()
    if args.action == 'inventory':
        inventory()
    else:
        download('data' if args.action == 'download-data' else 'results',
                 experiment=args.experiment, revision=args.revision)
