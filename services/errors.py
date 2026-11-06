"""Jawne niepowodzenia operacji wsadowych z zachowaniem pełnego raportu."""


class BatchOperationError(RuntimeError):
    def __init__(self, message, report):
        details = list(report.get('errors', []))
        details.extend(f'Brak źródła nagrania: {ident}' for ident in report.get('missing_sources', []))
        details.extend(f"{entry['source']}: {entry['reason']}" for entry in report.get('details', [])
                       if entry['status'] in ('invalid', 'unmatched', 'conflict', 'invalid_existing'))
        super().__init__('\n'.join([message, *details]))
        self.report = report
