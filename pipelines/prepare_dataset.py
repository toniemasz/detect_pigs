"""Przygotuj nowy eksperyment według podziału zapisanego na stronie podziału danych."""
if __name__ == '__main__':
    import argparse
    from services.datasets import prepare_dataset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', help='Nazwa nowego eksperymentu')
    parser.add_argument('--dataset', default='jasne_v1', help='Nazwa zbioru ze strony')
    parser.add_argument('--version', type=int, default=1, help='Wersja zbioru')
    args = parser.parse_args()
    print(prepare_dataset(args.name, dataset_name=args.dataset, dataset_version=args.version))
