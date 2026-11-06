"""Przygotuj nowy eksperyment według configs/split.yaml."""
if __name__ == '__main__':
    import argparse
    from services.datasets import prepare_dataset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', help='Nazwa nowego eksperymentu')
    print(prepare_dataset(parser.parse_args().name))
