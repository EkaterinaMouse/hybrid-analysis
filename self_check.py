from pathlib import Path

from core import HybridClassifier


def main() -> None:
    sample = Path(__file__).resolve().parent / 'sample_data' / 'demo_small.tsv'
    clf = HybridClassifier(threshold=20_000)
    df = clf.load_dataset(sample)
    artifacts = clf.fit(df, test_size=0.2)
    print('dataset_size =', artifacts.dataset_size)
    print('selected_model =', artifacts.selected_model_name)
    print('accuracy =', f'{artifacts.accuracy:.2%}')
    print('sample_prediction =', clf.predict_label_name('Click here to claim your free reward now'))


if __name__ == '__main__':
    main()
