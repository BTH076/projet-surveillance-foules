"""Reproduire les échecs contrôlés sans entraîner de modèle sur des pseudo-labels."""
from dataclasses import replace
import json
from pathlib import Path
import pandas as pd
from crowdwatch.config import Config
from crowdwatch.detectors import OracleDetector
from crowdwatch.pipeline import analyze, write_json
from crowdwatch.evaluation import evaluate_annotations


def main():
    root = Path(__file__).resolve().parents[1]
    corpus = root/'data/demo'
    manifest = json.loads((corpus/'manifest.json').read_text(encoding='utf-8'))
    variants = {
        'proximite_trop_stricte': replace(Config(), group_eps=.02),
        'variation_trop_stricte': replace(Config(), distance_change_threshold=.95),
        'concentration_trop_stricte': replace(Config(), congestion_density=1000),
    }
    rows = []
    baseline = json.loads((root/'results/demo/evaluation/report.json').read_text(encoding='utf-8'))
    for level, result in baseline['levels'].items():
        rows.append({'experiment': 'reference_oracle', 'scope': level,
                     'accuracy': result['accuracy'], 'macro_f1': result['report']['macro avg']['f1-score']})
    for name, config in variants.items():
        directory = root/'results/ablations'/name
        for item in manifest:
            analyze(corpus/item['video'], directory/item['source_video'], config, OracleDetector(corpus/item['oracle']))
        report = evaluate_annotations(directory, corpus/'annotations.csv', directory/'evaluation')
        for level, result in report['levels'].items():
            rows.append({'experiment': name, 'scope': level,
                         'accuracy': result['accuracy'], 'macro_f1': result['report']['macro avg']['f1-score']})
    pd.DataFrame(rows).to_csv(root/'results/comparison.csv', index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
