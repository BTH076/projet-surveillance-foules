import argparse
import json
from pathlib import Path
from .config import Config


def main():
    parser = argparse.ArgumentParser(description="CrowdWatch — prototype académique FSSM")
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('analyze', help='Analyser un MP4/AVI avec YOLO et ByteTrack')
    p.add_argument('video'); p.add_argument('--output', required=True); p.add_argument('--config')
    p.add_argument('--oracle', help='Positions synthétiques uniquement : remplace détection et suivi')
    p = sub.add_parser('demo', help='Générer et analyser les six démonstrations synthétiques')
    p.add_argument('--corpus', default='data/demo'); p.add_argument('--output', default='results/demo')
    p = sub.add_parser('evaluate', help='Évaluation des comportements sur des intervalles annotés')
    p.add_argument('--runs', required=True); p.add_argument('--annotations', required=True); p.add_argument('--output', required=True)
    p = sub.add_parser('evaluate-boxes', help='Précision/rappel, MAE, stabilité ID, ARI')
    p.add_argument('--predictions', required=True); p.add_argument('--truth', required=True); p.add_argument('--output', required=True)
    p = sub.add_parser('compare-ml', help='Comparaison optionnelle Random Forest par vidéo source')
    p.add_argument('csv'); p.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.command == 'analyze':
        from .pipeline import analyze
        from .detectors import OracleDetector
        result = analyze(args.video, args.output, Config.load(args.config) if args.config else Config(),
                         OracleDetector(args.oracle) if args.oracle else None)
    elif args.command == 'demo':
        from .demo import generate_corpus
        from .pipeline import analyze
        from .detectors import OracleDetector
        manifest = generate_corpus(args.corpus)
        result = {}
        for item in manifest:
            name = item['source_video']
            result[name] = analyze(Path(args.corpus)/item['video'], Path(args.output)/name,
                                   detector=OracleDetector(Path(args.corpus)/item['oracle']))
        from .evaluation import evaluate_annotations
        evaluate_annotations(args.output, Path(args.corpus)/'annotations.csv', Path(args.output)/'evaluation')
    elif args.command == 'evaluate':
        from .evaluation import evaluate_annotations
        result = evaluate_annotations(args.runs, args.annotations, args.output)
    elif args.command == 'evaluate-boxes':
        from .evaluation import evaluate_boxes
        result = evaluate_boxes(args.predictions, args.truth, args.output)
    else:
        from .ml import compare_random_forest
        result = compare_random_forest(args.csv, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
