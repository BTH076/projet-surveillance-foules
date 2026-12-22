"""Test d'intégration sur une image publique répétée, pas un benchmark vidéo."""
from pathlib import Path
import argparse
import json
import tempfile
import ast
import urllib.request
import cv2
import pandas as pd
from crowdwatch.pipeline import analyze, write_json, sha256
from crowdwatch.config import Config
from crowdwatch.evaluation import evaluate_boxes

URL = 'https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='results/smoke_new')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        image = root/'bus.jpg'
        urllib.request.urlretrieve(URL, image)
        frame = cv2.imread(str(image))
        if frame is None:
            raise RuntimeError('Image de contrôle illisible.')
        h, w = frame.shape[:2]
        video = root/'bus_smoke.avi'
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (w,h))
        if not writer.isOpened():
            raise RuntimeError('Codec MJPG indisponible.')
        for _ in range(20):
            writer.write(frame)
        writer.release()
        result = analyze(video, args.output, Config(max_width=640))
        result['test_note'] = 'Image publique répétée : valide le chargement YOLO/ByteTrack et les exports, pas le tracking en mouvement.'
        result['test_source'] = URL
        result['test_image_sha256'] = sha256(image)
        # Évaluation de la première image uniquement, en coordonnées originales.
        tracks = pd.read_csv(Path(args.output)/'tracks.csv')
        rows = []
        for p in tracks[tracks.frame == 0].itertuples():
            x1, y1, x2, y2 = ast.literal_eval(p.bbox)
            resized_height = int(h*640/w)//2*2
            rows.append({'frame': 0, 'track_id': p.track_id, 'x1': x1*w/640,
                         'y1': y1*h/resized_height, 'x2': x2*w/640, 'y2': y2*h/resized_height})
        predicted_path = Path(args.output)/'first_frame_boxes.csv'
        pd.DataFrame(rows, columns=['frame', 'track_id', 'x1', 'y1', 'x2', 'y2']).to_csv(predicted_path, index=False)
        truth = Path(__file__).resolve().parents[1]/'data/real_smoke/boxes_original.csv'
        result['single_frame_evaluation'] = evaluate_boxes(predicted_path, truth, Path(args.output)/'detection_report.json')
        write_json(Path(args.output)/'smoke_report.json', result)
        print(json.dumps({k: result[k] for k in ['max_count', 'unique_tracks', 'processed_fps', 'test_note']}, indent=2))


if __name__ == '__main__':
    main()
