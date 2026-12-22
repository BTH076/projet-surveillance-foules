import json
import cv2
import numpy as np
import pandas as pd
import pytest
from crowdwatch.config import Config
from crowdwatch.pipeline import analyze
from crowdwatch.evaluation import detection_scores, evaluate_boxes, evaluate_annotations


class EmptyDetector:
    mode = 'test_empty'
    def detect(self, frame, index):
        return []


def test_end_to_end_empty_video(tmp_path):
    video = tmp_path/'blank.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (160, 120))
    assert writer.isOpened()
    for _ in range(50):
        writer.write(np.zeros((120,160,3), np.uint8))
    writer.release()
    result = analyze(video, tmp_path/'result', detector=EmptyDetector())
    assert result['sampled_frames'] == 25 and result['max_count'] == 0
    assert result['events_count'] == 0
    for name in ['annotated.mp4', 'heatmap.png', 'summary.json', 'tracks.csv', 'groups.csv', 'features.csv', 'exports.zip']:
        assert (tmp_path/'result'/name).stat().st_size > 0
    assert pd.read_csv(tmp_path/'result/groups.csv').empty
    assert json.loads((tmp_path/'result/events.json').read_text()) == []
    cap = cv2.VideoCapture(str(tmp_path/'result/annotated.mp4'))
    assert cap.read()[0]; cap.release()


def test_invalid_video_and_preserve_results(tmp_path):
    broken = tmp_path/'broken.mp4'; broken.write_bytes(b'not video')
    with pytest.raises(ValueError, match='illisible'):
        analyze(broken, tmp_path/'out', detector=EmptyDetector())
    out = tmp_path/'protected'; out.mkdir(); (out/'keep').write_text('original')
    with pytest.raises(ValueError, match='vide'):
        analyze(broken, out, detector=EmptyDetector())
    assert (out/'keep').read_text() == 'original'


def test_detection_matching_penalizes_duplicate_and_missed_box():
    scores = detection_scores([[0,0,10,10], [0,0,10,10]], [[0,0,10,10], [20,20,30,30]])
    assert scores == {'tp': 1, 'fp': 1, 'fn': 1, 'precision': .5, 'recall': .5}


def test_id_switch_and_count_evaluation(tmp_path):
    cols = ['frame','track_id','x1','y1','x2','y2']
    pd.DataFrame([[0,1,0,0,10,10],[1,1,0,0,10,10]], columns=cols).to_csv(tmp_path/'gt.csv',index=False)
    pd.DataFrame([[0,7,0,0,10,10],[1,8,0,0,10,10]], columns=cols).to_csv(tmp_path/'pred.csv',index=False)
    r = evaluate_boxes(tmp_path/'pred.csv', tmp_path/'gt.csv', tmp_path/'eval.json')
    assert r['id_switches'] == 1 and r['count_mae'] == 0 and r['precision'] == 1
