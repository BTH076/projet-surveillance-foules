"""Adaptateurs : YOLO+ByteTrack réel ou annotations oracle de démonstration."""
import json
from pathlib import Path
from .types import Person


class YoloByteTrack:
    mode = "yolo_bytetrack"

    def __init__(self, config):
        from ultralytics import YOLO
        self.config = config
        self.model = YOLO(config.model)

    def detect(self, frame, frame_index):
        c = self.config
        r = self.model.track(
            frame, persist=True, tracker="bytetrack.yaml", classes=[0],
            conf=c.confidence, iou=c.iou, imgsz=c.image_size,
            device=c.device, verbose=False,
        )[0]
        h, w = frame.shape[:2]
        people = []
        if r.boxes is None:
            return people
        # Les boîtes sans piste confirmée restent visibles et sont comptées.
        ids = r.boxes.id.int().cpu().tolist() if r.boxes.id is not None else [None] * len(r.boxes)
        for box, conf, tid in zip(r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist(), ids):
            x1, y1, x2, y2 = box
            people.append(Person(tid, tuple(box), float(conf), (x1 + x2) / (2*w), y2 / h))
        return people


class OracleDetector:
    """Injecte des positions/ID connus. Ne teste NI YOLO NI ByteTrack."""
    mode = "oracle_synthetique"

    def __init__(self, path):
        self.frames = json.loads(Path(path).read_text(encoding="utf-8"))["frames"]

    def detect(self, frame, frame_index):
        h, w = frame.shape[:2]
        return [Person(int(p["id"]), (p["x"]*w-5, p["y"]*h-24, p["x"]*w+5, p["y"]*h),
                       1.0, p["x"], p["y"])
                for p in self.frames.get(str(frame_index), [])]
