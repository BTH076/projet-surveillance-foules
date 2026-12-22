"""Pipeline commun CLI/Streamlit ; analyse par échantillonnage d'une vidéo locale."""
from collections import Counter
from datetime import datetime, timezone
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import time
import zipfile
import cv2
import pandas as pd
from .analysis import GroupTracker, MotionEstimator, TemporalAnalyzer, FEATURE_NAMES
from .config import Config
from .detectors import YoloByteTrack
from .events import EventManager
from .visualization import Renderer, browser_video


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def analyze(video, output, config=None, detector=None, progress=None):
    c = config or Config()
    video, out = Path(video), Path(output)
    if video.suffix.lower() not in (".mp4", ".avi"):
        raise ValueError("Formats acceptés : MP4 ou AVI.")
    if not video.is_file():
        raise ValueError("Vidéo introuvable.")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choisir un dossier de résultats vide pour préserver les analyses existantes.")
    cap = cv2.VideoCapture(str(video))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError("Vidéo illisible ou fréquence d'images invalide.")
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    source_hash = sha256(video)
    writer, renderer, first_frame = None, None, None
    frame_index, processed = 0, 0
    stride = max(1, round(fps/c.analysis_fps))
    dt = stride/fps
    motion, groups_tracker = MotionEstimator(c), GroupTracker(c)
    temporal, events = TemporalAnalyzer(c), EventManager(c.persistence_seconds)
    frames, tracks, groups_rows, feature_rows = [], [], [], []
    last_t = 0.0
    try:
        engine = detector or YoloByteTrack(c)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            current_index = frame_index
            frame_index += 1
            if current_index % stride:
                continue
            h, w = frame.shape[:2]
            scale = min(1.0, c.max_width/w)
            # Dimensions paires nécessaires à H.264.
            width, height = max(2, int(w*scale)//2*2), max(2, int(h*scale)//2*2)
            frame = cv2.resize(frame, (width, height))
            if renderer is None:
                first_frame = frame.copy()
                renderer = Renderer(c, frame.shape)
                writer = cv2.VideoWriter(str(out/'annotated_raw.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 1/dt, (width, height))
                if not writer.isOpened():
                    raise RuntimeError("Codec vidéo MP4 indisponible.")
            t = current_index/fps
            last_t = t
            people = engine.detect(frame, current_index)
            motion.update(people, t)
            members = {p.track_id: p for p in people if p.track_id is not None}
            groups = groups_tracker.update(people, t)
            scopes = {"global": members, **{f'group:{gid}': m for gid, m in groups.items()}}
            statuses, all_features = {}, {}
            for scope, selected in scopes.items():
                raw, f = temporal.update(scope, selected, t, dt)
                status = events.update(scope, raw, t, f)
                statuses[scope], all_features[scope] = status, f
                feature_rows.append({"source_video": source_hash, "time": t, "scope": "global" if scope == "global" else "local",
                                     "group_id": None if scope == "global" else int(scope.split(':')[1]),
                                     **{name: f[name] for name in FEATURE_NAMES}, "rule_label": raw, "label": status})
            events.missing(set(scopes), t)
            for gid, selected in groups.items():
                f = all_features[f'group:{gid}']
                groups_rows.append({"time": t, "group_id": gid, "members": '|'.join(map(str, sorted(selected))),
                                    **f, "label": statuses[f'group:{gid}']})
            for p in people:
                tracks.append({"frame": current_index, "time": t, **asdict(p),
                               "group_id": next((gid for gid, m in groups.items() if p.track_id in m), None)})
            f = all_features["global"]
            frames.append({"frame": current_index, "time": t, **f, "count": len(people),
                           "tracked_count": len(members), "groups": len(groups), "label": statuses["global"]})
            writer.write(renderer.draw(frame, people, groups, statuses, t, dt))
            processed += 1
            if progress:
                progress(min(frame_index/max(total, 1), 1.0), f"{processed} images analysées · {t:.1f} s")
        if processed == 0:
            raise ValueError("La vidéo ne contient aucune image décodable.")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    duration = min(frame_index/fps, last_t+dt)
    event_list = events.finish(duration)
    renderer.save_heatmap(first_frame, out/'heatmap.png')
    codec = browser_video(out/'annotated_raw.mp4', out/'annotated.mp4')
    c.save(out/'config.json')
    pd.DataFrame(frames).to_csv(out/'metrics.csv', index=False)
    pd.DataFrame(tracks, columns=["frame", "time", "track_id", "bbox", "confidence", "x", "y", "vx", "vy", "acceleration", "motion_valid", "acceleration_valid", "group_id"]).to_csv(out/'tracks.csv', index=False)
    pd.DataFrame(groups_rows, columns=["time", "group_id", "members", "count", "mean_speed", "mean_acceleration", "alignment", "dispersion", "pair_distance", "concentration", "center_x", "center_y", "direction_radians", "cohort_count", "cohort_fraction", "distance_change", "radial_speed", "window_span", "abrupt_fraction", "label"]).to_csv(out/'groups.csv', index=False)
    pd.DataFrame(feature_rows).to_csv(out/'features.csv', index=False)
    write_json(out/'events.json', event_list)
    pd.DataFrame(event_list, columns=["scope", "group_id", "label", "start", "end", "evidence"]).to_csv(out/'events.csv', index=False)
    elapsed = time.perf_counter()-started
    versions = {}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "opencv-python", "opencv-python-headless", "ultralytics", "torch", "streamlit"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    model_path = Path(str(getattr(getattr(engine, 'model', None), 'ckpt_path', c.model)))
    warnings = []
    if total > 0 and frame_index < total-1:
        warnings.append(f"Décodage interrompu : {frame_index}/{total} images lues. Résultats partiels.")
    if engine.mode == "oracle_synthetique":
        warnings.append("Positions et identifiants injectés : ces résultats n'évaluent pas YOLO/ByteTrack.")
    summary = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(), "source_name": video.name,
               "source_sha256": source_hash, "mode": engine.mode, "model": c.model,
               "model_sha256": sha256(model_path) if engine.mode == "yolo_bytetrack" and model_path.is_file() else None,
               "config": c.to_dict(), "source_fps": fps, "analysis_fps": 1/dt, "duration_seconds": duration,
               "sampled_frames": processed, "decoded_frames": frame_index, "max_count": max(f["count"] for f in frames),
               "unique_tracks": len({p["track_id"] for p in tracks if p["track_id"] is not None}),
               "events_count": len(event_list), "label_distribution": dict(Counter(f["label"] for f in frames)),
               "elapsed_seconds": elapsed, "processed_fps": processed/elapsed, "video_codec": codec,
               "environment": {"python": platform.python_version(), "platform": platform.platform(), "packages": versions},
               "warnings": warnings, "events": event_list}
    write_json(out/'summary.json', summary)
    write_json(out/'results.json', {"summary": summary, "frames": frames, "groups": groups_rows, "tracks": tracks})
    with zipfile.ZipFile(out/'exports.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.iterdir()):
            if path.is_file() and path.name != 'exports.zip':
                archive.write(path, path.name)
    if progress:
        progress(1.0, "Analyse terminée")
    return summary
