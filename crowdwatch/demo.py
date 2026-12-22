"""Petit corpus synthétique reproductible, sans personnes réelles."""
import json
import math
from pathlib import Path
import cv2
import numpy as np
from .pipeline import write_json
from .visualization import browser_video

SCENARIOS = ["regroupement", "dispersion", "congestion", "normal", "mixte", "vide"]


def positions(scenario, t, duration):
    phase = t/duration
    if scenario == 'vide':
        return []
    groups = [(0.5, 0.57, 8, 0.13, "normal")]
    if scenario == 'regroupement':
        groups = [(0.5, 0.57, 8, 0.18-0.105*phase, scenario)]
    if scenario == 'dispersion':
        groups = [(0.5, 0.57, 8, 0.075+0.105*phase, scenario)]
    if scenario == 'congestion':
        groups = [(0.5, 0.57, 8, 0.018, scenario)]
    if scenario == 'mixte':
        groups = [(0.25, 0.57, 5, 0.11-0.065*phase, 'regroupement'),
                  (0.75, 0.57, 5, 0.045+0.065*phase, 'dispersion')]
    persons, tid = [], 1
    for group_index, (cx, cy, n, radius, label) in enumerate(groups, start=1):
        for k in range(n):
            angle = k*2*math.pi/n
            x, y = cx+radius*math.cos(angle), cy+radius*math.sin(angle)
            persons.append({"id": tid, "x": x, "y": y, "group": group_index, "label": label})
            tid += 1
    return persons


def generate_corpus(output, seconds=12.0, fps=10):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    annotations = []
    for scenario in SCENARIOS:
        path = out/f'{scenario}.mp4'
        raw = out/f'{scenario}_raw.mp4'
        writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*'mp4v'), fps, (640, 360))
        if not writer.isOpened():
            raise RuntimeError("Écriture du corpus impossible.")
        frames = {}
        for frame_index in range(round(seconds*fps)):
            t = frame_index/fps
            frame = np.full((360, 640, 3), (32, 24, 16), np.uint8)
            for x in range(0, 640, 40):
                cv2.line(frame, (x, 35), (x, 360), (49, 42, 31), 1)
            for y in range(40, 360, 40):
                cv2.line(frame, (0, y), (640, y), (49, 42, 31), 1)
            cv2.putText(frame, f'SYNTHETIQUE - {scenario} - {t:04.1f}s', (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (215, 232, 245), 1)
            people = positions(scenario, t, seconds)
            frames[str(frame_index)] = people
            for p in people:
                x, y = int(p['x']*640), int(p['y']*360)
                color = (185, 207, 45) if p['group'] == 1 else (105, 166, 255)
                cv2.circle(frame, (x, y-20), 4, color, -1)
                cv2.line(frame, (x, y-16), (x, y-5), color, 3)
                cv2.line(frame, (x, y-6), (x-4, y), color, 2)
                cv2.line(frame, (x, y-6), (x+4, y), color, 2)
            writer.write(frame)
        writer.release()
        browser_video(raw, path)
        write_json(out/f'{scenario}.tracks.json', {"description": "Oracle de positions et identifiants ; ne valide pas la vision.", "frames": frames})
        label = 'normal' if scenario in ('normal', 'mixte') else ('indetermine' if scenario == 'vide' else scenario)
        # Évaluation après la période minimale d'observation et de stabilisation.
        annotations.append({"source_video": scenario, "scope": "global", "group_id": None,
                            "start": 5.0, "end": seconds, "label": label})
        if scenario not in ('vide', 'mixte'):
            annotations.append({"source_video": scenario, "scope": "local", "group_id": 1,
                                "start": 5.0, "end": seconds, "label": label})
        if scenario == 'mixte':
            for gid, label in [(1, 'regroupement'), (2, 'dispersion')]:
                annotations.append({"source_video": scenario, "scope": "local", "group_id": gid,
                                    "start": 5.0, "end": seconds, "label": label})
        manifest.append({"source_video": scenario, "video": path.name, "oracle": f'{scenario}.tracks.json',
                         "synthetic": True, "seconds": seconds, "fps": fps})
    write_json(out/'manifest.json', manifest)
    import pandas as pd
    pd.DataFrame(annotations).to_csv(out/'annotations.csv', index=False)
    (out/'README.md').write_text('''# Corpus de démonstration synthétique

Six séquences géométriques générées sans personnes réelles. Les positions, IDs et
groupes attendus sont connus. Le mode oracle remplace YOLO et ByteTrack et teste
uniquement les mesures, le clustering, les règles et les exports.
Les annotations décrivent le scénario entre 5 et 12 s, après échauffement.
Le scénario mixte attend deux événements locaux et une dynamique globale normale.
Ce corpus n'est pas le corpus réel de 40 à 60 extraits prévu dans le cahier des charges.
Ne pas présenter ses scores comme des performances sur PETS, MOT17 ou UMN.
Licence des éléments synthétiques créés ici : MIT.
''', encoding='utf-8')
    return manifest
