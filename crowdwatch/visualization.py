"""Rendu des détections, groupes, trajectoires et occupation relative."""
from collections import defaultdict, deque
import shutil
import subprocess
from pathlib import Path
import cv2
import numpy as np

PALETTE = [(175, 203, 45), (105, 166, 255), (226, 124, 180), (68, 219, 247), (183, 139, 104)]


class Renderer:
    def __init__(self, config, shape):
        self.config = config
        self.paths = defaultdict(lambda: deque(maxlen=150))
        self.last_seen = {}
        self.heat = np.zeros(shape[:2], dtype=np.float32)

    def draw(self, frame, people, groups, statuses, time, dt):
        image = frame.copy()
        h, w = frame.shape[:2]
        membership = {pid: gid for gid, members in groups.items() for pid in members}
        for p in people:
            x, y = int(np.clip(p.x*w, 0, w-1)), int(np.clip(p.y*h, 0, h-1))
            self.heat[y, x] += dt
            gid = membership.get(p.track_id)
            color = PALETTE[(gid-1) % len(PALETTE)] if gid is not None else (170, 180, 192)
            a, b, c, d = map(int, p.bbox)
            cv2.rectangle(image, (a, b), (c, d), color, 1)
            tag = f'#{p.track_id}' if p.track_id is not None else 'en attente'
            cv2.putText(image, f'{tag} {p.confidence:.2f}', (a, max(12, b-4)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
            if p.track_id is not None:
                if time-self.last_seen.get(p.track_id, time) > self.config.track_gap_seconds:
                    self.paths[p.track_id].clear()
                self.paths[p.track_id].append((x, y))
                self.last_seen[p.track_id] = time
                if self.config.draw_trajectories and len(self.paths[p.track_id]) > 1:
                    cv2.polylines(image, [np.array(self.paths[p.track_id], np.int32)], False, color, 1)
        for pid in list(self.paths):
            if time-self.last_seen[pid] > self.config.track_gap_seconds:
                del self.paths[pid]
                del self.last_seen[pid]
        for gid, members in groups.items():
            points = np.array([[p.x*w, p.y*h] for p in members.values()], dtype=np.int32)
            color = PALETTE[(gid-1) % len(PALETTE)]
            if len(points) >= 3:
                cv2.polylines(image, [cv2.convexHull(points)], True, color, 2)
            center = tuple(np.mean(points, axis=0).astype(int))
            cv2.putText(image, f'G{gid} ({len(members)}) {statuses.get(f"group:{gid}", "indetermine")}',
                        (max(0, center[0]-60), max(30, center[1]+25)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
        cv2.rectangle(image, (0, 0), (w, 27), (17, 28, 45), -1)
        cv2.putText(image, f'{time:06.1f}s | {len(people)} personnes | {len(groups)} groupes | {statuses.get("global", "indetermine")}',
                    (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (225, 236, 246), 1, cv2.LINE_AA)
        return image

    def save_heatmap(self, background, path):
        heat = cv2.GaussianBlur(self.heat, (0, 0), sigmaX=max(4, background.shape[1]/100))
        normalized = heat/max(float(heat.max()), 1e-9)
        colors = cv2.applyColorMap((normalized*255).astype(np.uint8), cv2.COLORMAP_TURBO)
        alpha = (normalized*0.8)[..., None]
        output = (background*(1-alpha)+colors*alpha).astype(np.uint8)
        if not cv2.imwrite(str(path), output):
            raise RuntimeError("Impossible d'écrire la carte de chaleur.")
        np.save(Path(path).with_suffix('.npy'), self.heat)


def browser_video(source, target):
    """H.264 pour Streamlit ; garde un MP4 OpenCV si ffmpeg n'est pas présent."""
    if shutil.which("ffmpeg"):
        result = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(source),
                                 "-an", "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
                                 "-movflags", "+faststart", str(target)], capture_output=True, text=True)
        if result.returncode == 0:
            Path(source).unlink()
            return "h264"
    Path(source).replace(target)
    return "mp4v (compatibilité navigateur variable ; installer ffmpeg)"
