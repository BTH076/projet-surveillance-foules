"""Mesures normalisées, groupes persistants et règles sur fenêtres temporelles."""
from collections import deque
import math
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist
from sklearn.cluster import DBSCAN
from .types import Snapshot

FEATURE_NAMES = ["count", "cohort_count", "cohort_fraction", "mean_speed", "mean_acceleration",
                 "abrupt_fraction", "alignment", "dispersion", "pair_distance", "concentration",
                 "distance_change", "radial_speed", "window_span"]
LABELS = ["regroupement", "dispersion", "congestion", "flux_coherent", "mouvement_brusque", "normal", "indetermine"]


class MotionEstimator:
    def __init__(self, config):
        self.config = config
        self.previous = {}

    def update(self, people, t):
        self.previous = {k: v for k, v in self.previous.items() if t-v[0] <= self.config.track_gap_seconds}
        for p in people:
            if p.track_id is None:
                continue
            old = self.previous.get(p.track_id)
            if old is not None and 0 < t-old[0] <= self.config.track_gap_seconds:
                dt = t-old[0]
                p.vx, p.vy = (p.x-old[1])/dt, (p.y-old[2])/dt
                p.motion_valid = True
                if old[5]:
                    p.acceleration = math.hypot(p.vx-old[3], p.vy-old[4])/dt
                    p.acceleration_valid = True
            self.previous[p.track_id] = (t, p.x, p.y, p.vx, p.vy, p.motion_valid)


class GroupTracker:
    """DBSCAN puis affectation un-à-un ; plus grande continuité lors de fusions/scissions."""
    def __init__(self, config):
        self.config, self.previous, self.next_id = config, {}, 1

    def update(self, people, t):
        active = [p for p in people if p.track_id is not None]
        self.previous = {gid: g for gid, g in self.previous.items() if t-g["time"] <= self.config.group_gap_seconds}
        if not active:
            return {}
        points = np.array([[p.x, p.y, p.vx*self.config.motion_weight, p.vy*self.config.motion_weight] for p in active])
        labels = DBSCAN(eps=self.config.group_eps, min_samples=self.config.group_min_samples).fit_predict(points)
        clusters = [{p.track_id: p for p, label in zip(active, labels) if label == n} for n in sorted(set(labels)-{-1})]
        previous_ids = list(self.previous)
        assignments = {}
        if clusters and previous_ids:
            scores = np.zeros((len(previous_ids), len(clusters)))
            for i, gid in enumerate(previous_ids):
                old = self.previous[gid]
                for j, members in enumerate(clusters):
                    new_ids = set(members)
                    overlap = len(new_ids & old["ids"])/len(new_ids | old["ids"])
                    center = np.mean([[p.x, p.y] for p in members.values()], axis=0)
                    dist = np.linalg.norm(center-old["center"])
                    # Pas d'association uniquement géométrique : réduit les échanges d'ID entre groupes.
                    if overlap >= 0.2 and dist <= self.config.group_eps*3:
                        scores[i, j] = overlap + max(0, 1-dist)/100
            rows, cols = linear_sum_assignment(-scores)
            assignments = {j: previous_ids[i] for i, j in zip(rows, cols) if scores[i, j] > 0}
        groups = {}
        for j, members in enumerate(clusters):
            gid = assignments.get(j)
            if gid is None:
                gid, self.next_id = self.next_id, self.next_id+1
            groups[gid] = members
            self.previous[gid] = {"ids": set(members), "center": np.mean([[p.x, p.y] for p in members.values()], axis=0), "time": t}
        return groups


def geometry(points):
    if len(points) < 2:
        return 0.0, 0.0
    xy = np.asarray(points)
    return float(np.linalg.norm(xy-xy.mean(axis=0), axis=1).mean()), float(pdist(xy).mean())


def instantaneous(people):
    n = len(people)
    if not n:
        return {"count": 0, "mean_speed": 0.0, "mean_acceleration": 0.0, "alignment": 0.0,
                "dispersion": 0.0, "pair_distance": 0.0, "concentration": 0.0,
                "center_x": None, "center_y": None, "direction_radians": None}
    xy = np.array([[p.x, p.y] for p in people])
    valid = [p for p in people if p.motion_valid]
    v = np.array([[p.vx, p.vy] for p in valid]).reshape(-1, 2)
    speed = np.linalg.norm(v, axis=1)
    moving = v[speed > 0.001]
    alignment = float(np.linalg.norm((moving/np.linalg.norm(moving, axis=1)[:, None]).mean(axis=0))) if len(moving) else 0.0
    dispersion, pair = geometry(xy)
    extent = np.ptp(xy, axis=0)
    area = max(float(extent[0]*extent[1]), 0.01)
    mean_v = v.mean(axis=0) if len(v) else np.zeros(2)
    accels = [p.acceleration for p in people if p.acceleration_valid]
    return {"count": n, "mean_speed": float(speed.mean()) if len(speed) else 0.0,
            "mean_acceleration": float(np.mean(accels)) if accels else 0.0,
            "alignment": alignment, "dispersion": dispersion, "pair_distance": pair,
            "concentration": n/area, "center_x": float(xy[:, 0].mean()), "center_y": float(xy[:, 1].mean()),
            "direction_radians": float(np.arctan2(mean_v[1], mean_v[0])) if np.linalg.norm(mean_v) > 0.001 else None}


class TemporalAnalyzer:
    def __init__(self, config):
        self.config, self.history = config, {}

    def update(self, scope, members, t, sample_dt):
        c = self.config
        hist = self.history.setdefault(scope, deque())
        f = instantaneous(list(members.values()))
        hist.append(Snapshot(t, dict(members), f))
        while hist and hist[0].time < t-c.window_seconds-1e-6:
            hist.popleft()
        for key in list(self.history):
            if key != scope and self.history[key] and t-self.history[key][-1].time > c.group_gap_seconds:
                del self.history[key]
        # Le même ensemble de personnes aux deux bouts évite un changement de dispersion
        # artificiel causé par des entrées/sorties du champ ou du groupe.
        first = hist[0]
        stable = set(first.people) & set(members)
        span = t-first.time
        cohort_fraction = len(stable)/max(1, len(first.people), len(members))
        change = radial = 0.0
        if len(stable) >= 2 and span > 0:
            ids = sorted(stable)
            a = np.array([[first.people[i].x, first.people[i].y] for i in ids])
            b = np.array([[members[i].x, members[i].y] for i in ids])
            da, db = geometry(a)[1], geometry(b)[1]
            change = (db-da)/max(da, 0.01)
            radial = (geometry(b)[0]-geometry(a)[0])/span
        accel_people = [p for p in members.values() if p.acceleration_valid]
        abrupt_fraction = sum(p.acceleration >= c.abrupt_acceleration for p in accel_people)/max(len(members), 1)
        # Moyennes temporelles pour congestion/flux ; accélération collective maximale récente.
        for name in ("mean_speed", "mean_acceleration", "alignment", "concentration"):
            values = [s.features[name] for s in hist if s.features["count"] >= c.min_people]
            if values:
                f[name] = float(np.mean(values))
        f.update(cohort_count=len(stable), cohort_fraction=cohort_fraction, distance_change=float(change),
                 radial_speed=float(radial), window_span=span, abrupt_fraction=float(abrupt_fraction))
        enough = (span >= c.window_seconds-sample_dt-1e-6 and len(hist) >= 3 and
                  len(stable) >= c.min_people and cohort_fraction >= c.min_cohort_fraction)
        # Une interruption importante ne doit pas être traitée comme une fenêtre continue.
        enough = enough and all(b.time-a.time <= c.track_gap_seconds+1e-6 for a, b in zip(hist, list(hist)[1:]))
        label = "indetermine"
        if enough:
            label = classify(f, c)
        return label, f


def classify(f, c):
    if f["count"] >= c.congestion_min_people and f["concentration"] >= c.congestion_density and f["mean_speed"] <= c.congestion_speed:
        return "congestion"
    if c.enable_optional_behaviors and f["abrupt_fraction"] >= c.abrupt_fraction:
        return "mouvement_brusque"
    if f["distance_change"] <= -c.distance_change_threshold and f["radial_speed"] <= -c.radial_speed_threshold:
        return "regroupement"
    if f["distance_change"] >= c.distance_change_threshold and f["radial_speed"] >= c.radial_speed_threshold:
        return "dispersion"
    if c.enable_optional_behaviors and f["mean_speed"] >= c.coherent_speed and f["alignment"] >= c.coherent_alignment:
        return "flux_coherent"
    return "normal"
