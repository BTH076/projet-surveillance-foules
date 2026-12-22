"""Évaluation temporelle et outils géométriques. Aucune vérité terrain inventée."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import accuracy_score, adjusted_rand_score, classification_report, confusion_matrix, mean_absolute_error
from .pipeline import write_json


def iou_matrix(predictions, ground_truth):
    a = np.asarray(predictions, dtype=float).reshape(-1, 4)
    b = np.asarray(ground_truth, dtype=float).reshape(-1, 4)
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.maximum(hi-lo, 0), axis=2)
    aa = np.prod(np.maximum(a[:, 2:]-a[:, :2], 0), axis=1)
    bb = np.prod(np.maximum(b[:, 2:]-b[:, :2], 0), axis=1)
    return inter/np.maximum(aa[:, None]+bb[None, :]-inter, 1e-12)


def match_boxes(predictions, ground_truth, threshold=0.5):
    overlaps = iou_matrix(predictions, ground_truth)
    if not overlaps.size:
        return []
    # Priorité au nombre de correspondances valides, puis à leur IoU.
    score = (overlaps >= threshold).astype(float)*1000+overlaps
    rows, cols = linear_sum_assignment(-score)
    return [(int(i), int(j)) for i, j in zip(rows, cols) if overlaps[i, j] >= threshold]


def detection_scores(predictions, truth, threshold=0.5):
    matched = match_boxes(predictions, truth, threshold)
    tp = len(matched)
    return {"tp": tp, "fp": len(predictions)-tp, "fn": len(truth)-tp,
            "precision": tp/max(len(predictions), 1), "recall": tp/max(len(truth), 1)}


def evaluate_annotations(runs, annotations, output):
    """Annotations à intervalles demi-ouverts [start,end[, évaluées aux instants échantillonnés.

    Pour le niveau local, group_id est l'ID prédit associé manuellement à la vidéo annotée.
    Les groupes absents sont pénalisés comme indéterminés.
    """
    ann = pd.read_csv(annotations)
    required = {"source_video", "scope", "group_id", "start", "end", "label"}
    if not required <= set(ann.columns):
        raise ValueError(f"Colonnes d'annotation manquantes : {required-set(ann.columns)}")
    if ann.empty or not ((ann.start >= 0) & (ann.end > ann.start)).all():
        raise ValueError("Intervalles d'annotation vides ou invalides.")
    if not ann.scope.isin(['global', 'local']).all():
        raise ValueError("scope doit être global ou local.")
    if ann.loc[ann.scope == 'local', 'group_id'].isna().any():
        raise ValueError("group_id requis pour les annotations locales.")
    from .analysis import LABELS
    if not ann.label.isin(LABELS).all():
        raise ValueError("Classe d'annotation inconnue.")
    # Rejeter les annotations contradictoires ou qui se chevauchent.
    for _, subset in ann.fillna({'group_id': -1}).groupby(['source_video', 'scope', 'group_id']):
        rows = subset.sort_values('start')
        if any(b < a for a, b in zip(rows.end.iloc[:-1], rows.start.iloc[1:])):
            raise ValueError("Des annotations se chevauchent pour une même entité.")
    records = []
    for source, selected in ann.groupby('source_video'):
        directory = Path(runs)/str(source)
        metrics = pd.read_csv(directory/'metrics.csv')
        groups = pd.read_csv(directory/'groups.csv')
        for row in selected.itertuples():
            times = metrics.loc[(metrics.time >= row.start) & (metrics.time < row.end), 'time']
            if times.empty:
                raise ValueError(f"Aucun instant analysé pour {source} [{row.start}, {row.end}[.")
            if row.scope == 'global':
                predicted = metrics.set_index('time').label
            else:
                predicted = groups.loc[groups.group_id == row.group_id].set_index('time').label
            for t in times:
                records.append({"source_video": source, "scope": row.scope, "group_id": row.group_id,
                                "time": t, "truth": row.label, "prediction": predicted.get(t, 'indetermine')})
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(records)
    table.to_csv(out/'predictions.csv', index=False)
    report = {"protocol": "Classification aux instants annotés, après stabilisation ; échantillons temporels corrélés.",
              "annotation_file": str(Path(annotations).name), "levels": {}}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for scope, rows in table.groupby('scope'):
        labels = sorted(set(rows.truth) | set(rows.prediction))
        scores = classification_report(rows.truth, rows.prediction, labels=labels, output_dict=True, zero_division=0)
        cm = confusion_matrix(rows.truth, rows.prediction, labels=labels)
        report['levels'][scope] = {"n": len(rows), "accuracy": accuracy_score(rows.truth, rows.prediction),
                                   "labels": labels, "report": scores, "confusion_matrix": cm.tolist()}
        pd.DataFrame(scores).T.to_csv(out/f'{scope}_scores.csv')
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.imshow(cm, cmap='Blues')
        ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels, yticklabels=labels,
               xlabel='Prédiction', ylabel='Annotation', title=f'Évaluation {scope} — corpus synthétique / oracle')
        plt.setp(ax.get_xticklabels(), rotation=35, ha='right')
        for (i, j), n in np.ndenumerate(cm):
            ax.text(j, i, str(n), ha='center', va='center', color='white' if n > cm.max()/2 else 'black')
        fig.tight_layout()
        fig.savefig(out/f'{scope}_confusion.png', dpi=160)
        plt.close(fig)
    write_json(out/'report.json', report)
    return report


def evaluate_boxes(predictions, truth, output, threshold=0.5):
    """CSV frame,track_id,x1,y1,x2,y2[,group_id] ; ID de vérité terrain distinct des ID prédits.

    Les frames évaluées sont celles explicitement présentes dans truth.
    Une frame vide doit porter une ligne avec bbox et track_id vides.
    """
    pred, gt = pd.read_csv(predictions), pd.read_csv(truth)
    cols = ['frame', 'track_id', 'x1', 'y1', 'x2', 'y2']
    for df in (pred, gt):
        if not set(cols) <= set(df.columns):
            raise ValueError(f"Colonnes requises : {cols}")
    tp = fp = fn = switches = comparisons = 0
    last_ids, true_counts, pred_counts, ari = {}, [], [], []
    for frame in sorted(gt.frame.unique()):
        a = pred[pred.frame == frame].dropna(subset=['x1', 'y1', 'x2', 'y2'])
        b = gt[gt.frame == frame].dropna(subset=['x1', 'y1', 'x2', 'y2'])
        matches = match_boxes(a[['x1', 'y1', 'x2', 'y2']], b[['x1', 'y1', 'x2', 'y2']], threshold)
        tp += len(matches); fp += len(a)-len(matches); fn += len(b)-len(matches)
        true_counts.append(len(b)); pred_counts.append(len(a))
        for i, j in matches:
            pi, gi = a.iloc[i].track_id, b.iloc[j].track_id
            if pd.isna(pi) or pd.isna(gi):
                continue
            if gi in last_ids:
                comparisons += 1
                switches += int(last_ids[gi] != pi)
            last_ids[gi] = pi
        if len(matches) >= 2 and 'group_id' in a and 'group_id' in b:
            a_ids = [a.iloc[i].group_id for i, j in matches]
            b_ids = [b.iloc[j].group_id for i, j in matches]
            if not any(pd.isna(x) for x in a_ids+b_ids):
                ari.append(adjusted_rand_score(b_ids, a_ids))
    if not true_counts:
        raise ValueError("Aucune image annotée.")
    report = {"frames": len(true_counts), "iou_threshold": threshold, "tp": tp, "fp": fp, "fn": fn,
              "precision": tp/max(1, tp+fp), "recall": tp/max(1, tp+fn),
              "count_mae": mean_absolute_error(true_counts, pred_counts), "id_switches": switches,
              "id_comparisons": comparisons, "group_ari_mean": float(np.mean(ari)) if ari else None,
              "limits": "Stabilité des ID simplifiée, pas IDF1/MOTA. mAP non calculée. ARI sur détections appariées uniquement."}
    write_json(output, report)
    return report
