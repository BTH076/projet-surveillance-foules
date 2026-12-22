"""Comparaison optionnelle Random Forest, séparation stricte par vidéo source."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from .analysis import FEATURE_NAMES, LABELS
from .pipeline import write_json


def compare_random_forest(csv, output, seed=42):
    """CSV issu d'annotations HUMAINES : source_video,scope,label et FEATURE_NAMES.

    Ne jamais remplacer label par rule_label pour revendiquer une validation indépendante.
    Tous les extraits d'une même vidéo originale partagent source_video.
    """
    df = pd.read_csv(csv)
    required = set(FEATURE_NAMES) | {'source_video', 'scope', 'label'}
    if not required <= set(df.columns):
        raise ValueError(f"Colonnes manquantes : {required-set(df.columns)}")
    if df[list(required)].isna().any().any():
        raise ValueError("Données manquantes dans le corpus d'entraînement.")
    if not df.scope.isin(['global', 'local']).all() or not df.label.isin(LABELS).all():
        raise ValueError("Scope ou label invalide.")
    if not np.isfinite(df[FEATURE_NAMES].to_numpy(dtype=float)).all():
        raise ValueError("Caractéristiques non finies.")
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    report = {"seed": seed, "protocol": "Validation croisée StratifiedGroupKFold à 3 plis par vidéo originale.", "levels": {}}
    for scope, data in df.groupby('scope'):
        groups_per_class = data.groupby('label').source_video.nunique()
        if len(groups_per_class) < 2 or (groups_per_class < 3).any():
            raise ValueError(f"{scope} : au moins 2 classes, chacune présente dans au moins 3 vidéos sources, sont requises.")
        x, y = data[FEATURE_NAMES], data.label
        predictions = pd.Series(index=data.index, dtype=object)
        splits = []
        importances = []
        for fold, (train, test) in enumerate(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed).split(x, y, data.source_video)):
            train_groups, test_groups = set(data.iloc[train].source_video), set(data.iloc[test].source_video)
            assert not train_groups & test_groups
            if set(y.iloc[test])-set(y.iloc[train]):
                raise ValueError("Un pli ne contient pas toutes les classes d'évaluation à l'entraînement ; enrichir le corpus.")
            model = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight='balanced', random_state=seed, n_jobs=-1)
            model.fit(x.iloc[train], y.iloc[train])
            predictions.iloc[test] = model.predict(x.iloc[test])
            importances.append(model.feature_importances_)
            splits.append({"fold": fold, "train_sources": sorted(train_groups), "test_sources": sorted(test_groups)})
        labels = sorted(y.unique())
        comparison = {"random_forest": classification_report(y, predictions, labels=labels, output_dict=True, zero_division=0),
                      "labels": labels, "confusion_matrix": confusion_matrix(y, predictions, labels=labels).tolist(),
                      "splits": splits, "feature_importance": dict(zip(FEATURE_NAMES, np.mean(importances, axis=0).tolist()))}
        if 'rule_label' in data:
            comparison['rules'] = classification_report(y, data.rule_label, labels=labels, output_dict=True, zero_division=0)
        report['levels'][scope] = comparison
        data.assign(rf_prediction=predictions).to_csv(out/f'{scope}_predictions.csv', index=False)
    write_json(out/'rf_report.json', report)
    # Pas de pickle chargé par l'interface : aucun chargement de modèle arbitraire.
    return report
