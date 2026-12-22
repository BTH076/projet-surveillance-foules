# CrowdWatch — Surveillance intelligente des foules

Prototype académique conforme à l'architecture du cahier des charges FSSM / Master IA :
Python, OpenCV, YOLO préentraîné, ByteTrack, DBSCAN, règles temporelles et Streamlit.
Analyse globale indépendante de l'analyse locale de chaque groupe.

## Démarrage

Python **3.10 à 3.12** conseillé ; validation effectuée avec Python 3.12 sur Linux.
Depuis le dossier décompressé :

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell : .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# CPU : installer PyTorch en premier pour éviter les paquets CUDA volumineux.
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
streamlit run app.py
```

Ouvrir **http://localhost:8501**. Les six démonstrations et leurs résultats sont inclus :
la scène mixte apparaît immédiatement. Choisir « Votre vidéo », importer un MP4/AVI,
régler les paramètres puis cliquer sur « Lancer l'analyse » pour utiliser YOLO et ByteTrack.
Le modèle `yolov8n.pt` est inclus à la racine ; s'il est absent, Ultralytics le télécharge.
Sur GPU, installer une version de PyTorch adaptée via https://pytorch.org/get-started/locally/
et choisir CUDA 0 dans les réglages avancés.

**FFmpeg recommandé** pour les vidéos H.264 lisibles dans le navigateur :
Ubuntu/Debian : `sudo apt install ffmpeg` ; macOS : `brew install ffmpeg` ;
Windows : `winget install Gyan.FFmpeg` puis rouvrir le terminal.
Sans FFmpeg, les exports MP4 OpenCV restent disponibles mais leur lecture intégrée
peut dépendre du navigateur. Sur Linux minimal, OpenCV peut demander `libgl1` et `libglib2.0-0`.

### Mode démonstration sans PyTorch

```bash
python -m pip install -e .
streamlit run app.py
```

Ce mode fonctionne avec les données fournies ; il ne réalise pas de détection réelle.

## Fonctions

- Import MP4/AVI, résolution et fréquence d'analyse modifiables.
- YOLO : boîtes et confiance ; ByteTrack : identifiants et trajectoires temporaires.
- Comptage des boîtes visibles ; nombre de pistes confirmées enregistré séparément.
- DBSCAN spatial, option de similarité de mouvement, association temporelle des groupes.
- Taille, centre, dispersion, distances moyennes, vitesse, accélération et directions.
- Regroupement, dispersion et congestion sur fenêtres de 3 à 5 s ; situations normale et indéterminée.
- Extensions : flux cohérent et mouvement brusque collectif, activables séparément.
- Niveau global calculé indépendamment ; plusieurs événements locaux simultanés.
- Stabilisation des décisions et événements horodatés avec mesures explicatives.
- Vidéo annotée, carte d'occupation, courbes, trajectoires et statistiques par groupe.
- Annotation d'intervalles dans l'interface ; exports JSON, CSV, MP4 et ZIP.
- Évaluation globale/locale, précision/rappel des boîtes, MAE du comptage, changements d'ID et ARI des groupes.
- Comparaison Random Forest optionnelle avec validation croisée par vidéo source.

## Commandes utiles

```bash
# Pipeline réel ; le dossier de sortie doit être vide ou inexistant.
python -m crowdwatch.cli analyze ma_video.mp4 --output runs/essai_01

# Exemple de paramètres modifiables ; --config attend du JSON.
python -m crowdwatch.cli analyze ma_video.avi --output runs/essai_02 --config configs/default.json

# Régénérer le corpus et les résultats dans de nouveaux dossiers.
python -m crowdwatch.cli demo --corpus data/demo_new --output results/demo_new

# Évaluer les comportements avec des annotations indépendantes.
python -m crowdwatch.cli evaluate --runs results/demo --annotations data/demo/annotations.csv --output results/evaluation_new

# Test technique du vrai modèle sur une image publique répétée.
python scripts/smoke_vision.py --output results/smoke_new

# Mesures sur boîtes annotées, aux mêmes dimensions que les prédictions.
python -m crowdwatch.cli evaluate-boxes --predictions predictions.csv --truth annotations_boites.csv --output resultats_boites.json

# Comparaison scientifique optionnelle sur des caractéristiques annotées.
python -m crowdwatch.cli compare-ml corpus_caracteristiques.csv --output results/rf_new

# Tests
python -m pip install -e '.[dev]'
python -m pytest -q
```

`python scripts/experiments.py` reproduit les trois études de sensibilité dans
`results/ablations/`. Déplacer ce dossier avant de relancer : le programme préserve
les résultats existants. `python scripts/build_documents.py` régénère le rapport PDF
et la présentation PPTX après `python -m pip install -e '.[docs]'`.

## Organisation

```text
app.py                   Tableau de bord Streamlit
crowdwatch/              Modules Python documentés et CLI
configs/default.json     Paramètres expérimentaux
data/demo/               6 vidéos synthétiques, trajectoires oracle et annotations
data/real_smoke/         4 boîtes manuelles d'une image publique et provenance
results/demo/            Exports complets des 6 scénarios et matrices de confusion
results/ablations/       Échecs contrôlés : DBSCAN et seuils inadaptés
results/comparison.csv   Tableau comparatif effectivement calculé
results/yolo_smoke.json Contrôle technique YOLO/ByteTrack, avec échec de détection
docs/                    Architecture, protocole, rapport, présentation et validation
scripts/                 Reproduction des expériences, du test réel et des documents
tests/                   Tests temporels, exports, erreurs et séparation des vidéos ML
yolov8n.pt               Poids préentraînés Ultralytics
```

## Résultats et portée scientifique

Le corpus joint contient **six scènes synthétiques de 12 secondes**, avec positions
et identifiants connus. Le mode oracle remplace YOLO et ByteTrack : les scores élevés
sur ces scènes vérifient les règles et les exports, **pas les performances sur une foule réelle**.
Les ablations montrent les erreurs quand les paramètres ne conviennent pas.
Un contrôle sur une image réelle annotée manuellement teste la détection ; l'image
répétée sert uniquement à vérifier l'intégration du suivi.

Le corpus réel de 40 à 60 extraits PETS/MOT17/UMN, l'annotation indépendante des
comportements et l'évaluation du suivi en mouvement restent à constituer. Aucune
précision sur ces bases, mAP ou IDF1 n'est revendiquée. Random Forest est implémenté
et testé mais aucun modèle n'est présenté comme validé sur un corpus réel.
Voir `docs/RAPPORT.md`, `docs/PROTOCOLE.md` et `docs/VALIDATION.md`.

## Mesures, confidentialité et limites

Les positions sont les pieds des boîtes, en coordonnées x/largeur et y/hauteur.
Les vitesses sont des distances normalisées par seconde. La concentration est
`effectif / max(aire du rectangle des positions, 0.01)` ; ce n'est pas une densité
en personnes/m². Une homographie et une calibration seraient nécessaires pour cela.
Les seuils sont heuristiques, sensibles à la perspective, aux occultations et à la caméra.
ByteTrack fournit des ID temporaires ; les passages prolongés hors champ peuvent les changer.
Les fusions/scissions de groupes sont traitées par association un-à-un simplifiée.

Aucune reconnaissance faciale, aucun nom, émotion ou intention inférée. Les alertes
sont des indications expérimentales ; aucune intervention automatique. Les vidéos
importées et les résultats restent sur la machine qui exécute Streamlit. Effacer
`runs/` pour les supprimer. L'application locale n'a pas d'authentification et doit
être adaptée avant une exposition sur Internet. Les longues vidéos consomment
de la mémoire puisque les tables d'exports sont conservées jusqu'à la fin du traitement.

## Licence et références

Code livré sous **AGPL-3.0-or-later**, cohérent avec Ultralytics et ses poids.
Voir `LICENSE` et `THIRD_PARTY.md`. La distribution scientifique et l'utilisation
des bases réelles doivent respecter leurs conditions propres.
Les versions réellement utilisées sont dans les `summary.json` et
`docs/versions_testees.json` ; les empreintes SHA-256 assurent la provenance des modèles et vidéos.

Pour reconstruire une archive complète : `python scripts/package_project.py`.
Le ZIP contient sources, modèle, données et documents, en excluant les vidéos importées,
les environnements Python et les caches. Un manifeste SHA-256 permet d'en vérifier le contenu.
