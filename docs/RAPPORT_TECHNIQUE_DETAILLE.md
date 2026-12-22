# CrowdWatch — rapport technique détaillé

## Analyse vidéo des dynamiques collectives

**Projet de vision par ordinateur — Master Intelligence Artificielle**  
Université Cadi Ayyad · Faculté des Sciences Semlalia de Marrakech  
Version du rapport : 10 novembre 2026

### Résumé exécutif

CrowdWatch est un prototype académique qui analyse des vidéos locales de foule en
traitement différé. Son objectif est de transformer des observations visuelles en
trajectoires, groupes, mesures spatio-temporelles et événements compréhensibles.
La chaîne opérationnelle combine OpenCV, le détecteur YOLOv8n préentraîné, le
suivi ByteTrack fourni par Ultralytics, le clustering DBSCAN, des règles temporelles
et une interface Streamlit.

L'analyse du comportement est exécutée séparément sur l'ensemble des personnes
suivies et sur chacun des groupes détectés. Les catégories visées sont le
regroupement, la dispersion et la congestion. Le flux cohérent et le mouvement
brusque sont des catégories optionnelles. L'application produit une vidéo annotée,
des courbes et des exports tabulaires.

Le périmètre d'entraînement doit être interprété avec précision : YOLOv8n est utilisé
avec ses poids préentraînés et n'a pas été réentraîné sur les vidéos de ce projet.
ByteTrack suit les détections sans entraînement local. DBSCAN ne requiert pas de
phase d'entraînement. Le code propose un protocole pour entraîner et évaluer une
Random Forest sur des annotations humaines regroupées par vidéo source, mais aucun
modèle Random Forest scientifiquement évalué sur un corpus réel n'est livré.
Les résultats parfaits rapportés concernent des scénarios synthétiques où les
positions et identifiants sont fournis directement à l'analyse : ils valident les
règles et le pipeline, pas la détection visuelle en foule réelle.

## 1. Contexte, objectifs et périmètre

### 1.1 Problème traité

Une image isolée ne suffit pas pour distinguer un changement collectif d'une
configuration momentanée. CrowdWatch observe donc la position et le mouvement
de personnes suivies pendant plusieurs secondes. Il décrit des dynamiques
géométriques observables ; il ne déduit ni identité, ni émotion, ni intention, ni
cause d'un mouvement.

Le système est conçu pour l'analyse hors temps réel d'une seule vidéo, idéalement
issue d'une caméra fixe. Il accepte les fichiers MP4 et AVI. Le traitement peut être
effectué sur CPU ou sur un GPU CUDA compatible. La fréquence d'analyse, la largeur
maximale, les seuils de détection et plusieurs paramètres de regroupement sont
configurables.

### 1.2 Fonctions réalisées

- Détection de personnes et association temporelle des détections.
- Comptage des boîtes visibles et décompte séparé des pistes confirmées.
- Estimation de trajectoires, vitesses, accélérations et directions normalisées.
- Détection de groupes spatiaux et conservation simplifiée de leurs identifiants.
- Calcul de caractéristiques et classification temporelle au niveau global et local.
- Stabilisation des labels, journalisation des événements et conservation d'éléments
  explicatifs.
- Visualisation par interface web locale et export en MP4, PNG, NPY, CSV, JSON et ZIP.
- Outils d'annotation, d'évaluation de comportements, d'évaluation de boîtes et de
  comparaison Random Forest.

### 1.3 Hors périmètre et précautions

Le système ne fournit pas de géométrie calibrée de la scène, de vitesse en mètres
par seconde, de reconnaissance faciale, d'identification de personnes, de diagnostic
de panique, ni de dispositif d'intervention automatique. Ses labels sont des
indicateurs expérimentaux et nécessitent une interprétation humaine.

## 2. Architecture logicielle

### 2.1 Vue d'ensemble du pipeline

1. **Entrée** : l'interface Streamlit ou la ligne de commande désigne une vidéo
   locale MP4/AVI et une configuration.
2. **Décodage** : OpenCV lit les images, estime la fréquence source et sélectionne
   un sous-ensemble régulier d'images.
3. **Préparation** : chaque image analysée est redimensionnée sans agrandissement,
   selon la largeur maximale choisie ; les dimensions sont rendues paires pour
   faciliter l'encodage H.264.
4. **Détection et suivi** : YOLO localise la classe « personne » ; ByteTrack associe
   les boîtes entre images et fournit des identifiants temporaires.
5. **Cinématique** : le bas des boîtes est normalisé par la largeur et la hauteur ;
   les différences de positions dans le temps donnent les vitesses et accélérations.
6. **Groupes** : DBSCAN regroupe les pistes proches ; une affectation hongroise
   associe les groupes d'une image analysée à la suivante.
7. **Analyse des comportements** : mesures instantanées et mesures sur une fenêtre
   temporelle sont calculées indépendamment pour la foule entière et les groupes.
8. **Événements et rendu** : un changement de label est stabilisé ; les boîtes,
   trajectoires, groupes et statuts sont dessinés dans une vidéo.
9. **Sorties** : les tables, les métadonnées, la carte d'occupation et la vidéo
   sont enregistrées dans un dossier de résultats.

### 2.2 Rôle des modules

| Module | Responsabilité |
|---|---|
| `app.py` | Interface Streamlit : import, réglages, lancement et exploration des résultats |
| `crowdwatch/config.py` | Configuration typée, valeurs par défaut, validation et sérialisation JSON |
| `crowdwatch/detectors.py` | Adaptateurs YOLO + ByteTrack et détecteur oracle synthétique |
| `crowdwatch/analysis.py` | Estimation du mouvement, DBSCAN, suivi des groupes, caractéristiques et règles |
| `crowdwatch/events.py` | Persistance des états, confirmation et fermeture des événements |
| `crowdwatch/pipeline.py` | Orchestration commune de l'interface et de la CLI, sorties et métadonnées |
| `crowdwatch/visualization.py` | Annotation des images, carte d'occupation et conversion vidéo navigateur |
| `crowdwatch/evaluation.py` | Évaluation des labels, boîtes, comptages, ID simplifiés et groupes |
| `crowdwatch/ml.py` | Entraînement et comparaison optionnels d'une Random Forest par vidéo source |
| `crowdwatch/cli.py` | Commandes d'analyse, démonstration, évaluation et comparaison |

Cette séparation permet de tester les règles indépendamment du détecteur et d'éviter
de dupliquer l'algorithme entre l'interface et la CLI.

## 3. Données et représentations

### 3.1 Vidéos d'entrée

Le pipeline vérifie le suffixe, l'existence du fichier et l'ouverture par OpenCV.
Le temps d'une image est calculé à partir de son indice dans la vidéo source et de
la fréquence source. Le pas d'échantillonnage est
`max(1, round(fps_source / fps_cible))`. La fréquence réellement utilisée est
enregistrée, car elle peut différer légèrement de la fréquence demandée. La vidéo
annotée ne reprend pas l'audio.

### 3.2 Coordonnées et objets internes

Une personne détectée contient un identifiant de piste temporaire, une boîte
englobante, un score de confiance, une position et des champs de mouvement. La
position utilisée pour l'analyse est le point au pied de la boîte. Les coordonnées
`x` et `y` sont divisées respectivement par la largeur et la hauteur de l'image.
Elles sont ainsi indépendantes de la résolution, mais restent dépendantes de la
perspective et ne représentent pas une distance métrique.

Les boîtes sans piste confirmée restent dessinées et comptées comme détections
visibles ; elles ne participent pas aux caractéristiques nécessitant un identifiant
persistant. Les identifiants de piste peuvent changer après une occultation et ne
sont jamais des identifiants personnels.

### 3.3 Corpus de démonstration

Le corpus joint est généré par `crowdwatch/demo.py`. Il comprend six vidéos de
12 secondes, 640 × 360 pixels, à 10 images par seconde, sans personnes réelles :

| Scénario | Construction synthétique | Label global attendu |
|---|---|---|
| Regroupement | Huit positions disposées en cercle dont le rayon diminue | Regroupement |
| Dispersion | Huit positions dont le rayon augmente | Dispersion |
| Congestion | Huit positions disposées dans une zone très compacte | Congestion |
| Normal | Huit positions de rayon constant | Normal |
| Mixte | Un groupe de cinq se rapproche et un groupe de cinq s'éloigne | Normal global ; deux labels locaux opposés |
| Vide | Aucune position | Indéterminé |

Pour chaque image, un fichier JSON associé contient les positions et les
identifiants attendus. Le mode oracle lit ces annotations et les injecte dans le
pipeline à la place du détecteur et du suivi. C'est volontaire : cela isole les
mesures et les règles, mais ne représente pas une prédiction de vision par
ordinateur. La vidéo synthétique illustrée et ses trajectoires « oracle » sont
donc des données de test logiciel, pas un corpus d'entraînement réaliste.

Le rapport d'évaluation porte sur 5 à 12 secondes, après le temps minimal
d'observation. À une fréquence d'analyse de 5 images par seconde, cela représente
210 instants évalués au niveau global et 210 couples groupe/instant au niveau
local. Les observations rapprochées dans le temps ne sont pas indépendantes.

### 3.4 Données réelles

Un contrôle technique séparé utilise une image publique répétée dans une vidéo de
deux secondes. Quatre personnes ont été annotées approximativement sur la première
image. Ce test ponctuel sert à vérifier le chargement du modèle, l'appel de
ByteTrack et l'écriture des résultats ; il n'est pas une validation de suivi en
mouvement. Les jeux PETS, MOT17 et UMN sont cités comme candidats pour une étude
ultérieure et ne sont pas évalués dans le livrable.

## 4. Modèles, algorithmes et apprentissage

### 4.1 Détection : YOLOv8n

Le mode vidéo réelle utilise Ultralytics YOLO avec le modèle léger `yolov8n.pt`.
Le modèle préentraîné détecte la classe COCO numéro 0, correspondant à une
personne. Le seuil de confiance par défaut est 0,35 ; la taille d'entrée par
défaut est 640 pixels. Les poids préentraînés sont fournis à la racine du projet.
Le code sauvegarde le nom et, si disponible, l'empreinte SHA-256 du modèle pour
documenter l'exécution.

**Entraînement réalisé dans ce projet : aucun fine-tuning de YOLO.** Le projet ne
construit pas de dataset de boîtes réel ni ne calcule de mAP. Les résultats
dépendent donc du modèle préentraîné et des conditions de la vidéo : résolution,
occlusion, perspective, éclairage, taille apparente et densité.

### 4.2 Suivi : ByteTrack

Le modèle est appelé avec l'option de suivi persistante d'Ultralytics et la
configuration `bytetrack.yaml`. Le suivi associe des détections entre les images
analysées et retourne des identifiants temporaires. Les personnes sans ID confirmé
peuvent encore être affichées. Aucun jeu de trajectoires n'a été utilisé pour
entraîner ou ajuster ByteTrack dans ce projet.

### 4.3 Groupement spatial : DBSCAN

À chaque image analysée, DBSCAN reçoit, pour chaque piste confirmée, le vecteur
`[x, y, poids × vx, poids × vy]`. Le poids de mouvement est nul par défaut :
le regroupement dépend alors uniquement des positions. Le rayon `eps` par défaut
est 0,14 en coordonnées normalisées et le nombre minimal de points est 2. DBSCAN
ne requiert pas de choisir le nombre de groupes et désigne certains points comme
bruit, donc sans groupe.

Les groupes successifs sont associés par recouvrement de leurs ensembles
d'identifiants de pistes (intersection-sur-union) et proximité du centre. Une
affectation hongroise impose une association un-à-un. Lors d'une fusion ou d'une
scission, cette association simplifiée ne conserve au plus qu'un ID antérieur.
Elle ne prétend pas modéliser des liens sociaux ou une identité stable de groupe.

### 4.4 Caractéristiques spatio-temporelles

- **Centre** : moyenne des positions normalisées.
- **Dispersion** : distance moyenne des positions au centre.
- **Distance interindividuelle** : moyenne des distances entre toutes les paires.
- **Vitesse** : différence entre positions successives divisée par le temps écoulé.
- **Accélération** : variation de vitesse par unité de temps.
- **Alignement** : norme de la moyenne des directions unitaires des personnes en mouvement.
- **Concentration relative** : effectif divisé par l'aire de l'emprise rectangulaire,
  avec une aire minimale de 0,01.
- **Variation des distances** : `(distance_fin - distance_début) / max(distance_début, 0,01)`.
- **Vitesse radiale** : variation de la dispersion divisée par la durée considérée.
- **Cohorte stable** : pistes présentes aux deux extrémités de la fenêtre.

Après une interruption supérieure à une seconde par défaut, le calcul du mouvement
est réinitialisé ; cela évite de calculer une vitesse artificielle à travers une
longue absence. Les vitesses restent exprimées en unités normalisées d'image par
seconde.

### 4.5 Décisions temporelles et événements

La fenêtre vaut 4 secondes par défaut et peut être réglée entre 3 et 5 secondes.
La fenêtre est jugée suffisamment observable si elle couvre presque toute la
durée demandée, comporte au moins trois personnes et une cohorte commune suffisante
(au moins 60 % des effectifs comparés). Une continuité insuffisante produit le label
« indéterminé » plutôt qu'une conclusion fondée sur trop peu d'observations.

Les valeurs par défaut documentées sont des heuristiques, et non des seuils appris :

| Comportement | Principe opérationnel par défaut |
|---|---|
| Regroupement | Baisse des distances d'au moins 12 % et vitesse radiale ≤ −0,004 |
| Dispersion | Hausse des distances d'au moins 12 % et vitesse radiale ≥ 0,004 |
| Congestion | Au moins 4 personnes, concentration ≥ 600 et vitesse moyenne ≤ 0,025 |
| Flux cohérent (option) | Alignement ≥ 0,85 et vitesse suffisante |
| Mouvement brusque (option) | Au moins 60 % des personnes dépassent l'accélération 0,08 |

La priorité de classification est congestion, mouvement brusque optionnel,
regroupement, dispersion, flux cohérent optionnel, puis normal. Si les données
sont insuffisantes, le résultat est indéterminé. Un label candidat doit persister
0,6 seconde par défaut avant confirmation. Les événements enregistrés excluent
normal et indéterminé ; ils contiennent le périmètre global/local, le groupe,
les bornes temporelles et des caractéristiques de preuve. Le label global est
calculé sur l'ensemble des pistes et n'est pas une majorité des labels locaux.

### 4.6 Random Forest : capacité du code et état réel

Le module optionnel `crowdwatch/ml.py` peut entraîner une Random Forest sur les
caractéristiques produites par le pipeline. Il attend des labels humains
indépendants dans un CSV et une colonne identifiant la vidéo source. Pour chaque
niveau, le protocole est une validation croisée `StratifiedGroupKFold` à trois plis,
avec séparation par vidéo source, graine 42, 200 arbres, `min_samples_leaf=2`,
pondération des classes et calcul des importances des variables. Le module refuse
les jeux trop petits ou les plis où une classe manque à l'entraînement.

Ce dispositif est une fonctionnalité préparée pour une étude future, pas un modèle
prêt à l'emploi validé dans ce rapport. L'apprentissage des labels produits par les
règles puis leur réévaluation contre ces mêmes labels serait circulaire. Aucune
annotation humaine de comportements sur 40 à 60 vidéos réelles n'est livrée ; aucun
résultat scientifique Random Forest réel n'est donc revendiqué.

## 5. Interface, sorties et reproductibilité

### 5.1 Interface utilisateur

L'application Streamlit permet de choisir une démonstration synthétique ou
d'importer une vidéo, de sélectionner les paramètres, puis de lancer l'analyse.
Les onglets présentent la vidéo annotée, la carte d'occupation, les courbes de
comptage et de mouvement, les groupes, les trajectoires, les événements, les
annotations et la méthode. La sortie est créée dans un dossier `runs/` distinct.

### 5.2 Fichiers produits

| Fichier | Contenu |
|---|---|
| `annotated.mp4` | Vidéo analysée avec boîtes, IDs, groupes, trajectoires et statut |
| `heatmap.png`, `heatmap.npy` | Carte visuelle et accumulation brute des positions |
| `metrics.csv` | Comptages et caractéristiques globales par image analysée |
| `tracks.csv` | Boîtes, confiance, coordonnées, mouvement et groupe par piste |
| `groups.csv` | Statistiques et label par groupe et par instant |
| `features.csv` | Variables destinées à l'analyse ou à la comparaison ML |
| `events.csv`, `events.json` | Journal des événements et éléments explicatifs |
| `config.json` | Paramètres utilisés pour l'exécution |
| `summary.json` | Durée, fréquence, versions, empreintes, avertissements et statistiques |
| `exports.zip` | Archive des principaux résultats destinée au téléchargement |

La vidéo OpenCV intermédiaire est convertie par FFmpeg en H.264 lorsque FFmpeg et
l'encodeur requis sont disponibles. Sans FFmpeg, le fichier MP4 OpenCV est conservé ;
sa lecture intégrée peut dépendre du navigateur. Les analyses existantes ne sont
pas écrasées : le pipeline refuse un dossier de sortie déjà non vide.

### 5.3 Reproductibilité et confidentialité

Les paramètres, versions installées, empreintes de la vidéo et du modèle (si
disponibles), fréquence réellement analysée et avertissements sont sérialisés.
Le traitement des vidéos importées est local au prototype ; aucune reconnaissance
faciale n'est effectuée. Les vidéos importées et les exécutions restent dans
`runs/` jusqu'à leur suppression par l'utilisateur. L'application n'est pas conçue
pour être exposée directement à Internet.

## 6. Évaluation réalisée

### 6.1 Tests logiciels

La suite fournie couvre notamment les règles temporelles, l'observation insuffisante,
les séquences sans personne, le renouvellement des membres, les interruptions, la
stabilisation des événements, les paramètres, la chaîne vidéo et les exports, les
changements d'ID simplifiés et la séparation par vidéo source du protocole ML.
Le journal de validation du livrable indique 21 tests Python réussis, ainsi que
des essais navigateur sur les démonstrations et l'import d'une vidéo. Cette mention
décrit le journal de validation fourni et ne remplace pas une nouvelle exécution
sur chaque installation utilisateur.

### 6.2 Résultats sur le corpus synthétique

Les résultats de référence obtenus avec l'oracle donnent une exactitude et un F1
macro de 1,000 aux niveaux global et local. Ces résultats sont attendus pour des
scénarios géométriques propres dont les positions et IDs sont injectés, et doivent
être interprétés comme des contrôles de cohérence des règles et du pipeline.

| Expérience | Exactitude globale | F1 macro global | Exactitude locale | F1 macro local |
|---|---:|---:|---:|---:|
| Référence synthétique oracle | 1,000 | 1,000 | 1,000 | 1,000 |
| Rayon DBSCAN réduit à 0,02 | 1,000 | 1,000 | 0,167 | 0,200 |
| Seuil de variation des distances porté à 0,95 | 0,667 | 0,533 | 0,333 | 0,333 |
| Seuil de concentration porté à 1000 | 0,833 | 0,760 | 0,833 | 0,667 |

Les ablations modifient une famille de paramètres à la fois et montrent des
dégradations contrôlées : le clustering local est particulièrement sensible à un
rayon trop strict, tandis que des seuils de comportement trop exigeants empêchent
la reconnaissance de scénarios attendus. Ces scores n'estiment pas les performances
en conditions réelles.

### 6.3 Contrôle ponctuel de YOLO et ByteTrack

Le fichier de validation du projet décrit 20 répétitions d'une image publique,
à 10 images par seconde, soit 2 secondes de vidéo et 10 images analysées. Sur
quatre boîtes approximativement annotées à la première image, le test obtient
3 vrais positifs, 0 faux positif et 1 faux négatif au seuil IoU 0,5 : précision
1,000, rappel 0,750 et erreur absolue de comptage 1,000 sur cette image. La
personne tronquée est manquée. Cette expérience vérifie une intégration technique
sur une image répétée ; elle ne permet d'estimer ni le rappel en foule, ni la
qualité de suivi en mouvement, ni une précision statistique représentative.

## 7. Limites et risques d'interprétation

1. **Données** : l'essentiel de l'évaluation comportementale repose sur six scènes
   synthétiques ; pas de benchmark réel de foule n'est évalué.
2. **Détection** : aucun fine-tuning, aucune mAP et aucune étude par conditions
   d'éclairage, résolution, occultation ou densité ne sont fournis.
3. **Suivi** : aucune mesure standard IDF1/MOTA/TrackEval n'est rapportée ; les IDs
   peuvent être fragmentés ou échangés.
4. **Géométrie** : la perspective n'est pas compensée ; les positions et vitesses
   sont normalisées par image, non calibrées en mètres.
5. **Groupes** : DBSCAN et l'association temporelle peuvent fusionner ou fragmenter
   des groupes ; la gestion de fusions et scissions est volontairement simple.
6. **Règles** : les seuils sont heuristiques ; la concentration repose sur une
   emprise rectangulaire et peut être trompeuse pour des formes allongées.
7. **Étiquettes** : congestion, regroupement ou mouvement brusque décrivent des
   signatures géométriques observées et ne constituent pas une conclusion sur
   l'intention, le danger ou l'état émotionnel des personnes.
8. **Random Forest** : pas d'entraînement/évaluation scientifique sur labels
   indépendants réels ; les séquences temporelles voisines sont corrélées.

## 8. Suite recommandée

1. Constituer un corpus autorisé et diversifié de 40 à 60 extraits réels, avec
   provenance, droits, fréquence, caméra, conditions et séparation par vidéo
   source.
2. Annoter indépendamment les comportements globaux et locaux ; vérifier un
   sous-ensemble par deux annotateurs et documenter les désaccords.
3. Réserver les vidéos de test avant le réglage des seuils ; rapporter résultats
   par vidéo, par classe et par niveau, ainsi que le délai de confirmation.
4. Annoter les boîtes et identifiants sur plusieurs images pour mesurer détection,
   comptage et suivi avec des métriques standard adaptées.
5. Comparer les règles à une Random Forest uniquement avec annotations humaines
   indépendantes, validation croisée séparée par vidéo et analyse des erreurs.
6. Étudier l'effet de la perspective, de la caméra mobile, des occultations, des
   scènes denses et des changements de résolution.
7. Définir les usages autorisés et la supervision humaine avant toute utilisation
   au-delà d'une démonstration ou d'une étude.

## 9. Installation et reproduction

Depuis le dossier `projet-surveillance-foules/`, avec Python 3.10 à 3.12 :

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
streamlit run app.py
```

Le mode démonstration sans PyTorch s'installe avec `python -m pip install -e .`.
Pour lancer la suite de tests, installer `python -m pip install -e '.[dev]'`,
puis exécuter `python -m pytest -q`. Les commandes CLI de génération de corpus,
d'analyse réelle, d'évaluation et de comparaison ML sont documentées dans
`README.md`.

## Conclusion

Le travail livré constitue un prototype modulaire et reproductible qui relie
détection, suivi, géométrie, analyse temporelle, visualisation et export. Son
principal résultat est une chaîne logicielle fonctionnelle et inspectable,
accompagnée de contrôles synthétiques, d'ablations et d'un essai ponctuel du
détecteur. La prochaine étape scientifique n'est pas de revendiquer une précision
sur foule réelle, mais de constituer et annoter le corpus indépendant nécessaire
pour tester les hypothèses, régler les seuils et mesurer les erreurs.

## Références principales

1. Zhang et al., *ByteTrack: Multi-Object Tracking by Associating Every Detection
   Box*, ECCV 2022, https://arxiv.org/abs/2110.06864.
2. Ester et al., *A Density-Based Algorithm for Discovering Clusters in Large
   Spatial Databases with Noise*, KDD 1996.
3. Ultralytics, documentation YOLO et suivi multi-objets,
   https://docs.ultralytics.com/modes/track/.
4. Milan et al., *MOT16: A Benchmark for Multi-Object Tracking*,
   https://arxiv.org/abs/1603.00831.
5. Scikit-learn, documentation `StratifiedGroupKFold`,
   https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html.
6. Documentation et code source du livrable CrowdWatch : `docs/ARCHITECTURE.md`,
   `docs/PROTOCOLE.md`, `docs/VALIDATION.md`, `crowdwatch/` et `tests/`.
