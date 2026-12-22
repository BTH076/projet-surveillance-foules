# Protocole d'expérimentation et d'annotation

## Corpus réel à constituer

Objectif du cahier des charges : 40 à 60 extraits courts, répartis entre regroupement,
dispersion, congestion et situations normales. Réserver un sous-ensemble de test avant
de régler les seuils. Plusieurs plans, densités et niveaux d'occultation sont nécessaires.
PETS 2009, MOT17 et UMN sont des candidats, pas des données déjà évaluées dans ce livrable.

Le champ `source_video` désigne la vidéo originale, commun à tous ses extraits.
Aucun extrait de cette source ne doit passer d'un ensemble d'entraînement à un test.
Documenter les droits d'utilisation, la provenance, la caméra, la fréquence, la durée
et la méthode d'anonymisation éventuelle. Privilégier une caméra fixe.

## Annotation temporelle

CSV UTF-8 : `source_video,scope,group_id,start,end,label`.
`scope` vaut `global` ou `local`. `group_id` est vide pour le global et associé
manuellement à l'ID prédit pour le local. Les temps sont en secondes, intervalles
demi-ouverts `[start,end[`, sans chevauchement pour une même entité.

Labels : `regroupement`, `dispersion`, `congestion`, `normal`, `indetermine`, et les
extensions `flux_coherent`, `mouvement_brusque`. La classe indéterminée couvre les
observations insuffisantes, pas une intention humaine. Consigner les désaccords
entre annotateurs et vérifier un sous-ensemble à deux personnes avant l'évaluation.
Les débuts de séquence nécessitent 3 à 5 secondes d'observation, plus stabilisation.
Rapporter séparément la latence de confirmation et la qualité après échauffement.

Le répertoire des analyses contient un sous-dossier par `source_video` correspondant
aux fichiers d'annotations. Les groupes absents à un instant sont évalués comme
indéterminés, et non exclus. L'évaluation actuelle mesure les étiquettes par instant,
pas une précision/rappel d'événements à seuil d'IoU temporelle.

## Annotation des boîtes et du suivi

CSV : `frame,track_id,x1,y1,x2,y2[,group_id]`.
Les boîtes de vérité terrain et de prédiction doivent être exprimées dans les mêmes
dimensions d'image. Préserver les ID de vérité terrain entre images.
Une frame explicitement vide porte une ligne avec `frame` renseigné et le reste vide.
Les frames absentes du fichier de vérité terrain ne sont pas évaluées.

L'affectation hongroise maximise d'abord le nombre d'appariements IoU ≥ 0.5 puis
la somme des IoU. On calcule précision, rappel, MAE du comptage, changements d'ID
sur pistes appariées et ARI si les groupes sont annotés. Les changements d'ID sont
une mesure simplifiée ; ils ne remplacent pas IDF1. Utiliser TrackEval pour une
évaluation MOT standard et le validateur YOLO avec annotations compatibles pour la mAP.

## Random Forest et comparaison

Construire un CSV à partir de `features.csv` en remplaçant `label` par des annotations
indépendantes, en conservant `rule_label` pour la comparaison aux règles. Les
caractéristiques requises figurent dans `crowdwatch.analysis.FEATURE_NAMES`.
Ne pas utiliser les prédictions des règles comme vérité terrain.

Le module applique trois plis StratifiedGroupKFold, séparément global/local, avec
200 arbres, `min_samples_leaf=2`, pondération des classes et graine 42. Il requiert
au moins deux classes et trois sources distinctes par classe ; il vérifie qu'aucune
source ne traverse un pli. Des caractéristiques de fenêtres voisines sont corrélées :
les scores par image ne sont pas des observations indépendantes. Rapporter aussi les
scores par source. Aucun entraînement Random Forest scientifique n'est revendiqué ici.

## Évaluation jointe

La référence utilise six vidéos synthétiques de 12 s, 10 images/s, analysées à
5 images/s ; annotations de 5 à 12 s. Ce sont des scénarios géométriques idéalisés
avec oracle de positions/ID, sans bruit ni occultation. Les résultats ne permettent
pas d'estimer une fiabilité en conditions réelles.
Les études de sensibilité changent une famille de seuils à la fois et illustrent
des dégradations contrôlées. Le contrôle réel sur une image publique sert uniquement
à vérifier le chargement et le comportement technique de YOLO/ByteTrack.
