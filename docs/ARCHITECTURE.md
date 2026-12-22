# Architecture technique

```mermaid
flowchart LR
 V[MP4 ou AVI] --> C[OpenCV : décodage et échantillonnage]
 C --> Y[YOLO : personnes]
 Y --> B[ByteTrack : ID temporaires]
 B --> T[Trajectoires et vitesses normalisées]
 T --> G[DBSCAN et association des groupes]
 T --> A[Analyse globale indépendante]
 G --> L[Analyse par groupe]
 A --> F[Fenêtres de 3 à 5 secondes]
 L --> F
 F --> R[Règles et stabilisation]
 R --> E[Événements et indicateurs]
 E --> U[Streamlit / CSV / JSON / MP4 / ZIP]
```

## Responsabilités

`config.py` centralise et valide les paramètres. `detectors.py` isole le vrai moteur
YOLO/ByteTrack de l'oracle synthétique. `analysis.py` estime les mouvements, construit
les groupes et calcule les caractéristiques. `events.py` stabilise les décisions.
`pipeline.py` orchestre le décodage, les mesures, le rendu et l'enregistrement.
`visualization.py` produit vidéo et carte d'occupation. `evaluation.py` et `ml.py`
séparent évaluation scientifique et traitement opérationnel.
L'interface appelle le même pipeline que la CLI, sans dupliquer les algorithmes.

## Échantillonnage et unités

Le pas entier vaut `max(1, round(fps_source/fps_cible))`. La fréquence effectivement
utilisée est sauvegardée ; elle peut différer légèrement de la cible. Le timestamp
est `indice_image / fps_source`. La vidéo annotée est écrite à la fréquence analysée.
La durée est conservée à un pas près ; le son n'est pas repris.
Les pieds des boîtes sont normalisés séparément par largeur et hauteur. L'espace
ainsi obtenu reste soumis à la perspective et au rapport d'aspect du plan.

## Groupes persistants

DBSCAN utilise `[x, y, poids*vx, poids*vy]` ; le poids nul donne un clustering spatial.
Les points bruités gardent leurs trajectoires sans appartenir à un groupe.
L'association temporelle maximise l'intersection-sur-union des ensembles de pistes
par affectation hongroise, avec un contrôle de déplacement du centre.
La taille du groupe peut changer. Une fusion/scission conserve au plus un ID antérieur
par groupe ; l'algorithme ne reconstruit pas un graphe social ni une identité de groupe certaine.

## Mesures et décisions

- Centre : moyenne des positions ; dispersion : distance moyenne au centre.
- Distance interindividuelle : moyenne de toutes les distances par paires.
- Vitesse : différence des positions par temps réel ; réinitialisation après longue interruption.
- Alignement : norme de la moyenne des vecteurs de direction unitaires des personnes mobiles.
- Concentration : effectif / max(aire de l'emprise rectangulaire, 0.01).
- Variation de distance : `(distance_fin - distance_debut) / max(distance_debut, 0.01)`.
- Vitesse radiale : variation de dispersion / durée de la fenêtre.

Pour comparer début et fin, seules les pistes communes sont retenues. Il faut au moins
trois personnes communes et 60 % des membres de chaque extrémité. La fenêtre doit
couvrir presque toute la durée demandée, à un pas d'échantillonnage près. Des interruptions
supérieures au seuil invalident la continuité. Les moyennes de vitesse, d'alignement et de
concentration sont temporelles ; la fraction d'accélérations est instantanée mais sa
décision est soumise à la même stabilisation temporelle.

Priorité des règles : congestion → mouvement brusque optionnel → regroupement →
dispersion → flux cohérent optionnel → normal. L'absence de conditions suffisantes
donne indéterminé. Un seul label est produit par entité à un instant ; plusieurs entités
peuvent porter des labels différents. La congestion, interprétation géométrique,
peut masquer un regroupement déjà devenu dense.

La stabilisation impose une étiquette candidate continue pendant 0.6 s par défaut.
Les événements commencent à la confirmation, sans antidater l'observation.
Chaque événement conserve les indicateurs de cette confirmation et un intervalle
demi-ouvert `[début, fin[`. Les disparitions de groupe ferment leurs événements.

## Exports et reproductibilité

`metrics.csv` porte le comptage global à chaque instant analysé ; `tracks.csv` les
boîtes, confiances, vitesses et associations ; `groups.csv` les statistiques locales ;
`features.csv` les entrées de classification, les labels bruts et stabilisés.
`events.json` associe intervalle, niveau, groupe et indicateurs. `results.json`
regroupe les tables. `heatmap.npy` conserve l'accumulation brute de l'occupation.
`summary.json` et `config.json` sauvegardent paramètres, versions, mode réel/oracle,
empreintes, avertissements et temps mesuré. Le débit comprend l'initialisation,
l'inférence, le rendu et le transcodage ; il ne représente pas la vitesse YOLO seule.
