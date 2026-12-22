# Surveillance intelligente des foules et modélisation des comportements collectifs

## Rapport technique et expérimental du prototype CrowdWatch

Université Cadi Ayyad — Faculté des Sciences Semlalia de Marrakech — Master Intelligence Artificielle.
Projet de fin de module : Vision par ordinateur. Version 1.0, 10 novembre 2026.
Ce document décrit le logiciel livré, les expériences réellement exécutées et les validations restant à conduire.

## Résumé

CrowdWatch est un prototype d'analyse hors temps réel de vidéos de foules. Il associe
YOLO préentraîné, ByteTrack et DBSCAN à des indicateurs spatio-temporels interprétables.
Il recherche regroupement, dispersion et congestion à deux niveaux indépendants :
foule entière et groupes locaux. Les résultats sont accessibles dans Streamlit et
exportables en CSV, JSON et vidéo annotée. Le logiciel est accompagné de six vidéos
synthétiques, de tests automatisés, d'études de sensibilité et d'un contrôle technique
sur une image réelle annotée. La validation scientifique sur un corpus réel diversifié
reste une étape distincte et nécessaire.

## 1. Problématique et objectifs

Une observation image par image ne suffit pas à caractériser une dynamique collective.
Une augmentation du nombre de personnes ne signifie pas automatiquement une congestion,
et une accélération n'établit pas une panique. Le projet cherche à reconnaître des
configurations géométriques observables dans leur évolution, sans inférer identité,
émotion ou intention. Il vise une démonstration académique explicable plutôt qu'un
système opérationnel de décision de sécurité.

Les objectifs techniques sont la détection, le comptage, le suivi, la reconstruction
des trajectoires, l'identification de groupes, l'analyse de leurs dynamiques, la
visualisation et l'évaluation. Le périmètre porte sur une seule caméra, de préférence fixe,
et des vidéos préenregistrées. La comparaison Random Forest est une extension optionnelle.

## 2. Architecture et choix techniques

Le pipeline suit : importation vidéo, décodage et échantillonnage, détection YOLO,
suivi ByteTrack, trajectoires, DBSCAN et association temporelle, mesures globales/locales,
règles temporelles, stabilisation, rendu et export.

Python facilite l'intégration d'OpenCV, NumPy, Pandas et scikit-learn. YOLOv8 nano
réduit le coût d'inférence CPU ; le modèle est remplaçable. ByteTrack est utilisé via
l'implémentation Ultralytics. DBSCAN ne nécessite pas de fixer a priori le nombre de
groupes et laisse les individus isolés en bruit. Streamlit permet un traitement par lot
et une exploration des résultats. FFmpeg produit un MP4 H.264 compatible navigateur.

Les modules sont séparés selon leurs responsabilités ; l'interface et la CLI partagent
exactement le même pipeline. Un adaptateur oracle injecte des positions et ID connus
pour isoler la validation des règles de celle de la vision réelle. Le mode utilisé est
enregistré et affiché dans l'interface afin d'éviter toute confusion.

## 3. Détection, comptage et trajectoires

Seule la classe personne est conservée. Chaque boîte comporte un score de confiance.
ByteTrack associe les observations dans le temps et attribue des identifiants temporaires.
Le nombre de boîtes visibles est enregistré à chaque instant ; les pistes confirmées
sont comptabilisées séparément. Les pieds des boîtes sont utilisés comme positions.

Les coordonnées sont divisées par la largeur et la hauteur. Les vitesses sont obtenues
par différences de positions sur le temps réel, en unités normalisées par seconde.
Les accélérations utilisent la variation de vitesse. Les mesures cinématiques sont
réinitialisées après une interruption trop longue pour éviter une accélération fictive.
Les ID ne constituent pas une identification de la personne et peuvent changer après occultation.

## 4. Groupes et niveaux d'analyse

DBSCAN opère dans l'espace des positions, enrichissable par la vitesse pondérée.
Le rayon par défaut est 0.14 et le nombre minimum de points vaut deux.
Les groupes sont associés d'une image analysée à l'autre par affectation hongroise
sur le recouvrement de leurs ensembles d'ID, avec une contrainte sur le déplacement
du centre. Un groupe conserve au plus un ID antérieur lors d'une fusion ou d'une scission.
Cette gestion simplifiée ne prétend pas reconstruire une structure sociale stable.

Le niveau global utilise toutes les pistes confirmées ; le local utilise les membres
de chaque groupe. Les règles globales ne sont pas une majorité de labels locaux.
Ainsi, un rapprochement dans la partie gauche et une dispersion dans la partie droite
peuvent coexister avec une dynamique globale stable. La scène mixte jointe illustre ce cas.

## 5. Caractéristiques et règles temporelles

Le centre est la moyenne des positions. La dispersion est la distance moyenne au
centre et la distance interindividuelle la moyenne des distances par paires.
L'alignement est la norme de la moyenne des directions unitaires des individus mobiles.
La concentration relative est l'effectif divisé par l'aire de l'emprise rectangulaire,
planchée à 0.01. Elle dépend de l'image et ne représente pas des personnes par mètre carré.

Les décisions reposent par défaut sur quatre secondes, réglables entre trois et cinq.
La comparaison début/fin utilise un ensemble de personnes commun aux deux extrémités :
au moins trois personnes et 60 % des membres de chaque extrémité. Cela réduit les
fausses variations dues à un changement d'effectif. Une fenêtre incomplète, une faible
continuité ou un groupe trop petit conduisent à une situation indéterminée.

Le regroupement requiert une baisse relative des distances d'au moins 12 % et une
vitesse radiale négative d'au moins 0.004 en valeur absolue. La dispersion applique
les conditions symétriques positives. La congestion combine au moins quatre personnes,
concentration relative supérieure ou égale à 600 et vitesse moyenne inférieure ou égale
à 0.025. Ce sont des seuils heuristiques destinés à être calibrés sur un corpus réel.

Le flux cohérent optionnel combine vitesse suffisante et alignement supérieur ou égal
à 0.85. Le mouvement brusque optionnel nécessite qu'au moins 60 % des personnes
présentent une accélération supérieure ou égale à 0.08. Ce label reste descriptif.
Une étiquette candidate doit persister 0.6 seconde avant confirmation. Les événements
commencent à cette confirmation et gardent leurs mesures explicatives. Une seule
étiquette est produite par entité ; la priorité à la congestion peut masquer un
regroupement déjà devenu dense.

## 6. Corpus et protocole réellement exécutés

Six scènes synthétiques de douze secondes, en 640 × 360 à dix images/seconde,
représentent regroupement, dispersion, congestion, normalité, scène mixte et absence
de personnes. Elles sont analysées à cinq images/seconde, soit 360 observations globales.
Les évaluations sont limitées aux intervalles annotés de 5 à 12 secondes : 210 instants
globaux et 210 couples groupe/instant locaux. Les labels des scènes sont connus par construction.

Les positions et ID sont injectés par l'oracle ; les tests ne mesurent donc pas YOLO
ni ByteTrack. Les scènes sont propres et adaptées à des règles géométriques simples.
Une performance parfaite y est un contrôle de cohérence, pas une preuve de généralisation.
Les 40 à 60 extraits réels envisagés dans le cahier des charges ne sont pas fournis.

Trois ablations changent respectivement le rayon DBSCAN, le seuil de variation de
distance et le seuil de concentration. Les autres paramètres restent identiques.
Ces expériences montrent les conséquences de réglages inadaptés et rendent visibles
des échecs. Les résultats détaillés et matrices sont joints dans results/.

## 7. Résultats mesurés et échecs

Sur la référence synthétique oracle, F1 macro et exactitude valent 1.000 au global
et au local, après échauffement. Les trois comportements obligatoires sont trouvés.
Dans la scène mixte, les groupes 1 et 2 portent respectivement regroupement et dispersion,
tandis que le global reste normal. La scène vide reste indéterminée et sans événement.

Avec un rayon DBSCAN réduit à 0.02, le F1 macro global reste à 1.000 mais le local
tombe à 0.200 : la plupart des groupes ne sont plus identifiables. L'exactitude locale
n'est plus que de 0.167. Cet échec montre que l'analyse locale dépend du choix de voisinage.

Avec un seuil de variation de distance porté à 0.95, le F1 macro vaut 0.533 au global
et 0.333 au local. Les rapprochements et dispersions deviennent souvent normaux.
Avec une concentration minimale portée à 1000, le F1 macro vaut 0.760 au global et
0.667 au local : la congestion n'est plus reconnue. Les chiffres exacts figurent dans
results/comparison.csv ; ils restent propres au corpus synthétique.

Un contrôle de YOLOv8n et ByteTrack a été exécuté sur vingt répétitions d'une image
publique, soit deux secondes. Dix images sont analysées. Quatre personnes sont annotées
manuellement sur la première image, dont une tronquée au bord gauche. Avec confiance
0.35 et IoU d'appariement 0.5, trois personnes sont trouvées : trois vrais positifs,
zéro faux positif et un faux négatif. La précision vaut 1.000, le rappel 0.750 et
l'erreur absolue de comptage 1.000 sur cette unique image. La personne tronquée est
manquée. Les boîtes manuelles sont approximatives et le nombre d'images annotées est
insuffisant pour une conclusion statistique. Aucun score de suivi en mouvement n'est déduit
de ce contrôle statique. La vidéo est trop courte pour une décision comportementale.

Les temps d'exécution, versions et empreintes sont enregistrés dans chaque résumé.
Le débit mesuré englobe le chargement, l'inférence, le rendu et le transcodage.
Les tests automatisés couvrent les règles, l'échauffement, les interruptions, les
changements de membres, la stabilité des groupes, les exports, les vidéos invalides,
les appariements et la séparation des vidéos sources pour Random Forest.

## 8. Évaluation comparative par apprentissage

Le module Random Forest est disponible pour un futur corpus de caractéristiques
annotées indépendamment. Il utilise 200 arbres et une validation croisée à trois plis
par vidéo originale, séparée aux niveaux global et local. Il produit précision, rappel,
F1, matrices de confusion, importance des variables et liste des sources dans chaque pli.
Si les prédictions des règles sont présentes, elles sont évaluées sur les mêmes annotations.

Aucun Random Forest n'est présenté comme scientifiquement validé dans cette livraison.
Apprendre les propres étiquettes des règles puis les évaluer comme vérité terrain
serait circulaire. Un test logiciel vérifie les séparations de sources ; il ne remplace
pas l'expérience comparative sur des annotations humaines.

## 9. Interface, reproductibilité et confidentialité

Le tableau de bord permet l'import, le réglage de la résolution et de la fréquence,
la lecture de la vidéo annotée, la carte d'occupation, les courbes, la sélection de groupes,
les trajectoires et le journal d'événements. Un formulaire produit des annotations
temporelles téléchargeables. Les exports complets incluent paramètres et environnement.
Les dossiers de sortie non vides sont refusés pour préserver les analyses antérieures.

Les vidéos et résultats sont conservés localement. Aucune reconnaissance faciale ni
tentative d'identification n'est effectuée. Aucune intervention automatique n'est déclenchée.
La suppression des dossiers runs/ efface les imports et analyses de l'utilisateur.
L'application n'est pas conçue pour une exposition Internet sans adaptation.

## 10. Limites et suite du travail

Les limites principales sont la perspective, les changements de caméra, les occultations,
la fragmentation des pistes et l'instabilité des groupes en forte densité. Les vitesses
normalisées ne sont pas des mètres/seconde. La définition rectangulaire de concentration
peut être trompeuse pour des groupes allongés. Les scènes très denses demanderaient une
approche de densité dédiée ou des modèles plus puissants.

La validation académique complète nécessite un corpus réel diversifié, annoté séparément
pour le global et le local, une calibration sur l'entraînement, un test tenu à l'écart,
une étude du délai des événements, une évaluation MOT standard si les annotations le
permettent et la comparaison Random Forest. Aucune performance PETS, MOT17, UMN,
mAP ou IDF1 n'est annoncée sans exécution correspondante.

## 11. Conclusion

Le prototype livré couvre la chaîne logicielle et les fonctions de visualisation/export
du cahier des charges. Les contrôles synthétiques, ablations et essai de détection réel
établissent son fonctionnement technique et certaines limites concrètes. Ils constituent
une base reproductible pour l'expérimentation réelle, qui reste nécessaire avant toute
revendication de fiabilité sur des foules réelles.

## Références

1. Zhang et al., ByteTrack: Multi-Object Tracking by Associating Every Detection Box, ECCV 2022. https://arxiv.org/abs/2110.06864
2. Ester et al., A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise, KDD 1996.
3. Ultralytics, documentation YOLO et suivi multi-objets. https://docs.ultralytics.com/modes/track/
4. Milan et al., MOT16: A Benchmark for Multi-Object Tracking. https://arxiv.org/abs/1603.00831 ; données MOT17 : https://motchallenge.net/data/MOT17/
5. Scikit-learn, StratifiedGroupKFold. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html
6. Cahier des charges fourni : CC_Projet_Surveillance_Foules.pdf, FSSM, version 1.0, 2026–2027.
