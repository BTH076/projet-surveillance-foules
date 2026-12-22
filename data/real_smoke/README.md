# Contrôle d'intégration sur une image réelle

Source publique : https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg

Les quatre boîtes de `boxes_original.csv` ont été estimées manuellement par
inspection visuelle de l'image 810 × 1080, indépendamment des prédictions YOLO.
La personne tronquée sur le bord gauche est incluse. Coordonnées approximatives,
boîtes visibles, pas d'identification. Ce contrôle sur une seule image ne mesure
pas la performance sur les foules et ne permet aucune généralisation statistique.
L'image n'est pas redistribuée dans le projet ; le script la télécharge à la demande.
Le suivi est uniquement vérifié techniquement sur cette image répétée vingt fois.
La mesure de changements d'ID n'est donc pas une évaluation du suivi en mouvement.

Reproduction : `python scripts/smoke_vision.py --output results/smoke_new`
