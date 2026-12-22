# Démonstration en cinq minutes

1. Installer les dépendances comme décrit dans README, puis `streamlit run app.py`.
2. L'accueil ouvre la scène mixte : 10 personnes, 2 groupes, 2 événements locaux.
3. Lire la vidéo annotée et montrer les trajectoires ; examiner la carte d'occupation.
4. Ouvrir « Groupes & trajectoires » : comparer la dispersion des groupes 1 et 2.
5. Ouvrir « Événements » : regroupement local à gauche et dispersion locale à droite,
   pendant que le global reste normal. Déplier les indicateurs d'un événement.
6. Dans « Annotation & évaluation », créer un intervalle et télécharger son CSV.
7. Expliquer que les matrices jointes portent sur des trajectoires oracle synthétiques.
8. Dans « Méthode & exports », montrer les paramètres sauvegardés puis télécharger le ZIP.
9. Choisir « Votre vidéo » pour démontrer la détection réelle sur un extrait autorisé.
   Préférer une caméra fixe, 10 à 20 secondes et quelques personnes visibles.
10. Montrer les échecs dans `results/comparison.csv` et le contrôle réel : une personne
    tronquée est manquée. Terminer par les limites et le besoin d'un corpus réel annoté.

Pour une séance sans accès Internet, le modèle YOLO est inclus et les résultats
synthétiques sont déjà calculés. Installer les dépendances et FFmpeg avant la séance.

## En cas de problème

- **Page vide ou port occupé** : relancer avec `streamlit run app.py --server.port 8502`.
- **Modèle introuvable** : lancer depuis la racine du projet ou choisir son chemin absolu.
- **GPU indisponible** : sélectionner CPU.
- **Vidéo illisible** : convertir en MP4 H.264 ou AVI MJPG avec FFmpeg.
- **Vidéo annotée non lisible dans le navigateur** : installer FFmpeg puis relancer l'analyse.
- **Aucun groupe** : augmenter progressivement la proximité DBSCAN et examiner les boîtes.
- **Aucun événement sur un clip court** : prévoir au moins fenêtre temporelle + stabilisation.
- **Sortie déjà existante** : choisir un nouveau dossier ; ne pas écraser une expérience conservée.
