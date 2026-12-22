# Validation du livrable — 10 novembre 2026

## Vérifications exécutées

- **21 tests Python passent** : règles temporelles, phase d'observation insuffisante,
  absence de personnes, renouvellement des membres, stabilité des groupes après
  interruption, réinitialisation de mouvement, stabilisation des événements,
  paramètres invalides, chaîne vidéo/export, protection des résultats, détection
  dupliquée, changement d'ID et séparation des vidéos sources en validation ML.
- Compilation de l'ensemble des modules Python sans erreur.
- `pip check` : aucune dépendance requise manquante après installation complète CPU.
- 6 démonstrations synthétiques traitées de bout en bout, MP4 H.264 décodables.
- Référence et 3 études de sensibilité : tableaux, prédictions et matrices enregistrés.
- YOLOv8n + ByteTrack exécutés sur une image publique répétée : 3 pistes ; une personne
  tronquée manquée sur les 4 boîtes annotées manuellement à la première image.
- Navigateur Chromium/Playwright : accueil, groupes locaux simultanés, création et
  téléchargement d'annotations, téléchargement du ZIP, relance du pipeline oracle,
  import et analyse réelle, rendu mobile. Aucune erreur JavaScript ni exception Streamlit.
- Rapport PDF généré et première page inspectée ; présentation PPTX éditable générée.

Un avertissement de dépréciation provient du plugin pytest/anyio de l'environnement
de validation. Il n'affecte pas les résultats. Les versions Streamlit testées acceptent
`use_container_width` tout en recommandant l'API plus récente `width`.

## Correspondance au cahier des charges

| Référence | Réalisation | Statut |
|---|---|---|
| EF-01 | Import MP4/AVI, interface et CLI | Implémenté, import testé au navigateur |
| EF-02 | YOLO : boîtes et confiance | Implémenté, contrôle réel limité à une image |
| EF-03 | Comptage à chaque instant analysé | Implémenté, exports et tests |
| EF-04 | ByteTrack et ID temporaires | Implémenté ; évaluation en mouvement à réaliser |
| EF-05 | Trajectoires vidéo et graphiques | Implémenté |
| EF-06 | DBSCAN spatial et mouvement optionnel | Implémenté, scènes multi-groupes testées |
| EF-07 | Taille, centre et dispersion par groupe | Implémenté |
| EF-08 | Distances, vitesses, accélérations et alignement | Implémenté |
| EF-09 | Association temporelle et interruptions courtes | Implémenté, fusions/scissions simplifiées |
| Comportements | Regroupement, dispersion, congestion | Implémentés aux niveaux global/local, validés synthétiquement |
| Extensions | Flux cohérent et mouvement brusque | Implémentés, non évalués sur corpus réel |
| Interface | Vidéo, occupation, courbes, groupes et événements | Implémentée, parcours navigateur vérifié |
| Exports | CSV, JSON, MP4 et ZIP | Implémentés, fichiers et téléchargement testés |
| ENF-01 | Traitement hors temps réel | Implémenté |
| ENF-02 | Vidéo invalide, scène vide, interruption | Tests exécutés |
| ENF-03 | Résolution et fréquence configurables | Interface et CLI |
| ENF-04 | Paramètres, versions et empreintes | Inclus dans chaque résumé |
| ENF-05 | Absence de reconnaissance faciale | Architecture sans modèle d'identité |
| ENF-06 | Indicateurs et intervalles explicatifs | Journal et JSON |
| Random Forest | Comparaison par sources distinctes | Module implémenté et testé, étude réelle non réalisée |
| Corpus réel 40–60 extraits | PETS/MOT17/UMN ou vidéos autorisées | À constituer et annoter |
| Évaluation scientifique | Référence synthétique, ablations, contrôle d'image réelle | Réalisée dans ce périmètre ; benchmark foule réel restant |

## Critères académiques encore ouverts

Le logiciel est un prototype exécutable et reproductible. Les données jointes
ne satisfont pas à elles seules la validation scientifique finale sur des foules
réelles : un corpus représentatif et une annotation indépendante sont nécessaires.
Les mesures mAP, IDF1/MOTA et la comparaison Random Forest réelle ne sont pas
calculées. Le rapport conserve explicitement cette distinction.

## Reproduire

```bash
python -m pytest -q
python -m pip check
python -m crowdwatch.cli demo --corpus data/demo_new --output results/demo_new
python scripts/smoke_vision.py --output results/smoke_new
# Dans un second terminal, après streamlit run app.py :
python -m playwright install chromium
python scripts/browser_smoke.py
```

Les preuves de navigation figurent dans `docs/assets/browser_validation.json` et les captures.
Les sorties pytest sont dans `docs/test_results.txt`. Les tableaux d'expérience
contiennent les mesures réellement calculées ; aucune note de performance réelle
n'est attribuée à partir des tests synthétiques.
