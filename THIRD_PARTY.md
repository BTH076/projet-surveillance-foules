# Dépendances et provenance

- **Ultralytics / YOLOv8**, code et poids : https://github.com/ultralytics/ultralytics
  et https://github.com/ultralytics/assets ; AGPL-3.0, sauf licence commerciale séparée.
  Poids fournis : `yolov8n.pt`, téléchargement automatique Ultralytics pendant la validation.
  SHA-256 : `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`.
- **ByteTrack**, Zhang et al., ECCV 2022, https://arxiv.org/abs/2110.06864.
  Utilisation de l'implémentation intégrée dans Ultralytics et de sa configuration `bytetrack.yaml`.
- **DBSCAN**, Ester et al., KDD 1996, implémentation scikit-learn (BSD-3-Clause).
- OpenCV (Apache-2.0), NumPy/SciPy/Pandas/scikit-learn (licences BSD),
  Streamlit (Apache-2.0), Plotly.py (MIT), Matplotlib (licence Matplotlib),
  PyTorch/torchvision (BSD), lap (BSD-2-Clause), ReportLab (BSD), python-pptx (MIT).
  Les textes de licence de ces dépendances accompagnent leurs distributions installées.
- FFmpeg est un outil externe optionnel. Sa licence dépend des options de compilation,
  en particulier libx264. Le binaire n'est pas redistribué ici.
- Image de contrôle `bus.jpg` : dépôt Ultralytics, URL exacte dans
  `data/real_smoke/README.md`. Elle n'est pas incluse dans l'archive.
- Vidéos et annotations géométriques synthétiques créées pour ce projet : MIT.
  Les figures, documents et code du projet sont AGPL-3.0-or-later.

Le cahier des charges fourni par l'utilisateur n'est pas redistribué dans l'archive.
