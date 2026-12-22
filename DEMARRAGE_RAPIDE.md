# Ouvrir le projet

Le code et les résultats sont dans ce dossier. Les documents principaux :

- `README.md` : installation et commandes complètes.
- `docs/Rapport_Technique_Detaille_CrowdWatch.pdf` : rapport détaillé sur
  l'architecture, les données, les modèles, l'entraînement et l'évaluation.
- `docs/Rapport_CrowdWatch.pdf` : rapport technique et expérimental précédent.
- `docs/Presentation_CrowdWatch.pptx` : 14 diapositives modifiables.
- `docs/GUIDE_DEMONSTRATION.md` : scénario de démonstration en cinq minutes.
- `docs/VALIDATION.md` : tests exécutés et travail scientifique restant.

Depuis un terminal ouvert dans ce dossier, avec Python 3.12 :

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
streamlit run app.py
```

Sous Windows, remplacer l'activation par `.venv\Scripts\Activate.ps1` dans PowerShell.
Ouvrir http://localhost:8501. Les démonstrations fonctionnent immédiatement après
installation ; la détection réelle utilise le modèle inclus `yolov8n.pt`.

**Portée :** le logiciel est complet comme prototype ; la validation scientifique
sur un corpus réel de 40 à 60 extraits reste à réaliser. Les résultats synthétiques
et les résultats du contrôle réel sont explicitement séparés.
