"""Tableau de bord local : streamlit run app.py."""
from dataclasses import replace
import io
import json
from pathlib import Path
import uuid
import pandas as pd
import plotly.express as px
import streamlit as st
from crowdwatch.config import Config
from crowdwatch.analysis import LABELS
from crowdwatch.pipeline import analyze
from crowdwatch.detectors import OracleDetector

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="CrowdWatch · Analyse des foules", page_icon="◉", layout="wide")
st.markdown('''<style>
.block-container {padding-top:4rem; max-width:1480px}
[data-testid="stMetric"] {background:#142035;border:1px solid #24364c;padding:17px;border-radius:12px}
h1 {letter-spacing:-.04em} h3 {letter-spacing:-.02em}
.eyebrow {font-size:12px;letter-spacing:.2em;color:#44cdbc;font-weight:700}
.intro {color:#99acc3;max-width:850px;font-size:17px}
.status {display:inline-block;padding:5px 12px;background:#173d3a;color:#73e1ce;border-radius:20px;font-size:12px}
div[data-testid="stSidebar"] {border-right:1px solid #24364c}
</style>''', unsafe_allow_html=True)
st.markdown('<div class="eyebrow">FSSM · MASTER INTELLIGENCE ARTIFICIELLE</div>', unsafe_allow_html=True)
st.title('Une lecture collective du mouvement.')
st.markdown('<p class="intro">Détecter les personnes, suivre les groupes et observer les changements de dynamique, à l’échelle locale et globale.</p>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown('## ◉ CrowdWatch')
    st.caption('LABORATOIRE DE VISION · v1.0')
    source = st.radio('Source de l’analyse', ['Démonstrations synthétiques', 'Votre vidéo'])
    uploaded = None
    scenario = None
    if source == 'Démonstrations synthétiques':
        scenario = st.selectbox('Scénario', ['mixte', 'regroupement', 'dispersion', 'congestion', 'normal', 'vide'],
                                format_func=lambda x: {'mixte': 'Deux groupes · dynamiques opposées', 'vide': 'Aucune personne'}.get(x, x.capitalize()))
        st.caption('Positions et identifiants connus. Détection et suivi remplacés par un oracle.')
    else:
        uploaded = st.file_uploader('Vidéo MP4 ou AVI', type=['mp4', 'avi'])
        st.caption('YOLO préentraîné + ByteTrack · calcul local. Le modèle est téléchargé au premier lancement.')
    st.divider()
    st.markdown('### Paramètres')
    fps = st.slider('Images analysées / seconde', 1, 15, 5)
    window = st.slider('Fenêtre temporelle (secondes)', 3.0, 5.0, 4.0, 0.5)
    max_width = st.select_slider('Largeur maximale (pixels)', [480, 640, 960, 1280], value=960)
    eps = st.slider('Proximité DBSCAN (image normalisée)', 0.04, 0.30, 0.14, 0.01)
    with st.expander('Réglages avancés'):
        confidence = st.slider('Confiance YOLO', 0.10, 0.90, 0.35, 0.05)
        min_group = st.number_input('Taille minimale d’un groupe', 2, 30, 2)
        persistence = st.slider('Stabilisation (secondes)', 0.0, 2.0, 0.6, 0.2)
        density = st.number_input('Seuil de concentration relative', 10.0, 2000.0, 600.0, 50.0)
        motion_weight = st.slider('Poids de similarité du mouvement', 0.0, 4.0, 0.0, 0.2)
        device = st.selectbox('Calcul', ['cpu', '0'], format_func=lambda x: 'CPU' if x == 'cpu' else 'GPU CUDA 0 (si disponible)')
        model = st.text_input('Modèle YOLO (nom ou chemin local)', 'yolov8n.pt')
        optional = st.checkbox('Rechercher flux cohérent et mouvement brusque', value=True)
    launch = st.button('Lancer l’analyse', type='primary', use_container_width=True)
    st.divider()
    st.caption('Prototype académique · caméra fixe recommandée. Aucune reconnaissance faciale. Les alertes demandent une interprétation humaine.')
    source_bundle = ROOT.parent/'CrowdWatch_Projet_Complet.zip'
    if source_bundle.is_file():
        st.download_button('Télécharger le projet complet', source_bundle.read_bytes(), source_bundle.name, 'application/zip', use_container_width=True)

selection = f'{source}:{scenario if scenario else (uploaded.name if uploaded else "aucune")}'
if launch:
    config = replace(Config(), analysis_fps=fps, window_seconds=window, max_width=max_width, group_eps=eps,
                     confidence=confidence, group_min_samples=int(min_group), persistence_seconds=persistence,
                     congestion_density=float(density), motion_weight=motion_weight, device=device, model=model,
                     enable_optional_behaviors=optional)
    run = ROOT/'runs'/uuid.uuid4().hex
    engine = None
    path = None
    if scenario:
        path = ROOT/'data/demo'/f'{scenario}.mp4'
        oracle = ROOT/'data/demo'/f'{scenario}.tracks.json'
        if path.exists() and oracle.exists():
            engine = OracleDetector(oracle)
        else:
            st.error('Générez le corpus avec : python -m crowdwatch.cli demo')
            st.stop()
    elif uploaded:
        run.parent.mkdir(parents=True, exist_ok=True)
        uploads = ROOT/'runs/uploads'
        uploads.mkdir(exist_ok=True)
        path = uploads/(uuid.uuid4().hex+Path(uploaded.name).suffix.lower())
        path.write_bytes(uploaded.getvalue())
    else:
        st.warning('Importez une vidéo pour commencer.')
    if path is not None:
        bar = st.progress(0.0, text='Initialisation du pipeline…')
        try:
            analyze(path, run, config, engine, lambda fraction, message: bar.progress(fraction, text=message))
            st.session_state['run'] = str(run)
            st.session_state['selection'] = selection
        except Exception as exc:
            st.error(f'Analyse interrompue : {exc}')
            st.info('Vérifiez la vidéo, les dépendances vision et le modèle ; les détails techniques restent dans le terminal.')
        finally:
            bar.empty()

run = None
if st.session_state.get('selection') == selection:
    run = Path(st.session_state['run'])
elif scenario:
    candidate = ROOT/'results/demo'/scenario
    if (candidate/'summary.json').exists():
        run = candidate
if run is None or not (run/'summary.json').exists():
    st.info('Choisissez une démonstration ou importez une vidéo, puis lancez l’analyse.')
    st.stop()

summary = json.loads((run/'summary.json').read_text(encoding='utf-8'))
metrics = pd.read_csv(run/'metrics.csv')
groups = pd.read_csv(run/'groups.csv')
tracks = pd.read_csv(run/'tracks.csv')
events = pd.read_csv(run/'events.csv')
synthetic = summary['mode'] == 'oracle_synthetique'
st.markdown(f'<span class="status">{"DÉMONSTRATION SYNTHÉTIQUE · ORACLE" if synthetic else "ANALYSE YOLO + BYTETRACK"}</span>', unsafe_allow_html=True)
st.caption(f"{summary['source_name']} · {summary['duration_seconds']:.1f} s · {summary['analysis_fps']:.1f} images/s analysées · paramètres utilisés dans l’onglet Méthode")
for warning in summary['warnings']:
    st.info(warning)
cols = st.columns(4)
cols[0].metric('Personnes · maximum simultané', summary['max_count'])
cols[1].metric('Trajectoires distinctes', summary['unique_tracks'])
cols[2].metric('Groupes · maximum simultané', int(metrics.groups.max()))
cols[3].metric('Événements détectés', summary['events_count'])
tabs = st.tabs(['Vue d’ensemble', 'Groupes & trajectoires', 'Événements', 'Annotation & évaluation', 'Méthode & exports'])

with tabs[0]:
    left, right = st.columns([1.65, 1])
    with left:
        st.subheader('Vidéo annotée')
        st.video(str(run/'annotated.mp4'))
        st.caption('Boîtes : personnes · couleurs : groupes · lignes : trajectoires. Vidéo muette, fréquence réduite, durée conservée à un pas près.')
    with right:
        st.subheader('Occupation de l’espace')
        st.image(str(run/'heatmap.png'), use_container_width=True)
        st.caption('Accumulation des positions au pied des boîtes. La carte mesure une occupation relative, sans calibration en personnes/m².')
    st.subheader('Comptage au cours du temps')
    fig = px.area(metrics, x='time', y='count', color_discrete_sequence=['#38c5b4'], labels={'time': 'Temps (s)', 'count': 'Personnes visibles'})
    fig.update_layout(height=240, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)
    a, b = st.columns(2)
    a.plotly_chart(px.line(metrics, x='time', y='mean_speed', labels={'time': 'Temps (s)', 'mean_speed': 'Vitesse normalisée / s'}, color_discrete_sequence=['#6fa8ff']), use_container_width=True)
    b.plotly_chart(px.line(metrics, x='time', y='concentration', labels={'time': 'Temps (s)', 'concentration': 'Concentration relative'}, color_discrete_sequence=['#e2bc77']), use_container_width=True)

with tabs[1]:
    st.subheader('Dynamique des groupes')
    if groups.empty:
        st.info('Aucun groupe identifiable avec ces paramètres.')
    else:
        group_id = st.selectbox('Groupe à examiner', sorted(groups.group_id.unique()), format_func=lambda gid: f'Groupe {gid}')
        selected = groups[groups.group_id == group_id]
        a, b, ccol = st.columns(3)
        a.metric('Taille maximale', int(selected['count'].max()))
        b.metric('Vitesse moyenne', f"{selected.mean_speed.mean():.4f} / s")
        ccol.metric('Durée observée', f'{selected.time.max()-selected.time.min():.1f} s')
        st.plotly_chart(px.line(selected, x='time', y='dispersion', labels={'time': 'Temps (s)', 'dispersion': 'Dispersion spatiale'}), use_container_width=True)
        st.dataframe(selected[['time', 'count', 'mean_speed', 'alignment', 'distance_change', 'radial_speed', 'label']], use_container_width=True, hide_index=True)
    st.subheader('Trajectoires individuelles')
    valid_tracks = tracks.dropna(subset=['track_id'])
    if valid_tracks.empty:
        st.info('Aucune trajectoire confirmée.')
    else:
        ids = sorted(valid_tracks.track_id.unique())
        chosen = st.multiselect('Identifiants à visualiser', ids, default=ids[:20])
        plotted = valid_tracks[valid_tracks.track_id.isin(chosen)].copy()
        plotted['personne'] = plotted.track_id.astype(int).astype(str)
        figure = px.line(plotted, x='x', y='y', color='personne', hover_data=['time'], labels={'x': 'x / largeur', 'y': 'y / hauteur'})
        figure.update_xaxes(range=[0, 1]); figure.update_yaxes(range=[1, 0])
        st.plotly_chart(figure, use_container_width=True)

with tabs[2]:
    st.subheader('Journal des comportements collectifs')
    st.caption('Les décisions globales sont calculées indépendamment des décisions locales. Plusieurs comportements locaux peuvent coexister.')
    if events.empty:
        st.info('Aucun événement stabilisé. Une situation normale ou indéterminée ne génère pas d’alerte.')
    else:
        levels = st.multiselect('Niveaux affichés', ['global', 'local'], default=['global', 'local'])
        shown = events[events.scope.isin(levels)]
        st.dataframe(shown[['scope', 'group_id', 'label', 'start', 'end']], hide_index=True, use_container_width=True)
        for i, event in enumerate(summary['events']):
            if event['scope'] in levels:
                scope_text = 'Foule entière' if event['scope'] == 'global' else f"Groupe {event['group_id']}"
                with st.expander(f"{scope_text} · {event['label']} · {event['start']:.1f}–{event['end']:.1f} s"):
                    st.json(event['evidence'])
    st.download_button('Exporter le journal CSV', (run/'events.csv').read_bytes(), 'events.csv', 'text/csv')

with tabs[3]:
    st.subheader('Constituer des annotations temporelles')
    st.caption('Les annotations décrivent des observations humaines. Pour les groupes, associez explicitement leur ID prédit au groupe observé. Gardez tous les extraits d’une vidéo source dans le même ensemble expérimental.')
    annotation_key = f'annotations:{selection}:{run}'
    st.session_state.setdefault(annotation_key, [])
    with st.form('annotation'):
        a, b, ccol = st.columns(3)
        start = a.number_input('Début (s)', 0.0, float(summary['duration_seconds']), 0.0, 0.2)
        end = b.number_input('Fin (s)', 0.0, float(summary['duration_seconds']), float(summary['duration_seconds']), 0.2)
        label = ccol.selectbox('Comportement observé', LABELS)
        a, b, ccol = st.columns(3)
        scope = a.selectbox('Niveau', ['global', 'local'])
        gid = b.number_input('ID du groupe (niveau local)', 1, 100000, 1)
        original_source = ccol.text_input('ID de la vidéo originale', Path(summary['source_name']).stem)
        submit = st.form_submit_button('Ajouter l’intervalle')
    if submit:
        if end <= start:
            st.error('La fin doit être postérieure au début.')
        else:
            st.session_state[annotation_key].append({'source_video': original_source, 'scope': scope, 'group_id': gid if scope == 'local' else None, 'start': start, 'end': end, 'label': label})
    rows = st.session_state[annotation_key]
    if rows:
        table = pd.DataFrame(rows)
        st.dataframe(table, hide_index=True, use_container_width=True)
        st.download_button('Télécharger les annotations CSV', table.to_csv(index=False).encode(), 'annotations.csv', 'text/csv')
    st.divider()
    st.subheader('Évaluation jointe · corpus synthétique')
    report_path = ROOT/'results/demo/evaluation/report.json'
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding='utf-8'))
        st.info('Cette évaluation teste l’analyse à partir de trajectoires connues. La précision de YOLO/ByteTrack sur des foules réelles reste à mesurer avec un corpus annoté indépendant.')
        a, b = st.columns(2)
        for column, level in zip([a, b], ['global', 'local']):
            if level in report['levels']:
                with column:
                    level_report = report['levels'][level]
                    st.metric(f'F1 macro · {level}', f"{level_report['report']['macro avg']['f1-score']:.3f}")
                    st.image(str(report_path.parent/f'{level}_confusion.png'), use_container_width=True)
        st.download_button('Rapport d’évaluation JSON', report_path.read_bytes(), 'evaluation.json', 'application/json')

with tabs[4]:
    st.subheader('Une chaîne de traitement explicable')
    st.markdown('**Vidéo → YOLO → ByteTrack → trajectoires → DBSCAN → mesures temporelles → règles → résultats.**')
    st.write('Le rapprochement et la dispersion comparent les mêmes personnes aux deux extrémités d’une fenêtre. La congestion combine concentration et faible vitesse. Une décision nécessite un groupe suffisamment observé et une durée de stabilisation.')
    st.caption('Les vitesses sont exprimées en coordonnées normalisées de l’image par seconde. La perspective, les occultations et les mouvements de caméra influencent les mesures. Le mouvement brusque ne signifie pas automatiquement une panique.')
    with st.expander('Paramètres et environnement de cette analyse'):
        st.json({k: summary[k] for k in ['config', 'environment', 'elapsed_seconds', 'processed_fps', 'source_sha256', 'model_sha256', 'warnings']})
    st.subheader('Récupérer les résultats')
    st.download_button('Tout télécharger · ZIP', (run/'exports.zip').read_bytes(), 'crowdwatch_exports.zip', 'application/zip', type='primary')
    for column, name, mime in zip(st.columns(4), ['annotated.mp4', 'results.json', 'metrics.csv', 'tracks.csv'], ['video/mp4', 'application/json', 'text/csv', 'text/csv']):
        column.download_button(name, (run/name).read_bytes(), name, mime, use_container_width=True)
    st.caption('Les résultats sont enregistrés localement. Supprimez les dossiers runs/ lorsque vous souhaitez effacer vos vidéos importées et leurs analyses.')
