"""Vérifie l'interface réellement servie. Démarrer Streamlit sur le port 8501."""
import argparse
import json
import os
from pathlib import Path
from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8501')
    parser.add_argument('--output', default='docs/assets')
    parser.add_argument('--upload-smoke', help='Vidéo de contrôle facultative pour vérifier le pipeline réel via import')
    args = parser.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    checks, errors = [], []
    with sync_playwright() as p:
        executable = os.environ.get('CHROMIUM_EXECUTABLE')
        browser = p.chromium.launch(headless=True, **({'executable_path': executable} if executable else {}))
        page = browser.new_page(viewport={'width': 1500, 'height': 1100})
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto(args.url)
        page.get_by_role('heading', name='Une lecture collective du mouvement.').wait_for(timeout=60000)
        page.get_by_role('tab', name='Vue d’ensemble').wait_for()
        page.wait_for_timeout(1200)
        assert page.locator('[data-testid="stException"]').count() == 0
        checks.append('Chargement du tableau de bord sans exception')
        page.screenshot(path=str(out/'dashboard.png'), full_page=True)
        page.get_by_role('tab', name='Événements', exact=True).click()
        assert page.get_by_text('Journal des comportements collectifs').is_visible()
        page.get_by_text('Groupe 1 · regroupement', exact=False).wait_for()
        page.get_by_text('Groupe 2 · dispersion', exact=False).wait_for()
        checks.append('Deux comportements locaux simultanés')
        page.screenshot(path=str(out/'events.png'), full_page=True)
        page.get_by_role('tab', name='Annotation & évaluation', exact=True).click()
        page.get_by_role('button', name='Ajouter l’intervalle', exact=True).click()
        page.get_by_role('button', name='Télécharger les annotations CSV', exact=True).wait_for()
        with page.expect_download() as info:
            page.get_by_role('button', name='Télécharger les annotations CSV', exact=True).click()
        download_path = Path(info.value.path())
        assert 'source_video,scope,group_id,start,end,label' in download_path.read_text()
        checks.append('Création et téléchargement d’une annotation temporelle')
        page.get_by_role('tab', name='Méthode & exports', exact=True).click()
        with page.expect_download() as info:
            page.get_by_role('button', name='Tout télécharger · ZIP', exact=True).click()
        assert Path(info.value.path()).read_bytes().startswith(b'PK')
        checks.append('Téléchargement effectif du ZIP des résultats')
        page.get_by_role('button', name='Lancer l’analyse', exact=True).click()
        page.get_by_role('progressbar').wait_for(state='visible', timeout=10000)
        page.get_by_role('progressbar').wait_for(state='hidden', timeout=120000)
        assert page.locator('[data-testid="stException"]').count() == 0
        assert not page.get_by_text('Analyse interrompue', exact=False).count()
        checks.append('Relance du pipeline synthétique depuis le navigateur')
        if args.upload_smoke:
            page.get_by_text('Votre vidéo', exact=True).click()
            page.locator('input[type=file]').set_input_files(args.upload_smoke)
            page.wait_for_timeout(800)
            page.get_by_role('button', name='Lancer l’analyse', exact=True).click()
            page.get_by_text('ANALYSE YOLO + BYTETRACK', exact=True).wait_for(timeout=120000)
            assert page.locator('[data-testid="stException"]').count() == 0
            checks.append('Import vidéo et exécution YOLO/ByteTrack depuis le navigateur')
        page.set_viewport_size({'width': 390, 'height': 844})
        page.screenshot(path=str(out/'mobile.png'), full_page=True)
        checks.append('Rendu à largeur mobile')
        browser.close()
    assert not errors, errors
    report = {'checks': checks, 'browser_errors': errors, 'status': 'passed'}
    (out/'browser_validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
