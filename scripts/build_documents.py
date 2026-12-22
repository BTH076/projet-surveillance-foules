"""Génère le rapport PDF et les diapositives PPTX à partir des livrables du projet."""
from html import escape
import json
from pathlib import Path
import re
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak, Image, Table, TableStyle,
    KeepTogether, ListFlowable, ListItem, Preformatted,
)

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT/'docs'
NAVY = '#0b1729'
TEAL = '#158c85'


def build_pdf():
    font = 'Helvetica'
    bold = 'Helvetica-Bold'
    fontdir = Path('/usr/share/fonts/truetype/dejavu')
    if (fontdir/'DejaVuSans.ttf').exists():
        pdfmetrics.registerFont(TTFont('DejaVu', str(fontdir/'DejaVuSans.ttf')))
        pdfmetrics.registerFont(TTFont('DejaVu-Bold', str(fontdir/'DejaVuSans-Bold.ttf')))
        font, bold = 'DejaVu', 'DejaVu-Bold'
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle('ReportTitle', fontName=bold, fontSize=25, leading=32, textColor=colors.HexColor(NAVY), spaceAfter=24))
    styles.add(ParagraphStyle('SectionTitle', fontName=bold, fontSize=14, leading=20, textColor=colors.HexColor(TEAL), spaceBefore=16, spaceAfter=10))
    styles.add(ParagraphStyle('BodyReport', fontName=font, fontSize=10, leading=15, spaceAfter=9))
    styles.add(ParagraphStyle('SmallReport', fontName=font, fontSize=8, leading=11, spaceAfter=7))
    story = [Paragraph('FSSM · MASTER INTELLIGENCE ARTIFICIELLE', styles['SmallReport']), Spacer(1, cm)]
    lines = (DOCS/'RAPPORT.md').read_text(encoding='utf-8').splitlines()
    paragraph = []
    def flush():
        if paragraph:
            value = escape(' '.join(paragraph))
            if font == 'Helvetica':
                for a, b in [('→', '->'), ('≥', '>='), ('²', '2')]: value = value.replace(a,b)
            story.append(Paragraph(value, styles['BodyReport']))
            paragraph.clear()
    for line in lines:
        if line.startswith('# '):
            flush(); story.append(Paragraph(escape(line[2:]), styles['ReportTitle']))
        elif line.startswith('## '):
            flush(); story.append(Paragraph(escape(line[3:]), styles['SectionTitle']))
        elif not line.strip():
            flush()
        else:
            paragraph.append(line.strip())
    flush()
    story.append(PageBreak())
    story.append(Paragraph('Annexe A — Résultats calculés', styles['SectionTitle']))
    comparison = pd.read_csv(ROOT/'results/comparison.csv')
    rows = [['Expérience', 'Niveau', 'Exactitude', 'F1 macro']]
    for row in comparison.itertuples():
        rows.append([row.experiment.replace('_',' '), row.scope, f'{row.accuracy:.3f}', f'{row.macro_f1:.3f}'])
    table = Table(rows, colWidths=[8.3*cm, 2*cm, 3*cm, 2.7*cm], repeatRows=1)
    table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor(NAVY)), ('TEXTCOLOR',(0,0),(-1,0),colors.white),
                               ('FONTNAME',(0,0),(-1,0),bold),('FONTNAME',(0,1),(-1,-1),font),('FONTSIZE',(0,0),(-1,-1),8),
                               ('BOTTOMPADDING',(0,0),(-1,-1),10),('TOPPADDING',(0,0),(-1,-1),10),
                               ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#eef5f6'), colors.white])]))
    story.extend([table, Spacer(1,.5*cm), Paragraph('Scores sur scénarios synthétiques avec positions et ID oracle. Aucune performance réelle de foule ne peut en être déduite.',styles['SmallReport'])])
    for level in ['global','local']:
        image = ROOT/f'results/demo/evaluation/{level}_confusion.png'
        story.append(Image(str(image), width=14*cm, height=10.5*cm))
    dashboard = DOCS/'assets/dashboard.png'
    if dashboard.exists():
        story.append(PageBreak()); story.append(Paragraph('Annexe B — Tableau de bord',styles['SectionTitle']))
        from PIL import Image as PILImage
        with PILImage.open(dashboard) as im: w,h=im.size
        story.append(Image(str(dashboard),width=17*cm,height=17*cm*h/w))
    def decorate(canvas, doc):
        canvas.setStrokeColor(colors.HexColor(TEAL)); canvas.line(2*cm, 1.65*cm, 19*cm, 1.65*cm)
        canvas.setFont(font, 8); canvas.setFillColor(colors.HexColor(NAVY))
        canvas.drawString(2*cm,1.2*cm,'CrowdWatch · Prototype académique reproductible')
        canvas.drawRightString(19*cm,1.2*cm,f'{doc.page}')
    document = SimpleDocTemplate(str(DOCS/'Rapport_CrowdWatch.pdf'), pagesize=(21*cm,29.7*cm),
                                 leftMargin=2*cm,rightMargin=2*cm,topMargin=1.8*cm,bottomMargin=2.2*cm,
                                 title='CrowdWatch — Rapport technique et expérimental', author='Projet CrowdWatch')
    document.build(story,onFirstPage=decorate,onLaterPages=decorate)


def build_detailed_report_pdf():
    """Construit le rapport technique détaillé depuis son Markdown source."""
    font = 'Helvetica'
    bold = 'Helvetica-Bold'
    fontdir = Path('/usr/share/fonts/truetype/dejavu')
    if (fontdir/'DejaVuSans.ttf').exists():
        pdfmetrics.registerFont(TTFont('DejaVu', str(fontdir/'DejaVuSans.ttf')))
        pdfmetrics.registerFont(TTFont('DejaVu-Bold', str(fontdir/'DejaVuSans-Bold.ttf')))
        font, bold = 'DejaVu', 'DejaVu-Bold'

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle('DetailedTitle', fontName=bold, fontSize=25, leading=31,
                              textColor=colors.HexColor(NAVY), spaceBefore=10, spaceAfter=10))
    styles.add(ParagraphStyle('DetailedH2', fontName=bold, fontSize=15, leading=20,
                              textColor=colors.HexColor(TEAL), spaceBefore=16, spaceAfter=8,
                              keepWithNext=True))
    styles.add(ParagraphStyle('DetailedH3', fontName=bold, fontSize=11, leading=15,
                              textColor=colors.HexColor(NAVY), spaceBefore=10, spaceAfter=5,
                              keepWithNext=True))
    styles.add(ParagraphStyle('DetailedBody', fontName=font, fontSize=9.2, leading=13.2,
                              spaceAfter=7, allowWidows=0, allowOrphans=0))
    styles.add(ParagraphStyle('DetailedSmall', fontName=font, fontSize=7.6, leading=10,
                              textColor=colors.HexColor('#526174')))
    styles.add(ParagraphStyle('DetailedTable', fontName=font, fontSize=7.2, leading=9.5))
    styles.add(ParagraphStyle('DetailedCode', fontName=font, fontSize=8, leading=11,
                              leftIndent=8, rightIndent=8, backColor=colors.HexColor('#eef3f6'),
                              borderPadding=7, spaceBefore=3, spaceAfter=8))
    page_width = 21*cm
    content_width = page_width - 4*cm
    source = DOCS/'RAPPORT_TECHNIQUE_DETAILLE.md'
    output = DOCS/'Rapport_Technique_Detaille_CrowdWatch.pdf'
    lines = source.read_text(encoding='utf-8').splitlines()
    story = [
        Paragraph('FSSM · MASTER INTELLIGENCE ARTIFICIELLE', styles['DetailedSmall']),
        Spacer(1, .6*cm),
    ]
    paragraph, bullets, code = [], [], None

    def inline_markup(value):
        value = escape(value)
        value = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', value)
        value = re.sub(r'`(.+?)`', r'<font name="' + font + r'">\1</font>', value)
        return value

    def flush_paragraph():
        if paragraph:
            story.append(Paragraph(inline_markup(' '.join(paragraph)), styles['DetailedBody']))
            paragraph.clear()

    def flush_bullets():
        if bullets:
            ordered, values = bullets[0][0], [item for _, item in bullets]
            items = [ListItem(Paragraph(inline_markup(item), styles['DetailedBody']),
                              leftIndent=10, bulletColor=colors.HexColor(TEAL))
                     for item in values]
            story.append(ListFlowable(items, bulletType='1' if ordered else 'bullet',
                                      start='1', leftIndent=18, bulletFontName=font,
                                      bulletFontSize=8, spaceAfter=3))
            bullets.clear()

    def flush_text():
        flush_paragraph()
        flush_bullets()

    def add_table(table_lines):
        rows = []
        for row in table_lines:
            cells = [cell.strip() for cell in row.strip().strip('|').split('|')]
            if cells and all(re.fullmatch(r':?-{3,}:?', cell) for cell in cells):
                continue
            rows.append([Paragraph(inline_markup(cell), styles['DetailedTable']) for cell in cells])
        if not rows:
            return
        columns = max(len(row) for row in rows)
        for row in rows:
            row.extend([Paragraph('', styles['DetailedTable'])] * (columns-len(row)))
        table = Table(rows, colWidths=[content_width/columns]*columns, repeatRows=1,
                      hAlign='LEFT')
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor(NAVY)),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('FONTNAME', (0, 0), (-1, 0), bold),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('GRID', (0, 0), (-1, -1), .35, colors.HexColor('#cbd5df')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1),
             [colors.HexColor('#eef5f6'), colors.white]),
            ('LEFTPADDING', (0, 0), (-1, -1), 5),
            ('RIGHTPADDING', (0, 0), (-1, -1), 5),
            ('TOPPADDING', (0, 0), (-1, -1), 5),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ]))
        story.extend([Spacer(1, 3), table, Spacer(1, 8)])

    index = 0
    while index < len(lines):
        line = lines[index]
        if code is not None:
            if line.startswith('```'):
                code_style = styles['DetailedCode']
                story.append(Preformatted('\n'.join(code), code_style, maxLineLength=100))
                code = None
            else:
                code.append(line)
            index += 1
            continue
        if line.startswith('```'):
            flush_text()
            code = []
            index += 1
            continue
        if line.strip().startswith('|') and line.strip().endswith('|'):
            flush_text()
            table_lines = []
            while index < len(lines) and lines[index].strip().startswith('|') and lines[index].strip().endswith('|'):
                table_lines.append(lines[index])
                index += 1
            add_table(table_lines)
            continue
        if not line.strip():
            flush_text()
        elif line.startswith('# '):
            flush_text()
            story.append(Paragraph(inline_markup(line[2:]), styles['DetailedTitle']))
        elif line.startswith('## '):
            flush_text()
            story.append(Paragraph(inline_markup(line[3:]), styles['DetailedH2']))
        elif line.startswith('### '):
            flush_text()
            story.append(Paragraph(inline_markup(line[4:]), styles['DetailedH3']))
        elif re.match(r'^\s*[-*]\s+', line):
            flush_paragraph()
            bullets.append((False, re.sub(r'^\s*[-*]\s+', '', line)))
        elif re.match(r'^\s*\d+\.\s+', line):
            flush_paragraph()
            bullets.append((True, re.sub(r'^\s*\d+\.\s+', '', line)))
        else:
            flush_bullets()
            paragraph.append(line.strip())
        index += 1
    flush_text()
    if code is not None:
        story.append(Preformatted('\n'.join(code), styles['DetailedCode'], maxLineLength=100))

    def decorate(canvas, doc):
        canvas.setStrokeColor(colors.HexColor(TEAL))
        canvas.line(2*cm, 1.65*cm, 19*cm, 1.65*cm)
        canvas.setFont(font, 8)
        canvas.setFillColor(colors.HexColor(NAVY))
        canvas.drawString(2*cm, 1.2*cm, 'CrowdWatch · Rapport technique détaillé')
        canvas.drawRightString(19*cm, 1.2*cm, f'{doc.page}')

    document = SimpleDocTemplate(
        str(output), pagesize=(page_width, 29.7*cm),
        leftMargin=2*cm, rightMargin=2*cm, topMargin=1.8*cm, bottomMargin=2.2*cm,
        title='CrowdWatch — Rapport technique détaillé',
        author='Projet CrowdWatch',
    )
    document.build(story, onFirstPage=decorate, onLaterPages=decorate)


def build_slides():
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor

    presentation = Presentation()
    presentation.slide_width, presentation.slide_height = Inches(13.333), Inches(7.5)
    bg, fg, muted, accent = RGBColor(11,23,41), RGBColor(235,243,249), RGBColor(160,180,200), RGBColor(61,209,186)
    def text(slide, x,y,w,h,value,size=24,color=fg,bold=False):
        box = slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
        frame = box.text_frame; frame.word_wrap=True
        for i,line in enumerate(value.split('\n')):
            para = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            para.text=line; para.font.name='Aptos'; para.font.size=Pt(size); para.font.bold=bold; para.font.color.rgb=color
            para.space_after=Pt(14)
        return box
    def slide(title, subtitle=''):
        s=presentation.slides.add_slide(presentation.slide_layouts[6])
        s.background.fill.solid();s.background.fill.fore_color.rgb=bg
        text(s,.6,.28,12,.35,'FSSM  /  VISION PAR ORDINATEUR  /  CROWDWATCH',12,accent,True)
        text(s,.6,.95,12,1.2,title,34,fg,True)
        if subtitle: text(s,.65,2,12,.65,subtitle,18,muted)
        text(s,.65,7.04,11,.25,'Prototype académique · 10 novembre 2026',10,muted)
        text(s,12,7.04,.7,.25,str(len(presentation.slides)),10,muted)
        return s
    def bullets(title, items, note=''):
        s=slide(title)
        text(s,.8,2.3,11.9,4.3,'\n'.join('• '+v for v in items),23)
        if note: s.notes_slide.notes_text_frame.text=note
        return s
    s=slide('Surveillance intelligente\ndes foules', 'Analyse multi-niveaux des comportements collectifs')
    text(s,.7,3.15,11.5,1.4,'Détecter  →  Suivre  →  Comprendre les dynamiques',28,accent,True)
    text(s,.7,5.1,11.5,1,'Projet de fin de module · Master Intelligence Artificielle\nUniversité Cadi Ayyad · Faculté des Sciences Semlalia',21,muted)
    s.notes_slide.notes_text_frame.text='Présenter les membres du groupe et l’encadrant oralement. Le prototype décrit des dynamiques observables ; il n’infère ni intentions ni identités.'
    bullets('La question scientifique',[
        'Comment reconnaître une dynamique collective à partir de trajectoires ?',
        'Distinguer la foule entière des groupes qui la composent.',
        'Rechercher regroupement, dispersion et congestion sur plusieurs secondes.',
        'Expliquer chaque événement par des mesures et un intervalle temporel.'
    ])
    bullets('Une chaîne de traitement modulaire',[
        'OpenCV : import MP4/AVI, résolution et fréquence réglables.',
        'YOLOv8 nano + ByteTrack : personnes, confiance et trajectoires.',
        'DBSCAN + association temporelle : groupes persistants.',
        'Indicateurs → règles → stabilisation → Streamlit et exports.'
    ])
    bullets('Des groupes, deux niveaux indépendants',[
        'Taille, centre, dispersion, distances, vitesse et directions.',
        'Association des groupes par recouvrement des pistes.',
        'Plusieurs comportements locaux peuvent coexister.',
        'Le comportement global est calculé directement sur l’ensemble.'
    ])
    bullets('Règles spatio-temporelles explicables',[
        'Fenêtre de 4 s ; décision stabilisée pendant 0.6 s.',
        'Regroupement : distances en baisse et vitesse radiale négative.',
        'Dispersion : distances en hausse et vitesse radiale positive.',
        'Congestion : concentration élevée et faible vitesse.',
        'Observation insuffisante : indéterminé ; sinon normal.'
    ],'Les mêmes personnes sont comparées aux deux extrémités. Les unités sont normalisées à l’image, sans densité physique calibrée.')
    s=slide('Le tableau de bord', 'Vidéo annotée, occupation, courbes, groupes, journal et exports')
    screenshot=DOCS/'assets/dashboard.png'
    if screenshot.exists(): s.shapes.add_picture(str(screenshot),Inches(2.4),Inches(2.65),width=Inches(8.5),height=Inches(4.15))
    bullets('Corpus et protocole joints',[
        '6 scènes géométriques de 12 s, dont une scène vide et une mixte.',
        'Positions et ID connus : oracle à la place de YOLO/ByteTrack.',
        'Évaluation entre 5 et 12 s : 210 instants globaux et 210 locaux.',
        'Ce corpus valide les règles ; il ne mesure pas la fiabilité réelle.'
    ])
    s=slide('Résultats de référence · oracle', 'F1 macro 1.000 au global et au local sur les scènes idéalisées')
    for x,level in [(0.7,'global'),(6.85,'local')]:
        p=ROOT/f'results/demo/evaluation/{level}_confusion.png'
        s.shapes.add_picture(str(p),Inches(x),Inches(2.65),width=Inches(5.8),height=Inches(4.0))
    s.notes_slide.notes_text_frame.text='Ne pas présenter ces résultats parfaits comme une performance sur MOT17, PETS ou UMN. Les scènes sont synthétiques, sans bruit et adaptées aux règles.'
    s=slide('Les échecs contrôlés rendent les seuils visibles', 'F1 macro mesuré : global / local')
    text(s,.85,2.7,11.8,3.7,
         'Référence oracle                         1.000  /  1.000\n'
         'DBSCAN trop strict (0.02)           1.000  /  0.200\n'
         'Variation trop stricte (0.95)       0.533  /  0.333\n'
         'Concentration trop stricte          0.760  /  0.667',25)
    s.notes_slide.notes_text_frame.text='La disparition de groupes pénalise explicitement la classification locale. Une variation minimale irréaliste masque regroupement et dispersion. Un seuil de concentration excessif masque la congestion.'
    bullets('Contrôle réel : une erreur de détection observable',[
        'Image publique annotée manuellement : 4 personnes visibles.',
        'YOLO trouve 3 personnes : 3 VP, 0 FP, 1 FN à IoU 0.5.',
        'Précision 1.00 ; rappel 0.75 ; erreur de comptage 1.',
        'La personne tronquée au bord gauche est manquée.',
        'Image répétée : test d’intégration, pas benchmark de tracking.'
    ])
    bullets('Évaluation scientifique et extension ML',[
        'Annotations temporelles indépendantes, aux niveaux global et local.',
        'Ne jamais répartir une même vidéo originale entre train et test.',
        'Random Forest : module prêt, validation croisée par vidéo source.',
        'Aucun modèle ML validé sur corpus réel n’est revendiqué.',
        'Corpus réel de 40 à 60 extraits et IDF1/mAP restent à réaliser.'
    ])
    bullets('Démonstration en direct',[
        'Ouvrir Streamlit : la scène mixte montre deux groupes opposés.',
        'Lire la vidéo, sélectionner un groupe, consulter ses mesures.',
        'Vérifier le journal local et le comportement global normal.',
        'Ajouter une annotation puis télécharger CSV et ZIP.',
        'Importer une vidéo autorisée pour lancer YOLO + ByteTrack.'
    ])
    bullets('Limites et perspectives',[
        'Perspective, occultations, caméra mobile et fragmentation des ID.',
        'Concentration relative : calibration nécessaire pour personnes/m².',
        'Fusions et scissions : association simplifiée des groupes.',
        'Pas d’identification, d’intentions inférées ni d’intervention automatique.',
        'Suite : corpus réel, calibration, suivi standard et comparaison ML.'
    ])
    s=slide('Un prototype reproductible,\nune validation réelle à poursuivre')
    text(s,.8,3,11.9,2.6,'Code + interface + démonstrations + annotations\nExports + évaluations + échecs documentés\nRapport + présentation + tests',27,accent,True)
    text(s,.8,6.2,11.9,.55,'ByteTrack · DBSCAN · Ultralytics · scikit-learn',18,muted)
    presentation.save(DOCS/'Presentation_CrowdWatch.pptx')


if __name__ == '__main__':
    build_pdf(); build_slides()
    print('Rapport PDF et présentation PPTX générés dans docs/.')
