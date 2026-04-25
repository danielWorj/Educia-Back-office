from flask import Flask, request, jsonify, render_template_string
from sentence_transformers import SentenceTransformer, util
import PyPDF2
import docx
import re
import io
from werkzeug.utils import secure_filename
import numpy as np
from typing import List, Dict, Optional

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # Max 16MB

print("Chargement du modèle Sentence-BERT...")
model = SentenceTransformer('OrdalieTech/Solon-embeddings-large-0.1')
print("Modèle chargé avec succès!")


# ─────────────────────────────────────────────
#  PARSEUR DE CV
# ─────────────────────────────────────────────

class CVParser:
    """Extraction des sections du CV d'un enseignant"""

    @staticmethod
    def extraire_texte_pdf(file) -> str:
        try:
            reader = PyPDF2.PdfReader(file)
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as e:
            raise Exception(f"Erreur lecture PDF : {e}")

    @staticmethod
    def extraire_texte_docx(file) -> str:
        try:
            doc = docx.Document(file)
            return "\n".join(p.text for p in doc.paragraphs)
        except Exception as e:
            raise Exception(f"Erreur lecture DOCX : {e}")

    @staticmethod
    def extraire_texte(file) -> str:
        filename = secure_filename(file.filename).lower()
        if filename.endswith('.pdf'):
            return CVParser.extraire_texte_pdf(file)
        elif filename.endswith('.docx'):
            return CVParser.extraire_texte_docx(file)
        elif filename.endswith('.txt'):
            return file.read().decode('utf-8')
        else:
            raise Exception("Format non supporté. Utilisez PDF, DOCX ou TXT.")

    @staticmethod
    def extraire_section(texte: str, mots_cles: List[str]) -> str:
        lignes = texte.split('\n')
        debut_idx = -1
        for i, ligne in enumerate(lignes):
            if any(mc in ligne.lower() for mc in mots_cles):
                debut_idx = i
                break
        if debut_idx == -1:
            return ""

        sections_fin = [
            'expérience', 'experience', 'compétence', 'competence',
            'formation', 'diplôme', 'diplome', 'éducation', 'education',
            'langues', 'centres d\'intérêt', 'loisirs', 'références',
            'specialisation', 'spécialisation', 'matières enseignées'
        ]
        fin_idx = len(lignes)
        for i in range(debut_idx + 1, len(lignes)):
            ll = lignes[i].lower().strip()
            if any(sf in ll for sf in sections_fin) and len(ll) < 50:
                fin_idx = i
                break

        return '\n'.join(lignes[debut_idx:fin_idx]).strip()

    @staticmethod
    def parser_cv(texte: str) -> Dict[str, str]:
        """
        Extrait 4 sections pertinentes pour l'enseignement :
          - experience   : expériences professionnelles / enseignement
          - formation    : diplômes et formations académiques
          - specialisation : matières / domaines d'enseignement
          - texte_complet : texte brut complet (fallback)
        """
        sections = {
            'experience': CVParser.extraire_section(texte, [
                'expérience professionnelle', 'experience professionnelle',
                'expériences', 'experiences', 'parcours professionnel',
                'expérience d\'enseignement', 'enseignement', 'expérience'
            ]),
            'formation': CVParser.extraire_section(texte, [
                'formation', 'diplômes', 'diplomes', 'diplôme', 'diplome',
                'éducation', 'education', 'parcours académique', 'études', 'etudes'
            ]),
            'specialisation': CVParser.extraire_section(texte, [
                'spécialisation', 'specialisation', 'matières enseignées',
                'matieres enseignees', 'domaines', 'compétences', 'competences',
                'aptitudes', 'skills', 'savoir-faire'
            ]),
            'texte_complet': texte
        }
        # Si une section est vide, on prend le texte complet comme fallback
        for k in ['experience', 'formation', 'specialisation']:
            if not sections[k].strip():
                sections[k] = texte
        return sections


# ─────────────────────────────────────────────
#  SERVICE DE MATCHING
# ─────────────────────────────────────────────

class MatchingService:
    """
    Matching entre le besoin d'un parent (offre de répétition)
    et le profil d'un enseignant.

    Critères et pondérations :
      - Adéquation matière/niveau    : 40 %
      - Expérience enseignement      : 30 %
      - Formation / diplômes         : 20 %
      - Bonus années d'expérience    : 10 %
    """

    def __init__(self, modele):
        self.modele = modele

    def calculer_similarite(self, texte1: str, texte2: str) -> float:
        if not texte1.strip() or not texte2.strip():
            return 0.0
        e1 = self.modele.encode(texte1, convert_to_tensor=True)
        e2 = self.modele.encode(texte2, convert_to_tensor=True)
        score = util.cos_sim(e1, e2).item()
        return round(max(0.0, min(100.0, score * 100)), 2)

    @staticmethod
    def score_experience_annees(annees: int) -> float:
        """
        Convertit le nombre d'années d'expérience en score /100.
        Plafond à 15 ans.
        """
        return round(min(annees / 15.0, 1.0) * 100, 2)

    @staticmethod
    def interpreter(score: float) -> str:
        if score >= 80:
            return "🌟 Excellent match ! Enseignant très adapté au besoin"
        elif score >= 65:
            return "✅ Bon match - Enseignant qualifié"
        elif score >= 50:
            return "⚠️ Match moyen - À examiner"
        else:
            return "❌ Match faible - Profil peu adapté"

    def matcher_enseignant(
        self,
        sections_cv: Dict[str, str],
        bio_enseignant: str,
        annees_experience: int,
        # Données de l'offre parent
        matiere: str,
        niveau: str,
        description: str,
        besoins: str,
    ) -> Dict:
        """
        Matching d'un seul enseignant contre une offre.
        Retourne un dict de scores détaillés.
        """

        # ── Texte du besoin parent ─────────────────────────────────────
        texte_besoin_matiere = (
            f"Matière : {matiere}. Niveau : {niveau}. "
            f"Besoins : {besoins}. Description : {description}"
        )
        texte_besoin_experience = (
            f"Recherche un enseignant expérimenté en {matiere} pour un élève de niveau {niveau}. "
            f"{description}"
        )
        texte_besoin_formation = (
            f"Enseignant spécialisé en {matiere}, niveau {niveau}. {besoins}"
        )

        # ── Texte du profil enseignant ─────────────────────────────────
        profil_specialisation = sections_cv['specialisation'] + "\n" + bio_enseignant
        profil_experience     = sections_cv['experience']     + "\n" + bio_enseignant
        profil_formation      = sections_cv['formation']

        # ── Calcul des scores sémantiques ─────────────────────────────
        score_matiere     = self.calculer_similarite(profil_specialisation, texte_besoin_matiere)
        score_experience  = self.calculer_similarite(profil_experience,     texte_besoin_experience)
        score_formation   = self.calculer_similarite(profil_formation,      texte_besoin_formation)
        score_annees      = self.score_experience_annees(annees_experience)

        # ── Score final pondéré ────────────────────────────────────────
        score_final = (
            score_matiere    * 0.40 +
            score_experience * 0.40 +
            score_formation  * 0.10 +
            score_annees     * 0.10
        )
        score_final = round(score_final, 2)

        return {
            'score_final':    score_final,
            'score':          round(score_final / 100, 4),  # [0-1] pour compatibilité batch
            'interpretation': self.interpreter(score_final),
            'scores_details': {
                'adequation_matiere_niveau': score_matiere,
                'experience_enseignement':   score_experience,
                'formation_diplomes':        score_formation,
                'bonus_annees_experience':   score_annees,
            },
            'ponderations': {
                'adequation_matiere_niveau': 40,
                'experience_enseignement':   40,
                'formation_diplomes':        10,
                'bonus_annees_experience':   10,
            },
            'sections_cv_extraites': {
                'specialisation': sections_cv['specialisation'][:500],
                'experience':     sections_cv['experience'][:500],
                'formation':      sections_cv['formation'][:500],
            }
        }


matching_service = MatchingService(model)


# ─────────────────────────────────────────────
#  ROUTES FLASK
# ─────────────────────────────────────────────

@app.route('/api/matching/enseignant', methods=['POST'])
def matching_enseignant():
    """
    Matching d'UN enseignant contre une offre de répétition.

    multipart/form-data :
      cv_enseignant  : fichier CV (PDF / DOCX / TXT)
      bio_enseignant : texte de la biographie de l'enseignant
      annees_experience : int (optionnel, défaut 0)
      matiere        : intitulé de la matière (ex: "Mathématiques")
      niveau         : niveau de l'élève (ex: "Terminale")
      description    : description du besoin rédigée par le parent
      besoins        : besoins spécifiques (ex: "Préparation BAC")

    Réponse :
      {
        "success": true,
        "data": {
          "score_final": 72.4,
          "interpretation": "✅ Bon match ...",
          "scores_details": { ... },
          "ponderations": { ... },
          "sections_cv_extraites": { ... }
        }
      }
    """
    try:
        if 'cv_enseignant' not in request.files:
            return jsonify({'success': False, 'error': 'Fichier CV manquant (cv_enseignant)'}), 400

        cv_file = request.files['cv_enseignant']
        if cv_file.filename == '':
            return jsonify({'success': False, 'error': 'Aucun fichier sélectionné'}), 400

        texte_cv  = CVParser.extraire_texte(cv_file)
        sections  = CVParser.parser_cv(texte_cv)

        bio              = request.form.get('bio_enseignant', '')
        annees           = int(request.form.get('annees_experience', 0))
        matiere          = request.form.get('matiere', '')
        niveau           = request.form.get('niveau', '')
        description      = request.form.get('description', '')
        besoins          = request.form.get('besoins', '')

        if not matiere:
            return jsonify({'success': False, 'error': 'Le champ matiere est obligatoire'}), 400

        resultats = matching_service.matcher_enseignant(
            sections_cv=sections,
            bio_enseignant=bio,
            annees_experience=annees,
            matiere=matiere,
            niveau=niveau,
            description=description,
            besoins=besoins,
        )

        return jsonify({'success': True, 'data': resultats})

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/matching/batch', methods=['POST'])
def matching_batch():
    """
    Matching de PLUSIEURS enseignants contre une offre.

    multipart/form-data :
      cv_files[]        : fichiers CV (un par enseignant, même clé "cv_files")
      noms_enseignants  : "Nom1,Nom2,Nom3" (ordre = ordre des CV)
      bio_enseignant    : biographies (une par enseignant, même clé, envoyées dans l'ordre)
      annees_experience : années d'expérience par enseignant (même clé, dans l'ordre)
      matiere, niveau, description, besoins : données de l'offre

    Réponse :
      {
        "success": true,
        "resultats": [
          {
            "nom_enseignant": "Jean Dupont",
            "matiere": "Mathématiques",
            "score": 0.724,
            "interpretation": "✅ Bon match ...",
            "scores_details": { ... }
          },
          ...
        ]
      }
    """
    try:
        cv_files = request.files.getlist('cv_files')
        if not cv_files:
            return jsonify({'success': False, 'error': 'Aucun fichier CV reçu (cv_files)'}), 400

        matiere     = request.form.get('matiere', '')
        niveau      = request.form.get('niveau', '')
        description = request.form.get('description', '')
        besoins     = request.form.get('besoins', '')

        if not matiere or not niveau:
            return jsonify({'success': False, 'error': 'matiere et niveau sont obligatoires'}), 400

        noms_raw = request.form.get('noms_enseignants', '')
        noms     = [n.strip() for n in noms_raw.split(',') if n.strip()]

        bios_list   = request.form.getlist('bio_enseignant')
        annees_list = request.form.getlist('annees_experience')

        resultats = []
        for i, cv_file in enumerate(cv_files):
            if cv_file.filename == '':
                continue
            try:
                texte_cv = CVParser.extraire_texte(cv_file)
                sections = CVParser.parser_cv(texte_cv)
            except Exception as ex:
                print(f"⚠️  Erreur CV enseignant {i} : {ex}")
                continue

            nom    = noms[i]   if i < len(noms)       else f"Enseignant {i+1}"
            bio    = bios_list[i]  if i < len(bios_list)  else ''
            try:
                annees = int(annees_list[i]) if i < len(annees_list) else 0
            except ValueError:
                annees = 0

            res = matching_service.matcher_enseignant(
                sections_cv=sections,
                bio_enseignant=bio,
                annees_experience=annees,
                matiere=matiere,
                niveau=niveau,
                description=description,
                besoins=besoins,
            )

            resultats.append({
                'nom_enseignant': nom,
                'matiere':        matiere,
                'score':          res['score'],          # [0-1]
                'score_final':    res['score_final'],    # [0-100]
                'interpretation': res['interpretation'],
                'scores_details': res['scores_details'],
            })

        # Tri décroissant par score
        resultats.sort(key=lambda x: x['score'], reverse=True)

        print(f"✅ Matching batch : {len(resultats)} enseignants analysés")
        return jsonify({'success': True, 'resultats': resultats})

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


# ─────────────────────────────────────────────
#  PAGE DE TEST
# ─────────────────────────────────────────────

HTML_TEST = '''<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>EduLearn – Test Matching Enseignant</title>
<style>
  :root{
    --primary:#4f46e5;--primary-dark:#3730a3;--accent:#10b981;
    --warn:#f59e0b;--danger:#ef4444;--bg:#f1f5f9;
    --card:#fff;--border:#e2e8f0;--text:#1e293b;--muted:#64748b;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:'Segoe UI',system-ui,sans-serif;background:var(--bg);color:var(--text);min-height:100vh}

  /* ── Header ── */
  header{background:linear-gradient(135deg,var(--primary) 0%,#7c3aed 100%);
    padding:28px 24px;text-align:center;color:#fff;
    box-shadow:0 4px 20px rgba(79,70,229,.35)}
  header h1{font-size:2rem;letter-spacing:-.5px}
  header p{opacity:.85;margin-top:6px;font-size:.95rem}

  /* ── Tabs ── */
  .tabs{display:flex;gap:0;background:#fff;border-bottom:2px solid var(--border);
    max-width:960px;margin:32px auto 0;border-radius:12px 12px 0 0;overflow:hidden;
    box-shadow:0 2px 8px rgba(0,0,0,.06)}
  .tab-btn{flex:1;padding:14px;border:none;background:transparent;cursor:pointer;
    font-size:.95rem;font-weight:600;color:var(--muted);transition:.2s}
  .tab-btn.active{background:var(--primary);color:#fff}
  .tab-btn:hover:not(.active){background:var(--bg)}

  /* ── Content ── */
  .tab-content{display:none;max-width:960px;margin:0 auto;background:var(--card);
    border-radius:0 0 12px 12px;padding:32px;
    box-shadow:0 4px 20px rgba(0,0,0,.08)}
  .tab-content.active{display:block}

  /* ── Form helpers ── */
  .grid-2{display:grid;grid-template-columns:1fr 1fr;gap:20px}
  @media(max-width:640px){.grid-2{grid-template-columns:1fr}}
  .form-group{margin-bottom:18px}
  label{display:block;font-weight:600;font-size:.85rem;color:var(--muted);
    text-transform:uppercase;letter-spacing:.04em;margin-bottom:6px}
  input[type=text],input[type=number],textarea,select{
    width:100%;padding:10px 14px;border:1.5px solid var(--border);
    border-radius:8px;font-size:.95rem;background:#fafafa;
    transition:border-color .2s;outline:none}
  input[type=text]:focus,textarea:focus,input[type=number]:focus{
    border-color:var(--primary);background:#fff}
  textarea{resize:vertical;min-height:90px;font-family:inherit}
  input[type=file]{padding:8px;background:#fafafa;border:1.5px dashed var(--border);
    border-radius:8px;width:100%;cursor:pointer}

  /* Enseignant card (batch) */
  .enseignant-card{background:var(--bg);border:1.5px solid var(--border);
    border-radius:10px;padding:18px;margin-bottom:16px;position:relative}
  .enseignant-card h4{margin-bottom:12px;color:var(--primary);font-size:1rem}
  .remove-btn{position:absolute;top:12px;right:14px;background:var(--danger);
    color:#fff;border:none;border-radius:6px;padding:4px 10px;cursor:pointer;font-size:.8rem}
  #addEnseignant{background:var(--bg);border:2px dashed var(--primary);color:var(--primary);
    padding:10px;width:100%;border-radius:8px;cursor:pointer;font-weight:600;
    font-size:.95rem;transition:.2s;margin-bottom:20px}
  #addEnseignant:hover{background:var(--primary);color:#fff}

  /* ── Buttons ── */
  .btn{display:inline-flex;align-items:center;gap:8px;padding:12px 28px;
    border:none;border-radius:8px;font-size:1rem;font-weight:700;cursor:pointer;
    transition:.2s;width:100%;justify-content:center;margin-top:8px}
  .btn-primary{background:var(--primary);color:#fff}
  .btn-primary:hover{background:var(--primary-dark)}
  .btn-primary:disabled{opacity:.6;cursor:not-allowed}

  /* ── Loader ── */
  .loader{display:none;text-align:center;padding:32px;color:var(--muted)}
  .loader.active{display:block}
  .spinner{width:44px;height:44px;border:4px solid var(--border);
    border-top-color:var(--primary);border-radius:50%;
    animation:spin .8s linear infinite;margin:0 auto 14px}
  @keyframes spin{to{transform:rotate(360deg)}}

  /* ── Results ── */
  .results{display:none;margin-top:28px}
  .results.show{display:block}
  .score-hero{text-align:center;padding:28px;background:linear-gradient(135deg,var(--primary),#7c3aed);
    border-radius:12px;color:#fff;margin-bottom:24px}
  .score-hero .big{font-size:3.5rem;font-weight:800;line-height:1}
  .score-hero .label{opacity:.85;margin-top:8px;font-size:1.05rem}
  .score-hero .interp{margin-top:12px;font-size:1.1rem;background:rgba(255,255,255,.15);
    padding:8px 18px;border-radius:20px;display:inline-block}

  .detail-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:14px;margin-bottom:24px}
  @media(max-width:640px){.detail-grid{grid-template-columns:1fr}}
  .detail-card{background:var(--bg);border-radius:10px;padding:16px;
    border:1.5px solid var(--border)}
  .detail-card .d-label{font-size:.78rem;text-transform:uppercase;color:var(--muted);
    font-weight:700;letter-spacing:.06em}
  .detail-card .d-score{font-size:1.8rem;font-weight:800;color:var(--primary);margin-top:4px}
  .detail-card .d-weight{font-size:.8rem;color:var(--muted);margin-top:2px}

  /* Bar chart */
  .bar-wrap{margin-bottom:10px}
  .bar-label{display:flex;justify-content:space-between;font-size:.82rem;
    margin-bottom:3px;color:var(--text)}
  .bar-bg{background:var(--border);border-radius:20px;height:10px;overflow:hidden}
  .bar-fill{height:100%;border-radius:20px;background:var(--primary);
    transition:width .6s ease}

  /* CV sections */
  .cv-section{background:var(--bg);border-radius:8px;padding:14px;
    margin-bottom:10px;border-left:4px solid var(--primary)}
  .cv-section h5{color:var(--primary);margin-bottom:6px;font-size:.9rem}
  .cv-section p{font-size:.82rem;color:var(--muted);white-space:pre-wrap;max-height:120px;
    overflow-y:auto;line-height:1.5}

  /* Batch results */
  .teacher-row{display:flex;align-items:center;gap:16px;background:var(--bg);
    border:1.5px solid var(--border);border-radius:10px;padding:16px;margin-bottom:12px}
  .teacher-rank{font-size:1.5rem;font-weight:800;min-width:40px;text-align:center;
    color:var(--primary)}
  .teacher-info{flex:1}
  .teacher-info .tname{font-weight:700;font-size:1rem}
  .teacher-info .tinterp{font-size:.83rem;color:var(--muted);margin-top:2px}
  .teacher-score{font-size:2rem;font-weight:800;color:var(--primary);min-width:80px;text-align:right}

  .error-box{background:#fef2f2;border:1.5px solid var(--danger);border-radius:8px;
    padding:14px;color:var(--danger);margin-top:16px;display:none}
  .error-box.show{display:block}

  .section-title{font-size:1.05rem;font-weight:700;color:var(--text);
    margin:22px 0 12px;border-bottom:2px solid var(--border);padding-bottom:8px}
</style>
</head>
<body>

<header>
  <h1>🎓 EduLearn – Matching Enseignant / Besoin</h1>
  <p>Évaluez la compatibilité entre le profil d'un enseignant et le besoin d'un parent</p>
</header>

<div class="tabs">
  <button class="tab-btn active" onclick="switchTab('solo')">🔍 Enseignant unique</button>
  <button class="tab-btn"        onclick="switchTab('batch')">👥 Batch (plusieurs)</button>
</div>

<!-- ════════════════════════════ TAB SOLO ════════════════════════════ -->
<div id="tab-solo" class="tab-content active">

  <h3 class="section-title">📋 Besoin du parent (offre)</h3>
  <div class="grid-2">
    <div class="form-group">
      <label>Matière</label>
      <input type="text" id="s-matiere" placeholder="Ex : Mathématiques" required>
    </div>
    <div class="form-group">
      <label>Niveau de l'élève</label>
      <input type="text" id="s-niveau" placeholder="Ex : Terminale, 3ème…">
    </div>
  </div>
  <div class="form-group">
    <label>Description du besoin</label>
    <textarea id="s-description" placeholder="Ex : Mon fils a des difficultés en algèbre et doit passer le BAC dans 3 mois…"></textarea>
  </div>
  <div class="form-group">
    <label>Besoins spécifiques</label>
    <input type="text" id="s-besoins" placeholder="Ex : Préparation BAC, remise à niveau, méthode douce…">
  </div>

  <h3 class="section-title">👨‍🏫 Profil de l'enseignant</h3>
  <div class="form-group">
    <label>CV de l'enseignant (PDF / DOCX / TXT)</label>
    <input type="file" id="s-cv" accept=".pdf,.docx,.txt" required>
  </div>
  <div class="form-group">
    <label>Biographie de l'enseignant</label>
    <textarea id="s-bio" placeholder="Ex : Professeur de mathématiques avec 8 ans d'expérience au lycée, spécialisé en algèbre et géométrie…"></textarea>
  </div>
  <div class="form-group">
    <label>Années d'expérience dans l'enseignement</label>
    <input type="number" id="s-annees" min="0" max="50" value="0">
  </div>

  <button class="btn btn-primary" id="solo-btn" onclick="runSolo()">
    ⚡ Analyser le matching
  </button>

  <div class="loader" id="solo-loader"><div class="spinner"></div><p>Analyse en cours…</p></div>
  <div class="error-box" id="solo-error"></div>

  <div class="results" id="solo-results">
    <div class="score-hero">
      <div class="big" id="sr-score">--</div>
      <div class="label">Score de matching /100</div>
      <div class="interp" id="sr-interp"></div>
    </div>

    <div class="section-title">Détail des critères</div>
    <div class="detail-grid" id="sr-detail"></div>

    <div class="section-title">Visualisation</div>
    <div id="sr-bars"></div>

    <div class="section-title">Sections extraites du CV</div>
    <div id="sr-cv-sections"></div>
  </div>
</div>

<!-- ════════════════════════════ TAB BATCH ════════════════════════════ -->
<div id="tab-batch" class="tab-content">

  <h3 class="section-title">📋 Besoin du parent (offre)</h3>
  <div class="grid-2">
    <div class="form-group">
      <label>Matière</label>
      <input type="text" id="b-matiere" placeholder="Ex : Physique-Chimie">
    </div>
    <div class="form-group">
      <label>Niveau</label>
      <input type="text" id="b-niveau" placeholder="Ex : 1ère S">
    </div>
  </div>
  <div class="form-group">
    <label>Description</label>
    <textarea id="b-description" placeholder="Décrivez le besoin du parent…"></textarea>
  </div>
  <div class="form-group">
    <label>Besoins spécifiques</label>
    <input type="text" id="b-besoins" placeholder="Ex : Préparation examens, méthode bienveillante…">
  </div>

  <h3 class="section-title">👨‍🏫 Enseignants à évaluer</h3>
  <div id="enseignants-container"></div>
  <button id="addEnseignant" onclick="ajouterEnseignant()">➕ Ajouter un enseignant</button>

  <button class="btn btn-primary" id="batch-btn" onclick="runBatch()">
    ⚡ Lancer le matching batch
  </button>

  <div class="loader" id="batch-loader"><div class="spinner"></div><p>Analyse en cours…</p></div>
  <div class="error-box" id="batch-error"></div>
  <div class="results" id="batch-results">
    <div class="section-title">🏆 Classement des enseignants</div>
    <div id="batch-list"></div>
  </div>
</div>

<script>
// ── Tab switching ───────────────────────────────────────────
function switchTab(t) {
  document.querySelectorAll('.tab-btn').forEach((b, i) =>
    b.classList.toggle('active', i === (t === 'solo' ? 0 : 1))
  );
  document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
  document.getElementById('tab-' + t).classList.add('active');
}

// ── Helpers ─────────────────────────────────────────────────
function showErr(id, msg) {
  const el = document.getElementById(id);
  el.textContent = '❌ ' + msg;
  el.classList.add('show');
}
function hideErr(id) {
  document.getElementById(id).classList.remove('show');
}

const LABELS = {
  adequation_matiere_niveau: 'Adéquation matière / niveau',
  experience_enseignement:   'Expérience enseignement',
  formation_diplomes:        'Formation / Diplômes',
  bonus_annees_experience:   "Bonus années d'expérience"
};

// ── SOLO ─────────────────────────────────────────────────────
document.getElementById('solo-btn').addEventListener('click', async function(e) {
  e.preventDefault();
  e.stopPropagation();

  const btn    = this;
  const loader = document.getElementById('solo-loader');
  const resEl  = document.getElementById('solo-results');

  const matiere = document.getElementById('s-matiere').value.trim();
  const cvFile  = document.getElementById('s-cv').files[0];

  hideErr('solo-error');
  resEl.classList.remove('show');

  if (!matiere) { showErr('solo-error', 'Veuillez saisir la matière.'); return; }
  if (!cvFile)  { showErr('solo-error', 'Veuillez sélectionner un fichier CV.'); return; }

  loader.classList.add('active');
  btn.disabled = true;

  const fd = new FormData();
  fd.append('cv_enseignant',    cvFile);
  fd.append('bio_enseignant',   document.getElementById('s-bio').value.trim());
  fd.append('annees_experience',document.getElementById('s-annees').value || '0');
  fd.append('matiere',          matiere);
  fd.append('niveau',           document.getElementById('s-niveau').value.trim());
  fd.append('description',      document.getElementById('s-description').value.trim());
  fd.append('besoins',          document.getElementById('s-besoins').value.trim());

  try {
    const r = await fetch('/api/matching/enseignant', { method: 'POST', body: fd });
    const d = await r.json();
    if (d.success) {
      afficherSolo(d.data);
    } else {
      showErr('solo-error', d.error || 'Erreur inconnue du serveur');
    }
  } catch (err) {
    showErr('solo-error', 'Erreur réseau : ' + err.message);
  } finally {
    loader.classList.remove('active');
    btn.disabled = false;
  }
});

function afficherSolo(data) {
  document.getElementById('sr-score').textContent = data.score_final + ' / 100';
  document.getElementById('sr-interp').textContent = data.interpretation;

  const scores = data.scores_details;
  const poids  = data.ponderations;

  // Cartes détail
  let detHtml = '';
  for (const [k, v] of Object.entries(scores)) {
    detHtml += `<div class="detail-card">
      <div class="d-label">${LABELS[k] || k}</div>
      <div class="d-score">${v}</div>
      <div class="d-weight">Poids : ${poids[k] || '?'}%</div>
    </div>`;
  }
  document.getElementById('sr-detail').innerHTML = detHtml;

  // Barres
  let bHtml = '';
  for (const [k, v] of Object.entries(scores)) {
    bHtml += `<div class="bar-wrap">
      <div class="bar-label"><span>${LABELS[k] || k}</span><span>${v} / 100</span></div>
      <div class="bar-bg"><div class="bar-fill" style="width:${v}%"></div></div>
    </div>`;
  }
  document.getElementById('sr-bars').innerHTML = bHtml;

  // Sections CV extraites
  const cvSections = data.sections_cv_extraites;
  const icons = { specialisation: '🎯', experience: '💼', formation: '🎓' };
  let cvHtml = '';
  for (const [k, v] of Object.entries(cvSections)) {
    cvHtml += `<div class="cv-section">
      <h5>${icons[k] || '📄'} ${k.charAt(0).toUpperCase() + k.slice(1)}</h5>
      <p>${v || '(aucune section trouvée)'}</p>
    </div>`;
  }
  document.getElementById('sr-cv-sections').innerHTML = cvHtml;

  document.getElementById('solo-results').classList.add('show');
  document.getElementById('solo-results').scrollIntoView({ behavior: 'smooth' });
}

// ── BATCH ─────────────────────────────────────────────────────
let ensCount = 0;

function ajouterEnseignant() {
  const i   = ensCount++;
  const div = document.createElement('div');
  div.className = 'enseignant-card';
  div.id = `ens-${i}`;
  div.innerHTML = `
    <h4>Enseignant ${i + 1}</h4>
    <button type="button" class="remove-btn" onclick="this.closest('.enseignant-card').remove()">✕ Retirer</button>
    <div class="form-group">
      <label>Nom complet</label>
      <input type="text" class="ens-nom" placeholder="Ex : Jean Dupont">
    </div>
    <div class="form-group">
      <label>CV (PDF / DOCX / TXT) <span style="color:var(--danger)">*</span></label>
      <input type="file" class="ens-cv" accept=".pdf,.docx,.txt">
    </div>
    <div class="form-group">
      <label>Biographie</label>
      <textarea class="ens-bio" placeholder="Bio de l'enseignant…"></textarea>
    </div>
    <div class="form-group">
      <label>Années d'expérience</label>
      <input type="number" class="ens-annees" min="0" max="50" value="0">
    </div>`;
  document.getElementById('enseignants-container').appendChild(div);
}

document.getElementById('batch-btn').addEventListener('click', async function(e) {
  e.preventDefault();
  e.stopPropagation();

  const btn    = this;
  const loader = document.getElementById('batch-loader');
  const resEl  = document.getElementById('batch-results');

  const matiere = document.getElementById('b-matiere').value.trim();
  hideErr('batch-error');
  resEl.classList.remove('show');

  if (!matiere) { showErr('batch-error', 'Veuillez saisir la matière.'); return; }

  // Collecter uniquement les cartes qui ont un CV sélectionné
  const cardsValides = [...document.querySelectorAll('.enseignant-card')]
    .filter(card => card.querySelector('.ens-cv').files[0]);

  if (cardsValides.length === 0) {
    showErr('batch-error', 'Veuillez sélectionner au moins un fichier CV.');
    return;
  }

  loader.classList.add('active');
  btn.disabled = true;

  const fd   = new FormData();
  const noms = [];

  fd.append('matiere',     matiere);
  fd.append('niveau',      document.getElementById('b-niveau').value.trim());
  fd.append('description', document.getElementById('b-description').value.trim());
  fd.append('besoins',     document.getElementById('b-besoins').value.trim());

  // IMPORTANT : on itère UNIQUEMENT sur les cartes valides
  // cv_files / bio_enseignant / annees_experience sont ajoutés dans le même ordre
  for (const card of cardsValides) {
    const cvFile = card.querySelector('.ens-cv').files[0];
    const nom    = card.querySelector('.ens-nom').value.trim() || 'Inconnu';
    const bio    = card.querySelector('.ens-bio').value.trim();
    const annees = card.querySelector('.ens-annees').value || '0';

    fd.append('cv_files',          cvFile);
    fd.append('bio_enseignant',    bio);
    fd.append('annees_experience', annees);
    noms.push(nom);
  }

  // Les noms en une seule chaîne séparée par virgule
  fd.append('noms_enseignants', noms.join(','));

  try {
    const r = await fetch('/api/matching/batch', { method: 'POST', body: fd });
    const d = await r.json();
    if (d.success) {
      afficherBatch(d.resultats);
    } else {
      showErr('batch-error', d.error || 'Erreur inconnue du serveur');
    }
  } catch (err) {
    showErr('batch-error', 'Erreur réseau : ' + err.message);
  } finally {
    loader.classList.remove('active');
    btn.disabled = false;
  }
});

const MEDALS = ['🥇', '🥈', '🥉'];

function afficherBatch(list) {
  if (!list || list.length === 0) {
    document.getElementById('batch-list').innerHTML = '<p>Aucun résultat retourné.</p>';
    document.getElementById('batch-results').classList.add('show');
    return;
  }

  let html = '';
  list.forEach((t, i) => {
    html += `<div class="teacher-row">
      <div class="teacher-rank">${MEDALS[i] || '#' + (i + 1)}</div>
      <div class="teacher-info">
        <div class="tname">${t.nom_enseignant}</div>
        <div class="tinterp">${t.interpretation}</div>
        <div style="margin-top:8px">
          ${Object.entries(t.scores_details).map(([k, v]) => `
            <div class="bar-wrap" style="margin-bottom:5px">
              <div class="bar-label" style="font-size:.75rem">
                <span>${LABELS[k] || k.replace(/_/g, ' ')}</span>
                <span>${v} / 100</span>
              </div>
              <div class="bar-bg">
                <div class="bar-fill" style="width:${v}%"></div>
              </div>
            </div>`).join('')}
        </div>
      </div>
      <div class="teacher-score">${t.score_final}</div>
    </div>`;
  });

  document.getElementById('batch-list').innerHTML = html;
  document.getElementById('batch-results').classList.add('show');
  document.getElementById('batch-results').scrollIntoView({ behavior: 'smooth' });
}

// Ajouter 2 enseignants par défaut au chargement
ajouterEnseignant();
ajouterEnseignant();
</script>
</body>
</html>'''


@app.route('/test')
def test_page():
    return render_template_string(HTML_TEST)


@app.route('/')
def index():
    return render_template_string(HTML_TEST)


if __name__ == '__main__':
    print("\n" + "="*60)
    print("🎓 EduLearn – API Matching Enseignant / Besoin Parent")
    print("="*60)
    print("📍 Page de test  : http://localhost:5000/test")
    print("📍 Solo endpoint : POST http://localhost:5000/api/matching/enseignant")
    print("📍 Batch endpoint: POST http://localhost:5000/api/matching/batch")
    print("="*60 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)