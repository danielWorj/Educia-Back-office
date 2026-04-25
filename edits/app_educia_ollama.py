from flask import Flask, request, jsonify, render_template_string
import PyPDF2
import docx
import re
import io
import json
import requests as http_requests
import numpy as np
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # Max 16MB

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION OLLAMA
# ─────────────────────────────────────────────────────────────────────────────
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_EMBED_MODEL = "nomic-embed-text"   # Excellent modèle multilingue pour embeddings
# Alternatives possibles : "mxbai-embed-large", "all-minilm"

print("=" * 62)
print("🚀 Educia – API Matching Profil Enseignant  v4.0 (Ollama)")
print(f"   Modèle d'embeddings : {OLLAMA_EMBED_MODEL}")
print(f"   Serveur Ollama      : {OLLAMA_BASE_URL}")
print("=" * 62)


# ─────────────────────────────────────────────────────────────────────────────
# CLIENT OLLAMA  (embeddings)
# ─────────────────────────────────────────────────────────────────────────────
class OllamaClient:
    """Client pour l'API Ollama – génération d'embeddings."""

    def __init__(self, base_url: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.model    = model

    def embed(self, text: str) -> list[float]:
        """
        Appelle /api/embeddings d'Ollama et retourne le vecteur.
        Lève une exception si Ollama n'est pas disponible.
        """
        if not text or not text.strip():
            return []
        try:
            resp = http_requests.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.model, "prompt": text},
                timeout=30,
            )
            resp.raise_for_status()
            return resp.json().get("embedding", [])
        except http_requests.exceptions.ConnectionError:
            raise Exception(
                f"Ollama n'est pas accessible sur {self.base_url}. "
                "Vérifiez qu'Ollama est démarré (`ollama serve`)."
            )
        except http_requests.exceptions.HTTPError as e:
            raise Exception(f"Erreur Ollama HTTP : {e}")

    def health(self) -> bool:
        """Retourne True si Ollama répond correctement."""
        try:
            resp = http_requests.get(f"{self.base_url}/api/tags", timeout=5)
            return resp.status_code == 200
        except Exception:
            return False

    def model_disponible(self) -> bool:
        """Vérifie que le modèle d'embeddings est bien installé."""
        try:
            resp = http_requests.get(f"{self.base_url}/api/tags", timeout=5)
            models = [m["name"].split(":")[0] for m in resp.json().get("models", [])]
            return self.model.split(":")[0] in models
        except Exception:
            return False


ollama = OllamaClient(OLLAMA_BASE_URL, OLLAMA_EMBED_MODEL)


# ─────────────────────────────────────────────────────────────────────────────
# PARSING DU CV  (spécialité, expériences, diplôme)
# ─────────────────────────────────────────────────────────────────────────────
class CVParser:
    """Extraction des sections pertinentes du CV de l'enseignant."""

    @staticmethod
    def extraire_texte_pdf(file) -> str:
        try:
            pdf_reader = PyPDF2.PdfReader(file)
            texte = ""
            for page in pdf_reader.pages:
                texte += page.extract_text() + "\n"
            return texte
        except Exception as e:
            raise Exception(f"Erreur lecture PDF : {str(e)}")

    @staticmethod
    def extraire_texte_docx(file) -> str:
        try:
            doc = docx.Document(file)
            texte = "\n".join([p.text for p in doc.paragraphs])
            return texte
        except Exception as e:
            raise Exception(f"Erreur lecture DOCX : {str(e)}")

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
    def extraire_section(texte: str, mots_cles: list[str]) -> str:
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
            'méthodes', 'présentation', 'spécialité', 'specialite',
        ]
        fin_idx = len(lignes)
        for i in range(debut_idx + 1, len(lignes)):
            ligne_lower = lignes[i].lower().strip()
            if any(sf in ligne_lower for sf in sections_fin) and len(ligne_lower) < 50:
                fin_idx = i
                break

        return '\n'.join(lignes[debut_idx:fin_idx]).strip()

    @staticmethod
    def parser_cv_enseignant(texte_cv: str) -> dict:
        """
        Parse le CV et extrait :
          - specialite  : spécialité / matière enseignée
          - experience  : expériences professionnelles
          - diplome     : formation académique
        """
        return {
            'specialite': CVParser.extraire_section(texte_cv, [
                'spécialité', 'specialite', 'matière', 'matiere',
                'domaine', 'discipline', 'enseignement',
            ]),
            'experience': CVParser.extraire_section(texte_cv, [
                'expérience professionnelle', 'experience professionnelle',
                'expériences', 'experiences', 'parcours professionnel',
                'expérience', 'experience',
            ]),
            'diplome': CVParser.extraire_section(texte_cv, [
                'formation', 'diplômes', 'diplomes', 'diplôme', 'diplome',
                'éducation', 'education', 'parcours académique',
                'études', 'etudes',
            ]),
        }


# ─────────────────────────────────────────────────────────────────────────────
# SERVICE DE MATCHING  (Ollama embeddings)
# ─────────────────────────────────────────────────────────────────────────────
class MatchingService:
    """
    Calcule le Matching de Profil (mP) via embeddings Ollama (nomic-embed-text).

    Critères et pondérations :
      Spécialité                  30%
      Années d'expérience         10%
      Pertinence des expériences  20%
      Bio / méthodes pédagogiques 20%
      Diplôme principal           20%

    Améliorations vs version SentenceTransformer / Solon :
      - Modèle nomic-embed-text : meilleur sur le français éducatif
      - Contexte offre enrichi pour chaque critère
      - Similarité cosinus normalisée avec remapping [0.3–1.0] → [0–10]
        pour éviter les scores artificiellement bas
    """

    POIDS = {
        'specialite':             0.30,
        'annees_experience':      0.10,
        'pertinence_experience':  0.20,
        'bio':                    0.20,
        'diplome':                0.20,
    }

    # Remapping de la plage réelle de cosinus vers [0–10]
    # Les embeddings textuels donnent rarement < 0.3 même pour textes dissimilaires
    COS_MIN = 0.30   # score cosinus considéré comme 0/10
    COS_MAX = 1.00   # score cosinus considéré comme 10/10

    def __init__(self, client: OllamaClient):
        self.client = client

    # ── Cosinus ──────────────────────────────────────────────────────────────
    @staticmethod
    def _cosinus(v1: list[float], v2: list[float]) -> float:
        a, b = np.array(v1), np.array(v2)
        norme = np.linalg.norm(a) * np.linalg.norm(b)
        if norme == 0:
            return 0.0
        return float(np.dot(a, b) / norme)

    def calculer_similarite(self, texte1: str, texte2: str) -> float:
        """
        Retourne un score 0–10 basé sur la similarité cosinus des embeddings Ollama.
        Applique un remapping linéaire [COS_MIN, COS_MAX] → [0, 10]
        pour maximiser la discrimination entre profils.
        """
        if not texte1 or not texte1.strip() or not texte2 or not texte2.strip():
            return 0.0
        emb1 = self.client.embed(texte1)
        emb2 = self.client.embed(texte2)
        if not emb1 or not emb2:
            return 0.0
        cos = self._cosinus(emb1, emb2)
        # Remapping
        score = (cos - self.COS_MIN) / (self.COS_MAX - self.COS_MIN) * 10.0
        return round(max(0.0, min(10.0, score)), 2)

    # ── Barème années d'expérience ────────────────────────────────────────────
    @staticmethod
    def normaliser_annees_experience(annees) -> float:
        try:
            annees = float(annees)
        except (ValueError, TypeError):
            return 0.0
        if annees <= 1:   return 2.0
        if annees <= 3:   return 4.0
        if annees <= 6:   return 6.0
        if annees <= 10:  return 8.0
        return 10.0

    # ── Calcul mP ─────────────────────────────────────────────────────────────
    def calculer_matching_profil(
        self,
        sections_cv: dict,
        bio_enseignant: str,
        offre: dict,
        annees_experience,
    ) -> dict:
        """
        Calcule le score de matching profil (mP) sur 10.

        Chaque critère sémantique compare un texte du CV / profil enseignant
        à un contexte offre enrichi spécifique au critère.
        """
        matiere   = offre.get('matiere', '')
        niveau    = offre.get('niveau',  '')
        bio_offre = offre.get('bio',     '')

        # Contexte enrichi pour les comparaisons sémantiques
        # On construit des contextes différents selon le critère
        contexte_complet = (
            f"Matière enseignée : {matiere}. "
            f"Niveau de l'élève : {niveau}. "
            f"Besoins : {bio_offre}."
        )

        # Contexte spécialité : matière + niveau + mots du domaine extraits de la bio offre
        contexte_specialite = (
            f"Enseignant spécialisé en {matiere}, niveau {niveau}. "
            f"{bio_offre}"
        )

        # Contexte diplôme : on met en avant la matière académique
        contexte_diplome = (
            f"Diplôme en {matiere} ou sciences connexes. "
            f"Niveau académique requis pour enseigner en {niveau}."
        )

        # 1. Spécialité (30%)
        texte_specialite = (
            sections_cv.get('specialite') or
            sections_cv.get('experience', '')
        )
        score_specialite = self.calculer_similarite(
            texte_specialite,
            contexte_specialite,
        )

        # 2. Années d'expérience (10%)
        score_annees = self.normaliser_annees_experience(annees_experience)

        # 3. Pertinence des expériences (20%)
        score_experience = self.calculer_similarite(
            sections_cv.get('experience', ''),
            contexte_complet,
        )

        # 4. Bio / méthodes pédagogiques (20%)
        score_bio = self.calculer_similarite(
            bio_enseignant,
            contexte_complet,
        )

        # 5. Diplôme (20%)
        score_diplome = self.calculer_similarite(
            sections_cv.get('diplome', ''),
            contexte_diplome,
        )

        # Score mP pondéré
        mP = round(
            score_specialite   * self.POIDS['specialite']            +
            score_annees       * self.POIDS['annees_experience']     +
            score_experience   * self.POIDS['pertinence_experience'] +
            score_bio          * self.POIDS['bio']                   +
            score_diplome      * self.POIDS['diplome'],
            2,
        )

        return {
            'mP': mP,
            'scores_details': {
                'specialite':            score_specialite,
                'annees_experience':     score_annees,
                'pertinence_experience': score_experience,
                'bio':                   score_bio,
                'diplome':               score_diplome,
            },
            'ponderations_pct': {
                'specialite':            30,
                'annees_experience':     10,
                'pertinence_experience': 20,
                'bio':                   20,
                'diplome':               20,
            },
        }


# Initialisation du service
matching_service = MatchingService(ollama)


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/api/health', methods=['GET'])
def health_check():
    ollama_ok      = ollama.health()
    modele_ok      = ollama.model_disponible() if ollama_ok else False
    return jsonify({
        'status':          'healthy' if ollama_ok else 'degraded',
        'plateforme':      'Educia',
        'moteur':          'Ollama',
        'modele_embed':    OLLAMA_EMBED_MODEL,
        'ollama_online':   ollama_ok,
        'modele_installe': modele_ok,
        'version':         '4.0',
        'scope':           'matching_profil_uniquement',
        'conseil':         (
            f"Exécutez : ollama pull {OLLAMA_EMBED_MODEL}"
            if not modele_ok else "OK"
        ),
    })


# ── /api/matching/enseignant ─────────────────────────────────────────────────
@app.route('/api/matching/enseignant', methods=['POST'])
def matching_enseignant():
    """
    Calcule le matching de profil (mP) entre une OffreRepetition et un Enseignant.

    Form-data attendu :
      Fichier :
        cv_enseignant        : CV de l'enseignant (PDF, DOCX ou TXT)

      Données enseignant :
        bio_enseignant       : Bio / méthodes pédagogiques de l'enseignant
        annees_experience    : Années d'expérience déclarées (int, défaut 0)
        statut_verifie       : "true" | "false"
        section_enseignant   : "francophone" | "anglophone"

      Données offre :
        matiere              : Intitulé de la matière
        niveau               : Niveau de l'élève
        description          : Bio / description de l'offre
        section_demandee     : Section linguistique souhaitée (optionnel)
    """
    try:
        # ── Filtre 1 : statut vérifié ─────────────────────────────────────────
        statut_verifie = request.form.get('statut_verifie', 'false').lower() == 'true'
        if not statut_verifie:
            return jsonify({
                'success': False,
                'error':   'Enseignant non vérifié : exclu du matching.',
            }), 400

        # ── Filtre 2 : section ────────────────────────────────────────────────
        section_enseignant = request.form.get('section_enseignant', '').lower().strip()
        section_demandee   = request.form.get('section_demandee',   '').lower().strip()
        if section_enseignant and section_demandee and section_enseignant != section_demandee:
            return jsonify({
                'success': False,
                'error':   (
                    f"Incompatibilité de section : enseignant '{section_enseignant}' "
                    f"/ demande '{section_demandee}'."
                ),
            }), 400

        # ── CV ────────────────────────────────────────────────────────────────
        if 'cv_enseignant' not in request.files:
            return jsonify({'success': False, 'error': 'Fichier CV manquant (cv_enseignant).'}), 400
        cv_file = request.files['cv_enseignant']
        if not cv_file or cv_file.filename == '':
            return jsonify({'success': False, 'error': 'Aucun fichier CV sélectionné.'}), 400

        texte_cv    = CVParser.extraire_texte(cv_file)
        sections_cv = CVParser.parser_cv_enseignant(texte_cv)

        # ── Bio enseignant ────────────────────────────────────────────────────
        bio_enseignant = request.form.get('bio_enseignant', '').strip()
        if not bio_enseignant:
            bio_enseignant = request.form.get('bio', '').strip()

        # ── Données offre ─────────────────────────────────────────────────────
        matiere     = request.form.get('matiere',     '').strip()
        niveau      = request.form.get('niveau',      '').strip()
        description = request.form.get('description', '').strip()

        if not matiere:
            return jsonify({'success': False, 'error': 'Le champ "matiere" est obligatoire.'}), 400

        offre = {'matiere': matiere, 'niveau': niveau, 'bio': description}

        annees_experience = request.form.get('annees_experience', 0)

        # ── Calcul ────────────────────────────────────────────────────────────
        resultat = matching_service.calculer_matching_profil(
            sections_cv=sections_cv,
            bio_enseignant=bio_enseignant,
            offre=offre,
            annees_experience=annees_experience,
        )

        mP = resultat['mP']

        if   mP >= 8: interpretation = "Excellent match — Enseignant fortement recommandé"
        elif mP >= 6: interpretation = "Bon match — Enseignant qualifié"
        elif mP >= 4: interpretation = "Match moyen — À considérer avec réserve"
        else:         interpretation = "Faible match — Enseignant peu adapté"

        def apercu(t, n=200):
            return (t[:n] + '…') if len(t) > n else t

        data = {
            'score_final':      mP,
            'mP':               mP,
            'scores_details':   resultat['scores_details'],
            'ponderations_pct': resultat['ponderations_pct'],
            'interpretation':   interpretation,
            'sections_cv_extraites': {
                'specialite': apercu(sections_cv.get('specialite', '')),
                'experience': apercu(sections_cv.get('experience', '')),
                'diplome':    apercu(sections_cv.get('diplome',    '')),
            },
        }
        return jsonify({'success': True, 'data': data}), 200

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


# ── /api/matching/batch ──────────────────────────────────────────────────────
@app.route('/api/matching/batch', methods=['POST'])
def matching_batch():
    """
    Calcule le matching pour plusieurs enseignants en une seule requête.

    Form-data attendu :
      cv_files[]           : Un ou plusieurs CVs (PDF, DOCX ou TXT)
      noms_enseignants     : Noms séparés par des virgules (même ordre que cv_files[])
      bios_enseignants     : Bios séparées par "|||"
      annees_experience    : Valeurs séparées par virgules
      statuts_verifies     : "true,true,false,…"
      sections_enseignants : "francophone,anglophone,…"
      matiere              : Matière de l'offre
      niveau               : Niveau de l'élève
      description          : Bio / description de l'offre
      section_demandee     : Section linguistique souhaitée
    """
    try:
        matiere     = request.form.get('matiere',     '').strip()
        niveau      = request.form.get('niveau',      '').strip()
        description = request.form.get('description', '').strip()
        section_demandee = request.form.get('section_demandee', '').lower().strip()

        if not matiere:
            return jsonify({'success': False, 'error': 'Le champ "matiere" est obligatoire.'}), 400

        offre = {'matiere': matiere, 'niveau': niveau, 'bio': description}

        noms_raw    = request.form.get('noms_enseignants',  '')
        bios_raw    = request.form.get('bios_enseignants',  '')
        annees_raw  = request.form.get('annees_experience', '')
        statuts_raw = request.form.get('statuts_verifies',  '')
        sections_raw = request.form.get('sections_enseignants', '')

        noms    = [n.strip() for n in noms_raw.split(',')    if n.strip()]
        bios    = [b.strip() for b in bios_raw.split('|||')] if bios_raw else []
        annees  = [a.strip() for a in annees_raw.split(',')]  if annees_raw else []
        statuts = [s.strip().lower() == 'true' for s in statuts_raw.split(',')] if statuts_raw else []
        sections = [s.strip().lower() for s in sections_raw.split(',')] if sections_raw else []

        cv_files = request.files.getlist('cv_files') or request.files.getlist('cv_files[]')

        if not cv_files:
            return jsonify({'success': False, 'error': 'Aucun fichier CV fourni (cv_files[]).'}), 400
        if not noms:
            return jsonify({'success': False, 'error': 'Le champ "noms_enseignants" est obligatoire.'}), 400
        if len(cv_files) != len(noms):
            return jsonify({
                'success': False,
                'error':   f'{len(cv_files)} CV(s) reçu(s) mais {len(noms)} nom(s) fourni(s).',
            }), 400

        resultats = []

        for i, (cv_file, nom) in enumerate(zip(cv_files, noms)):
            statut_ok = statuts[i] if i < len(statuts) else True
            if not statut_ok:
                print(f"⚠️  {nom} : non vérifié, ignoré.")
                continue

            section_ens = sections[i] if i < len(sections) else ''
            if section_ens and section_demandee and section_ens != section_demandee:
                print(f"⚠️  {nom} : section incompatible, ignoré.")
                continue

            try:
                texte_cv    = CVParser.extraire_texte(cv_file)
                sections_cv = CVParser.parser_cv_enseignant(texte_cv)
            except Exception as parse_err:
                print(f"⚠️  {nom} : erreur lecture CV — {parse_err}")
                continue

            bio_enseignant    = bios[i]   if i < len(bios)   else ''
            annees_experience = annees[i] if i < len(annees) else 0

            resultat = matching_service.calculer_matching_profil(
                sections_cv=sections_cv,
                bio_enseignant=bio_enseignant,
                offre=offre,
                annees_experience=annees_experience,
            )
            mP = resultat['mP']

            if   mP >= 8: interpretation = "Excellent match — Enseignant fortement recommandé"
            elif mP >= 6: interpretation = "Bon match — Enseignant qualifié"
            elif mP >= 4: interpretation = "Match moyen — À considérer avec réserve"
            else:         interpretation = "Faible match — Enseignant peu adapté"

            resultats.append({
                'nom_enseignant': nom,
                'matiere':        matiere,
                'score':          mP,
                'interpretation': interpretation,
                'scores_details': resultat['scores_details'],
            })

        resultats.sort(key=lambda x: x['score'], reverse=True)
        print(f"✅ Batch terminé : {len(resultats)} enseignant(s) analysé(s)")
        return jsonify({'success': True, 'resultats': resultats}), 200

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# TEMPLATE HTML
# ─────────────────────────────────────────────────────────────────────────────
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Educia – Matching Profil Enseignant (Ollama)</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #1a6e3c 0%, #27ae60 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            max-width: 960px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            overflow: hidden;
        }
        .header {
            background: linear-gradient(135deg, #1a6e3c 0%, #27ae60 100%);
            color: white;
            padding: 40px;
            text-align: center;
        }
        .header h1 { font-size: 2.1em; margin-bottom: 8px; }
        .header p  { opacity: 0.9; font-size: 1em; }
        .badge {
            display: inline-block;
            background: rgba(255,255,255,0.25);
            border-radius: 20px;
            padding: 4px 14px;
            font-size: 0.82em;
            margin-top: 10px;
        }
        .ollama-badge {
            display: inline-block;
            background: rgba(255,255,255,0.15);
            border: 1px solid rgba(255,255,255,0.4);
            border-radius: 20px;
            padding: 4px 14px;
            font-size: 0.8em;
            margin-top: 6px;
            margin-left: 8px;
        }
        .content { padding: 40px; }
        .section { margin-bottom: 30px; }
        .section h2 {
            color: #1a6e3c;
            margin-bottom: 15px;
            font-size: 1.3em;
            border-bottom: 2px solid #27ae60;
            padding-bottom: 8px;
        }
        .row { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
        .form-group { margin-bottom: 16px; }
        label {
            display: block;
            font-weight: 600;
            margin-bottom: 6px;
            color: #333;
            font-size: 0.93em;
        }
        input[type="file"] {
            width: 100%;
            padding: 12px;
            border: 2px dashed #27ae60;
            border-radius: 8px;
            background: #f4fbf7;
            cursor: pointer;
        }
        input[type="text"], input[type="number"], textarea, select {
            width: 100%;
            padding: 10px 12px;
            border: 2px solid #e0e0e0;
            border-radius: 8px;
            font-family: inherit;
            font-size: 14px;
            resize: vertical;
            transition: border-color 0.3s;
        }
        input:focus, textarea:focus, select:focus {
            outline: none;
            border-color: #27ae60;
        }
        button {
            background: linear-gradient(135deg, #1a6e3c 0%, #27ae60 100%);
            color: white;
            border: none;
            padding: 15px 40px;
            font-size: 1.1em;
            font-weight: 600;
            border-radius: 8px;
            cursor: pointer;
            width: 100%;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        button:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 20px rgba(39,174,96,0.3);
        }
        .loader { display: none; text-align: center; padding: 30px; }
        .loader.active { display: block; }
        .spinner {
            width: 50px; height: 50px;
            border: 4px solid #f3f3f3;
            border-top: 4px solid #27ae60;
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin: 0 auto 15px;
        }
        @keyframes spin { to { transform: rotate(360deg); } }
        .error {
            display: none;
            background: #ffebee;
            border: 1px solid #f44336;
            border-radius: 8px;
            padding: 15px;
            color: #c62828;
            margin-top: 20px;
        }
        .error.show { display: block; }
        .results { display: none; margin-top: 30px; }
        .results.show { display: block; }
        .score-final {
            background: linear-gradient(135deg, #1a6e3c, #27ae60);
            color: white;
            border-radius: 16px;
            padding: 30px;
            text-align: center;
            margin-bottom: 25px;
        }
        .mP-label    { font-size: 0.95em; opacity: 0.85; margin-bottom: 5px; }
        .score-number { font-size: 4em; font-weight: 700; }
        .interpretation { font-size: 1.1em; margin-top: 10px; }
        .scores-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 15px;
            margin-bottom: 25px;
        }
        .score-card {
            background: #f4fbf7;
            border: 1px solid #c8e6c9;
            border-radius: 12px;
            padding: 18px;
            text-align: center;
        }
        .score-card h3  { color: #1a6e3c; font-size: 0.88em; margin-bottom: 8px; }
        .score-card .val { font-size: 2em; font-weight: 700; color: #27ae60; }
        .score-card .wgt { font-size: 0.78em; color: #888; margin-top: 4px; }
        .sections-extraites { margin-top: 20px; }
        .section-preview {
            background: white;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 10px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        }
        .section-preview h4 { color: #1a6e3c; margin-bottom: 6px; }
        .section-preview p  { color: #666; font-size: 0.88em; line-height: 1.5; }
        .note {
            background: #fffde7;
            border-left: 4px solid #f9a825;
            border-radius: 6px;
            padding: 10px 14px;
            font-size: 0.85em;
            color: #5d4037;
            margin-bottom: 16px;
        }
        .info-ollama {
            background: #e8f5e9;
            border-left: 4px solid #27ae60;
            border-radius: 6px;
            padding: 10px 14px;
            font-size: 0.85em;
            color: #1b5e20;
            margin-bottom: 20px;
        }
        @media (max-width: 640px) {
            .row { grid-template-columns: 1fr; }
            .header h1 { font-size: 1.6em; }
            .content { padding: 20px; }
        }
    </style>
</head>
<body>
<div class="container">

    <div class="header">
        <h1>🎓 Educia – Matching Profil Enseignant</h1>
        <p>Analyse sémantique de la correspondance enseignant / offre de répétition</p>
        <span class="badge">Score mP (matching profil) · Localisation traitée séparément</span>
        <span class="ollama-badge">⚡ Propulsé par Ollama · nomic-embed-text</span>
    </div>

    <div class="content">

        <div class="info-ollama">
            ✅ Ce moteur utilise <strong>Ollama + nomic-embed-text</strong> pour des embeddings
            multilingues de haute qualité, bien adaptés au vocabulaire scolaire camerounais.
            Assurez-vous qu'Ollama est démarré : <code>ollama serve</code> et que le modèle
            est installé : <code>ollama pull nomic-embed-text</code>
        </div>

        <form id="matchingForm" enctype="multipart/form-data">

            <!-- Filtres préalables -->
            <div class="section">
                <h2>🔍 Filtres Préalables</h2>
                <div class="row">
                    <div class="form-group">
                        <label>Statut de l'enseignant</label>
                        <select name="statut_verifie">
                            <option value="true">✅ Vérifié</option>
                            <option value="false">❌ Non vérifié</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Section enseignant</label>
                        <select name="section_enseignant">
                            <option value="francophone">Francophone</option>
                            <option value="anglophone">Anglophone</option>
                        </select>
                    </div>
                </div>
                <div class="row">
                    <div class="form-group">
                        <label>Section demandée (offre)</label>
                        <select name="section_demandee">
                            <option value="francophone">Francophone</option>
                            <option value="anglophone">Anglophone</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Années d'expérience déclarées</label>
                        <input type="number" name="annees_experience" min="0" max="50"
                               placeholder="Ex : 6" value="0">
                    </div>
                </div>
            </div>

            <!-- CV Enseignant -->
            <div class="section">
                <h2>📄 CV de l'Enseignant</h2>
                <div class="form-group">
                    <label>Télécharger le CV (PDF, DOCX, TXT)</label>
                    <input type="file" name="cv_enseignant" accept=".pdf,.docx,.txt" required>
                </div>
            </div>

            <!-- Bio enseignant -->
            <div class="section">
                <h2>✍️ Bio de l'Enseignant</h2>
                <div class="note">
                    ℹ️ La biographie est transmise directement en paramètre — elle n'est pas
                    extraite du CV. Elle correspond au champ <code>bio</code> du profil
                    enseignant en base de données.
                </div>
                <div class="form-group">
                    <label>Bio / Méthodes pédagogiques (bio_enseignant)</label>
                    <textarea name="bio_enseignant" rows="4"
                              placeholder="Ex : Enseignant de Physique-Chimie avec 6 ans d'expérience au lycée, spécialisé en mécanique, ondes et préparation au Baccalauréat…"></textarea>
                </div>
            </div>

            <!-- Données de l'offre -->
            <div class="section">
                <h2>📋 Offre de Répétition</h2>
                <div class="row">
                    <div class="form-group">
                        <label>Matière (MatiereOffre.matiere.intitule)</label>
                        <input type="text" name="matiere"
                               placeholder="Ex : Physique, Mathématiques…" required>
                    </div>
                    <div class="form-group">
                        <label>Niveau de l'élève</label>
                        <input type="text" name="niveau"
                               placeholder="Ex : Terminale, 3ème…">
                    </div>
                </div>
                <div class="form-group">
                    <label>Description / Bio de l'offre (OffreRepetition.bio)</label>
                    <textarea name="description" rows="4"
                              placeholder="Ex : Mon fils est en Terminale C et a des difficultés en mécanique et en ondes. Il passe le BAC en juin. Nous cherchons un répétiteur patient et disponible les week-ends à Douala…"></textarea>
                </div>
            </div>

            <button type="submit" id="submitBtn">🚀 Calculer le Matching de Profil (mP)</button>
        </form>

        <div class="loader" id="loader">
            <div class="spinner"></div>
            <p>Analyse sémantique Ollama en cours…</p>
        </div>

        <div class="error" id="error"></div>

        <div class="results" id="results">
            <div class="score-final">
                <div class="mP-label">Score de matching profil (mP)</div>
                <div class="score-number" id="scoreFinal">--</div>
                <div style="font-size:0.82em;opacity:0.8;margin-top:6px;">sur 10 · Localisation (mL) traitée séparément</div>
                <div class="interpretation" id="interpretation"></div>
            </div>

            <h3 style="color:#1a6e3c;margin-bottom:15px;">Détail des 5 Critères de mP</h3>
            <div class="scores-grid">
                <div class="score-card">
                    <h3>Spécialité</h3>
                    <div class="val" id="scoreSpecialite">--</div>
                    <div class="wgt">30%</div>
                </div>
                <div class="score-card">
                    <h3>Années d'expérience</h3>
                    <div class="val" id="scoreAnnees">--</div>
                    <div class="wgt">10%</div>
                </div>
                <div class="score-card">
                    <h3>Pertinence expériences</h3>
                    <div class="val" id="scoreExperience">--</div>
                    <div class="wgt">20%</div>
                </div>
                <div class="score-card">
                    <h3>Bio / Méthodes</h3>
                    <div class="val" id="scoreBio">--</div>
                    <div class="wgt">20%</div>
                </div>
                <div class="score-card">
                    <h3>Diplôme</h3>
                    <div class="val" id="scoreDiplome">--</div>
                    <div class="wgt">20%</div>
                </div>
            </div>

            <div class="sections-extraites">
                <h3 style="color:#1a6e3c;margin-bottom:15px;">Sections Extraites du CV</h3>
                <div class="section-preview">
                    <h4>🎯 Spécialité</h4>
                    <p id="extractSpecialite">…</p>
                </div>
                <div class="section-preview">
                    <h4>📊 Expériences</h4>
                    <p id="extractExperience">…</p>
                </div>
                <div class="section-preview">
                    <h4>🎓 Diplôme</h4>
                    <p id="extractDiplome">…</p>
                </div>
            </div>
        </div>
    </div>
</div>

<script>
    const form      = document.getElementById('matchingForm');
    const loader    = document.getElementById('loader');
    const results   = document.getElementById('results');
    const errorDiv  = document.getElementById('error');
    const submitBtn = document.getElementById('submitBtn');

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        results.classList.remove('show');
        errorDiv.classList.remove('show');
        loader.classList.add('active');
        submitBtn.disabled = true;

        try {
            const resp = await fetch('/api/matching/enseignant', {
                method: 'POST',
                body: new FormData(form),
            });
            const data = await resp.json();
            if (resp.ok && data.success) {
                afficherResultats(data.data);
            } else {
                afficherErreur(data.error || 'Erreur inconnue');
            }
        } catch (err) {
            afficherErreur('Erreur de connexion : ' + err.message);
        } finally {
            loader.classList.remove('active');
            submitBtn.disabled = false;
        }
    });

    function afficherResultats(d) {
        document.getElementById('scoreFinal').textContent     = d.mP + '/10';
        document.getElementById('interpretation').textContent = d.interpretation;

        const det = d.scores_details;
        document.getElementById('scoreSpecialite').textContent = det.specialite;
        document.getElementById('scoreAnnees').textContent     = det.annees_experience;
        document.getElementById('scoreExperience').textContent = det.pertinence_experience;
        document.getElementById('scoreBio').textContent        = det.bio;
        document.getElementById('scoreDiplome').textContent    = det.diplome;

        const ext = d.sections_cv_extraites;
        document.getElementById('extractSpecialite').textContent = ext.specialite || 'Aucune section trouvée';
        document.getElementById('extractExperience').textContent = ext.experience || 'Aucune section trouvée';
        document.getElementById('extractDiplome').textContent    = ext.diplome    || 'Aucune section trouvée';

        results.classList.add('show');
    }

    function afficherErreur(msg) {
        errorDiv.textContent = '❌ ' + msg;
        errorDiv.classList.add('show');
    }
</script>
</body>
</html>
'''

if __name__ == '__main__':
    print("\n" + "=" * 62)
    print("🚀 Educia – API Matching Profil Enseignant  v4.0 (Ollama)")
    print("=" * 62)
    print(f"📍 UI    : http://localhost:5000")
    print(f"📍 API   : POST http://localhost:5000/api/matching/enseignant")
    print(f"📍 Batch : POST http://localhost:5000/api/matching/batch")
    print(f"📍 Health: GET  http://localhost:5000/api/health")
    print("=" * 62)
    print()
    print("⚙️  Prérequis Ollama :")
    print(f"   1. ollama serve")
    print(f"   2. ollama pull {OLLAMA_EMBED_MODEL}")
    print("=" * 62 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)