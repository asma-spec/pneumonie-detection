import os
import io
import numpy as np
from datetime import datetime
from flask import Flask, request, render_template, jsonify, send_file
import tensorflow as tf
from groq import Groq
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                 Table, TableStyle, HRFlowable)
from reportlab.lib.units import cm

app = Flask(__name__)

# Charger le modèle
model = tf.saved_model.load('saved_model')
infer = model.signatures['serving_default']
print("✅ Modèle CNN chargé !")

# Configurer Groq
groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'radio' not in request.files:
        return jsonify({'erreur': 'Aucune radio envoyée'})

    file = request.files['radio']
    os.makedirs('uploads', exist_ok=True)
    filepath = os.path.join('uploads', file.filename)
    file.save(filepath)

    # Préparer l'image
    img = tf.keras.preprocessing.image.load_img(
        filepath, target_size=(150, 150)
    )
    img_array = tf.keras.preprocessing.image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    img_tensor = tf.constant(img_array, dtype=tf.float32)

    # Prédiction CNN
    result = infer(img_tensor)
    prediction = list(result.values())[0].numpy()[0][0]

    if prediction > 0.5:
        diagnostic_cnn = 'Pneumonie'
        confiance = round(float(prediction) * 100, 2)
    else:
        diagnostic_cnn = 'Normal'
        confiance = round((1 - float(prediction)) * 100, 2)

    # Récupérer le questionnaire
    nom           = request.form.get('nom', 'Inconnu')
    age           = request.form.get('age', 'Non renseigné')
    sexe          = request.form.get('sexe', 'Non renseigné')
    fumeur        = request.form.get('fumeur', 'Non')
    fievre        = request.form.get('fievre', 'Non')
    temperature   = request.form.get('temperature', 'Non renseigné')
    toux          = request.form.get('toux', 'Non')
    essoufflement = request.form.get('essoufflement', 'Non')
    douleur       = request.form.get('douleur', '0')
    duree         = request.form.get('duree', 'Non renseigné')
    antecedents   = request.form.get('antecedents', 'Aucun')
    medicaments   = request.form.get('medicaments', 'Aucun')
    spo2          = request.form.get('spo2', 'Non renseigné')

    # Analyse Groq
    prompt = f"""
Tu es un assistant médical expert en pneumologie.
Voici les données d'un patient :

RÉSULTAT CNN : {diagnostic_cnn} (confiance : {confiance}%)

INFORMATIONS PATIENT :
- Nom : {nom}
- Age : {age} ans
- Sexe : {sexe}
- Fumeur : {fumeur}

SYMPTÔMES :
- Fièvre : {fievre}
- Température : {temperature}°C
- Toux : {toux}
- Essoufflement : {essoufflement}
- Douleur thoracique : {douleur}/10
- Durée des symptômes : {duree} jours

ANTÉCÉDENTS : {antecedents}
MÉDICAMENTS EN COURS : {medicaments}
SATURATION OXYGÈNE : {spo2}%

Génère un rapport médical structuré en français avec :
1. Analyse du diagnostic CNN
2. Interprétation des symptômes
3. Facteurs aggravants détectés
4. Niveau d'urgence (Faible / Modéré / Élevé)
5. Recommandations concrètes

Termine toujours par :
"⚠️ Ce rapport est une aide au diagnostic, pas un avis médical définitif."
"""

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1000
        )
        analyse_ia = response.choices[0].message.content
    except Exception as e:
        analyse_ia = f"Erreur analyse IA : {str(e)}"

    return jsonify({
        'diagnostic_cnn': diagnostic_cnn,
        'confiance': confiance,
        'analyse_ia': analyse_ia,
        'patient': {
            'nom': nom,
            'age': age,
            'sexe': sexe,
            'fumeur': fumeur,
            'fievre': fievre,
            'temperature': temperature,
            'toux': toux,
            'essoufflement': essoufflement,
            'douleur': douleur,
            'duree': duree,
            'antecedents': antecedents,
            'medicaments': medicaments,
            'spo2': spo2
        }
    })


@app.route('/generate_pdf', methods=['POST'])
def generate_pdf():
    data = request.json
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        rightMargin=2*cm, leftMargin=2*cm,
        topMargin=2*cm, bottomMargin=2*cm
    )
    styles = getSampleStyleSheet()
    elements = []

    title_style = ParagraphStyle(
        'Title', parent=styles['Title'],
        fontSize=18,
        textColor=colors.HexColor('#2c3e50'),
        spaceAfter=10
    )
    normal_style = ParagraphStyle(
        'Normal', parent=styles['Normal'],
        fontSize=11, spaceAfter=6
    )
    section_style = ParagraphStyle(
        'Section', parent=styles['Heading2'],
        fontSize=13,
        textColor=colors.HexColor('#2980b9'),
        spaceAfter=6
    )

    # En-tête
    elements.append(Paragraph(
        "RAPPORT D'ANALYSE MÉDICALE", title_style
    ))
    elements.append(Paragraph(
        f"Date : {datetime.now().strftime('%d/%m/%Y à %H:%M')}",
        normal_style
    ))
    elements.append(HRFlowable(
        width="100%", thickness=2,
        color=colors.HexColor('#2980b9')
    ))
    elements.append(Spacer(1, 0.4*cm))

    # Infos patient
    elements.append(Paragraph("INFORMATIONS PATIENT", section_style))
    patient = data['patient']
    patient_data = [
        ['Nom', patient['nom']],
        ['Age', f"{patient['age']} ans"],
        ['Sexe', patient['sexe']],
        ['Fumeur', patient['fumeur']],
    ]
    t = Table(patient_data, colWidths=[5*cm, 12*cm])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#eaf4fb')),
        ('TEXTCOLOR', (0, 0), (0, -1), colors.HexColor('#2c3e50')),
        ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('ROWBACKGROUNDS', (0, 0), (-1, -1),
         [colors.white, colors.HexColor('#f8f9fa')]),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#bdc3c7')),
        ('PADDING', (0, 0), (-1, -1), 6),
    ]))
    elements.append(t)
    elements.append(Spacer(1, 0.4*cm))

    # Résultat CNN
    elements.append(Paragraph("RÉSULTAT CNN", section_style))
    cnn_color = '#e74c3c' if data['diagnostic_cnn'] == 'Pneumonie' \
        else '#27ae60'
    cnn_data = [[
        f"Diagnostic : {data['diagnostic_cnn']}",
        f"Confiance : {data['confiance']}%"
    ]]
    cnn_t = Table(cnn_data, colWidths=[8.5*cm, 8.5*cm])
    cnn_t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor(cnn_color)),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.white),
        ('FONTNAME', (0, 0), (-1, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 13),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('PADDING', (0, 0), (-1, -1), 10),
    ]))
    elements.append(cnn_t)
    elements.append(Spacer(1, 0.4*cm))

    # Symptômes
    elements.append(Paragraph("SYMPTÔMES RAPPORTÉS", section_style))
    sym_data = [
        ['Fièvre', patient['fievre'],
         'Température', f"{patient['temperature']}°C"],
        ['Toux', patient['toux'],
         'Essoufflement', patient['essoufflement']],
        ['Douleur', f"{patient['douleur']}/10",
         'Durée', f"{patient['duree']} jours"],
        ['SpO2', f"{patient['spo2']}%",
         'Médicaments', patient['medicaments']],
    ]
    sym_t = Table(sym_data, colWidths=[4*cm, 4.5*cm, 4*cm, 4.5*cm])
    sym_t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#eaf4fb')),
        ('BACKGROUND', (2, 0), (2, -1), colors.HexColor('#eaf4fb')),
        ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#bdc3c7')),
        ('ROWBACKGROUNDS', (0, 0), (-1, -1),
         [colors.white, colors.HexColor('#f8f9fa')]),
        ('PADDING', (0, 0), (-1, -1), 6),
    ]))
    elements.append(sym_t)
    elements.append(Spacer(1, 0.4*cm))

    # Analyse IA
    elements.append(Paragraph("ANALYSE IA (LLaMA 3.3)", section_style))
    analyse_text = data['analyse_ia'].replace('\n', '<br/>')
    elements.append(Paragraph(analyse_text, normal_style))
    elements.append(Spacer(1, 0.4*cm))

    # Pied de page
    elements.append(HRFlowable(
        width="100%", thickness=1,
        color=colors.HexColor('#bdc3c7')
    ))
    elements.append(Paragraph(
        "⚠️ Ce rapport est une aide au diagnostic, "
        "pas un avis médical définitif.",
        ParagraphStyle(
            'Warning', parent=styles['Normal'],
            fontSize=9,
            textColor=colors.HexColor('#e74c3c')
        )
    ))

    doc.build(elements)
    buffer.seek(0)

    return send_file(
        buffer,
        as_attachment=True,
        download_name=f"rapport_{patient['nom']}_"
                      f"{datetime.now().strftime('%d%m%Y')}.pdf",
        mimetype='application/pdf'
    )


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)