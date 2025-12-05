import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
import base64

# Charger le modèle Haarcascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

st.title("📸 Détection de visages – Algorithme Viola-Jones")
st.write("Cette application permet de détecter les visages sur une image grâce au classifieur Haarcascade de Viola-Jones.")

# ----------------------------
# 📌 Instructions utilisateur
# ----------------------------
st.markdown("""
### 📝 Comment utiliser l'application ?
1. **Importe une image** (photo avec des visages).
2. Ajuste les paramètres :
   - **Couleur des rectangles**
   - **scaleFactor** (sensibilité de la détection)
   - **minNeighbors** (filtrage du bruit)
3. Clique sur **Détecter les visages**.
4. Tu peux **enregistrer les visages détectés** sur ton appareil.
""")

# --------------------------------
# 📌 Paramètres réglables
# --------------------------------

uploaded_file = st.file_uploader("Importer une image", type=["jpg", "jpeg", "png"])

rect_color = st.color_picker("Choisir la couleur des rectangles", "#00FF00")  # vert par défaut
rgb = tuple(int(rect_color[i:i+2], 16) for i in (1, 3, 5))  # convertir hex → RGB

scale_factor = st.slider("Ajuster scaleFactor", 1.01, 2.0, 1.1, 0.01)
min_neighbors = st.slider("Ajuster minNeighbors", 1, 10, 5)

save_faces = st.checkbox("Enregistrer les visages détectés")

# --------------------------------
# 📌 Traitement d'image
# --------------------------------

if uploaded_file is not None:

    # Lire l'image
    image = Image.open(uploaded_file)
    img_array = np.array(image)
    img_gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)

    # Détection des visages
    faces = face_cascade.detectMultiScale(
        img_gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors
    )

    st.write(f"### 👤 Visages détectés : {len(faces)}")

    # Dessiner rectangles
    for (x, y, w, h) in faces:
        cv2.rectangle(img_array, (x, y), (x + w, y + h), rgb, 2)

    st.image(img_array, caption="Résultat de la détection", use_column_width=True)

    # --------------------------
    # 📌 Sauvegarde des visages
    # --------------------------
    if save_faces and len(faces) > 0:
        st.write("### 💾 Téléchargement des visages détectés")

        for i, (x, y, w, h) in enumerate(faces):
            face_img = img_array[y:y+h, x:x+w]
            _, buffer = cv2.imencode(".jpg", face_img)
            b64 = base64.b64encode(buffer).decode()

            href = f'<a href="data:file/jpg;base64,{b64}" download="face_{i+1}.jpg">Télécharger visage {i+1}</a>'
            st.markdown(href, unsafe_allow_html=True)

    elif save_faces:
        st.warning("Aucun visage détecté à sauvegarder.")

