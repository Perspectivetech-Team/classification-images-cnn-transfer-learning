# ==============================================================================
# INTERFACE STREAMLIT — Reconnaissance d'images (dataset + classe)
# Auteur : COULIBALY Hervé
# Lancement (depuis la racine du projet) :   streamlit run app_streamlit.py
# ==============================================================================
import base64
import hashlib

import pandas as pd
import streamlit as st
from PIL import Image

import moteur as M

st.set_page_config(page_title="Vision IA · Reconnaissance d'images",
                   page_icon=":material/hub:", layout="wide")

# ---------------------------- Icônes SVG (vectorielles) ----------------------------
FORMES = {
    # réseau de neurones : 5 nœuds reliés
    "reseau": '<line x1="5" y1="6" x2="12" y2="12"/><line x1="5" y1="18" x2="12" y2="12"/>'
              '<line x1="12" y1="12" x2="19" y2="6"/><line x1="12" y1="12" x2="19" y2="18"/>'
              '<circle cx="5" cy="6" r="2.2"/><circle cx="5" cy="18" r="2.2"/>'
              '<circle cx="12" cy="12" r="2.6"/><circle cx="19" cy="6" r="2.2"/>'
              '<circle cx="19" cy="18" r="2.2"/>',
    # curseurs de réglage
    "reglages": '<line x1="4" y1="7" x2="20" y2="7"/><line x1="4" y1="17" x2="20" y2="17"/>'
                '<circle cx="9" cy="7" r="2.4"/><circle cx="15" cy="17" r="2.4"/>',
    # téléversement
    "televerser": '<path d="M12 16V4"/><polyline points="7 9 12 4 17 9"/>'
                  '<path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/>',
}


def icone(nom, taille=22, couleur="#1F6FEB"):
    """Icône SVG intégrée dans la page (image encodée, aucun fichier externe)."""
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{taille}" height="{taille}" '
           f'viewBox="0 0 24 24" fill="none" stroke="{couleur}" stroke-width="2" '
           f'stroke-linecap="round" stroke-linejoin="round">{FORMES[nom]}</svg>')
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return (f'<img src="data:image/svg+xml;base64,{b64}" width="{taille}" height="{taille}" '
            f'style="vertical-align:-5px;margin-right:10px"/>')


st.markdown("""
<style>
.bandeau {background: linear-gradient(90deg,#1F6FEB,#0B3D91); padding: 1.4rem 1.8rem;
          border-radius: 14px; color: white; margin-bottom: 1.2rem;}
.bandeau h1 {color: white; margin: 0; font-size: 2rem;}
.bandeau p {margin: .3rem 0 0 0; opacity: .9;}
.carte {background:#F0F4FA; border-radius:12px; padding: 1rem 1.2rem; margin-bottom:.8rem;}
.carte .etiquette {font-size:.8rem; text-transform:uppercase; letter-spacing:.06em; color:#5B6B7F;}
.carte .valeur {font-size:1.7rem; font-weight:700; color:#0B3D91;}
.carte .sous {font-size:.9rem; color:#5B6B7F;}
.vide {background:#F0F4FA; border:2px dashed #B8C6DA; border-radius:12px; padding:2rem;
       text-align:center; color:#5B6B7F;}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="bandeau"><h1>' + icone("reseau", 34, "#FFFFFF") + "Reconnaissance d'images</h1>"
    "<p>Transfer Learning &amp; Machine Learning · détecte le <b>dataset</b> d'une image "
    "puis sa <b>classe</b></p></div>", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def charger_predicteur():
    return M.Predicteur()


def carte(etiquette, valeur, sous=""):
    st.markdown(f'<div class="carte"><div class="etiquette">{etiquette}</div>'
                f'<div class="valeur">{valeur}</div><div class="sous">{sous}</div></div>',
                unsafe_allow_html=True)


def image_pleine(img, legende):
    """Affiche l'image à la largeur de la colonne (compatible avec plusieurs versions de Streamlit)."""
    try:
        st.image(img, caption=legende, width="stretch")
    except TypeError:
        st.image(img, caption=legende, use_container_width=True)


pred = charger_predicteur()

# ------------------------------ Barre latérale ------------------------------
with st.sidebar:
    st.markdown("### " + icone("reglages") + "Paramètres", unsafe_allow_html=True)
    arch = st.selectbox("Extracteur de caractéristiques",
                        [M.AUTO] + M.ARCHITECTURES, index=1 + M.ARCHITECTURES.index("ResNet"))
    clf = st.selectbox("Classifieur", [M.AUTO] + M.CLASSIFIEURS, index=1)
    st.caption("Les résultats se mettent à jour automatiquement quand vous changez un paramètre.")
    st.info("**Auto** choisit, pour le dataset détecté, la combinaison la plus "
            "précise sur le jeu de test.")
    seuil = st.slider("Seuil d'alerte (confiance dataset)", 0.3, 0.95, 0.60, 0.05)

onglet1, onglet2, onglet3 = st.tabs([":material/search: Prédiction", ":material/bar_chart: Performances", ":material/info: À propos"])


def progression_scores():
    barre = st.progress(0, text="Évaluation des modèles (une seule fois)…")
    return barre, (lambda n, total: barre.progress(n / total,
                                                   text=f"Évaluation des modèles… {n}/{total}"))


# ------------------------------ Onglet 1 : prédiction ------------------------------
with onglet1:
    fichier = st.file_uploader("Choisissez une image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"])

    if fichier is None:
        st.markdown('<div class="vide">' + icone("televerser", 42, "#5B6B7F") + "<br><br>Chargez une image pour lancer l'analyse.</div>", unsafe_allow_html=True)
    else:
        octets = fichier.getvalue()
        cle = hashlib.md5(octets).hexdigest()
        try:
            image = Image.open(fichier).convert("RGB")
        except Exception:
            st.error("Ce fichier n'est pas une image lisible.")
            st.stop()

        col_img, col_res = st.columns([1, 1.2], gap="large")
        with col_img:
            image_pleine(image, fichier.name)

        try:
            with st.spinner("Analyse en cours… (le premier chargement d'un extracteur peut être long)"):
                if M.AUTO in (arch, clf) and pred._scores is None:
                    barre, cb = progression_scores()
                    pred.scores(cb)
                    barre.empty()
                r = pred.predire(image, cle, arch, clf)
        except Exception as e:
            st.error(f"Erreur pendant la prédiction : {e}")
            st.stop()

        with col_res:
            c1, c2 = st.columns(2)
            with c1:
                carte("Dataset prédit", r["dataset"], f"confiance {r['confiance_dataset']*100:.1f} %")
            with c2:
                sous = "" if r["confiance_classe"] is None else f"confiance {r['confiance_classe']*100:.1f} %"
                carte("Classe prédite", r["classe"], sous)

            modele_txt = f"{r['arch']} + {r['clf']}"
            if r["score_test"] is not None:
                modele_txt += f" · précision test {r['score_test']*100:.1f} %"
            st.caption(f"Modèle utilisé : **{modele_txt}**")

            if r["confiance_dataset"] < seuil:
                st.warning("Image probablement hors des 4 datasets : résultat peu fiable.")

            st.subheader("Probabilité par dataset")
            df_ds = pd.DataFrame({"Dataset": list(r["detail"].keys()),
                                  "Probabilité (%)": [round(p * 100, 1) for p in r["detail"].values()]})
            st.bar_chart(df_ds.set_index("Dataset"), horizontal=True, height=200)

            if r["proba_classes"]:
                st.subheader(f"Probabilité par classe ({r['dataset']})")
                df_cl = pd.DataFrame({"Classe": list(r["proba_classes"].keys()),
                                      "Probabilité (%)": [round(p * 100, 1) for p in r["proba_classes"].values()]})
                st.bar_chart(df_cl.set_index("Classe"), horizontal=True, height=220)

        with st.expander(":material/compare_arrows: Comparer les 7 classifieurs sur cette image"):
            st.caption(f"Extracteur : {r['arch']} · Dataset : {r['dataset']}")
            st.dataframe(pd.DataFrame(pred.comparer_classifieurs(r["features"], r["dataset"], r["arch"])),
                         hide_index=True)

# ------------------------------ Onglet 2 : performances ------------------------------
with onglet2:
    st.write("Précision de chaque modèle sur le jeu de test (30 % des images de chaque dataset).")
    if st.button("Afficher / calculer les performances"):
        barre, cb = progression_scores()
        sc = pred.scores(cb)
        barre.empty()
        if not sc:
            st.warning("Aucun modèle .pkl trouvé.")
        else:
            lignes = [dict(zip(["Dataset", "Extracteur", "Classifieur"], k.split("|")),
                            Précision=round(v * 100, 2)) for k, v in sc.items()]
            df = pd.DataFrame(lignes)
            st.subheader("Meilleur modèle par dataset")
            meilleurs = df.loc[df.groupby("Dataset")["Précision"].idxmax()].reset_index(drop=True)
            st.dataframe(meilleurs, hide_index=True)
            ds_choisi = st.selectbox("Détail pour un dataset", M.DATASETS)
            tab = df[df["Dataset"] == ds_choisi].pivot(index="Extracteur", columns="Classifieur",
                                                       values="Précision")
            st.dataframe(tab)

# ------------------------------ Onglet 3 : à propos ------------------------------
with onglet3:
    st.markdown("""
**Principe**
1. L'image est redimensionnée (224×224) et passe dans un réseau pré-entraîné (ResNet, VGG, AlexNet, GoogLeNet,
   MobileNet ou InceptionV3) dont la dernière couche est retirée : on obtient un vecteur de caractéristiques.
2. Un premier modèle prédit **à quel dataset** appartient l'image.
3. Un classifieur de Machine Learning (SVM, Naïve Bayes, arbres, boosting, KNN…) prédit sa **classe** dans ce dataset.

**Datasets** : Covid19-XRAYS (2 classes) · DTD (9 classes d'animaux) · Iris Flowers (3 classes) · Wildfire (2 classes).

**Limites** : une image hors de ces 4 datasets sera forcément rattachée à l'un d'eux ; la précision est plus
faible sur Covid19-XRAYS et Iris Flowers. Outil pédagogique, **pas un outil de diagnostic médical**.
""")
