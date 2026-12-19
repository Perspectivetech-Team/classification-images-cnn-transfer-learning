# Classification d'images : CNN from scratch vs Transfer Learning

Comparaison de deux approches de vision par ordinateur sur **4 jeux de données hétérogènes**
(imagerie médicale, animaux, fleurs, feux de forêt) :

1. **Deep Learning de bout en bout** : un CNN conçu et entraîné avec PyTorch.
2. **Transfer Learning** : 6 réseaux pré-entraînés (AlexNet, VGGNet, ResNet, GoogLeNet, MobileNet, InceptionV3)
   utilisés comme extracteurs de caractéristiques, combinés à **7 classifieurs** de Machine Learning
   (SVM, Naïve Bayes, Decision Tree, AdaBoost, XGBoost, LightGBM, KNN), soit **168 combinaisons** évaluées.

Le projet inclut aussi une **application** qui, à partir d'une simple image, prédit **à quel dataset elle appartient**
puis **sa classe** (interface Streamlit et version Tkinter).

> Projet réalisé dans le cadre du Master Science des Données (UJKZ / IFOAD), 2026.

## Résultats

Découpage 70 % entraînement / 30 % test, images redimensionnées en 224×224 (normalisation ImageNet).

**CNN personnalisé (3 blocs convolutifs, Batch Normalization, Dropout 0,5)**

| Dataset | Classes | Accuracy (test) |
|---|---|---|
| Covid19-XRAYS | 2 | 71,75 % |
| DTD (animaux) | 9 | 44,44 % |
| Iris Flowers | 3 | 63,49 % |
| Wildfire | 2 | 96,54 % |

**Meilleurs résultats en Transfer Learning**

| Dataset | Meilleure combinaison | Accuracy (test) |
|---|---|---|
| Covid19-XRAYS | GoogLeNet + SVM (RBF) | 77,13 % |
| DTD (animaux) | ResNet50 + LightGBM | 100 % |
| Wildfire | VGGNet + LightGBM | 99,27 % |

Le détail des 168 combinaisons est disponible dans l'onglet *Performances* de l'application et dans le rapport.

**Enseignements**
- Un CNN entraîné de zéro s'effondre quand les données sont peu nombreuses (44 % sur DTD, 61 images par classe) ;
  le Transfer Learning donne de bien meilleurs résultats en une fraction du temps d'entraînement.
- Un `GridSearchCV` peut sur-ajuster : 75,7 % en validation croisée mais 65,0 % sur le jeu de test (VGGNet + SVM, Covid).
- Le choix de l'extracteur compte davantage que l'optimisation fine du classifieur.

Rapport complet : [`Rapport_RNA.pdf`](Rapport_RNA.pdf)

![Comparaison des performances](docs/graphique_comparatif_final.png)

## Application de prédiction


![Interface Streamlit](docs/capture_streamlit.png)


1. L'image est passée dans le réseau pré-entraîné choisi (dernière couche retirée) pour obtenir un vecteur de caractéristiques.
2. Un premier modèle prédit le **dataset** d'origine (précision de 99,3 % à 99,7 % sur le jeu de test selon l'extracteur).
3. Le classifieur entraîné pour ce dataset prédit la **classe**.

Le mode *Auto (meilleur)* sélectionne, pour le dataset détecté, la combinaison extracteur + classifieur la plus précise.

Limites : une image hors des 4 datasets sera rattachée à l'un d'eux (un avertissement s'affiche si la confiance est faible),
et la précision reste modeste sur Covid19-XRAYS et Iris Flowers. L'outil est pédagogique et **ne constitue pas un outil de diagnostic médical**.

## Installation

```bash
git clone https://github.com/Perspectivetech-Team/classification-images-cnn-transfer-learning.git
cd <nom-du-depot>
python -m pip install -r requirements.txt
```

## Données

Les jeux de données ne sont pas inclus (taille et licences). Placez-les dans `data/` :

```
data/
├── Covid19-XRAYS/   (CT_COVID, CT_NonCOVID)                        748 images
├── DTD/             (antelope, badger, butterfly, cat, chimpanzee,
│                     cow, dragonfly, eagle, elephant)               549 images
├── Iris Flowers/    (iris-setosa, iris-versicolour, iris-virginica) 424 images
└── Wildfire/        (fire, nofire)                                 1834 images
```

Les jeux de données ont été fournis par l'enseignant dans le cadre du cours et ne sont pas
redistribués dans ce dépôt. Les sources d'origine ne sont pas précisées ici.

## Utilisation

1. **Entraînement et évaluation** : exécuter `TP_CNN_Pipeline_Complet.ipynb`. Il génère `features_sauvegardees/`
   et `modeles_sauvegardes/` (plusieurs heures sur CPU, surtout pour le CNN).
2. **Régénérer les classifieurs** avec les versions de bibliothèques installées (évite les incompatibilités de `.pkl`) :
   ```bash
   python regenerer_modeles.py
   ```
3. **Lancer l'application** :
   ```bash
   streamlit run app_streamlit.py     # interface web
   python App.py                      # version Tkinter
   ```

## Structure du dépôt

```
├── TP_CNN_Pipeline_Complet.ipynb   # pipeline complet (CNN, extraction, 168 combinaisons, GridSearch)
├── utils.py                        # fonctions utilitaires et architecture du CNN
├── moteur.py                       # moteur de prédiction (extracteurs, modèles, mode Auto)
├── app_streamlit.py                # interface web
├── App.py                          # interface Tkinter
├── regenerer_modeles.py            # réentraîne les classifieurs à partir des .npy
├── Rapport_RNA.pdf                 # rapport d'analyse
├── docs/                           # figures
├── requirements.txt
└── LICENSE
```

## Auteur

COULIBALY Hervé : Master Science des Données, statisticien-informaticien.

## Licence

MIT, voir [`LICENSE`](LICENSE).
