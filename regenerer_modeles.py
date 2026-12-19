# ==============================================================================
# Régénère les modèles (.pkl) avec les versions des bibliothèques installées dans
# CET environnement (scikit-learn, XGBoost, LightGBM).
# Même méthode que le notebook (Partie 2) : mêmes caractéristiques .npy, mêmes
# hyperparamètres, même normalisation et même encodage des labels.
#
# Lancement (depuis la racine du projet) :
#   python regenerer_modeles.py                      -> les 7 classifieurs
#   python regenerer_modeles.py XGBoost LightGBM     -> seulement ceux-là
#   python regenerer_modeles.py "Decision Tree" AdaBoost
# Noms possibles : "SVM (RBF)", "Naïve Bayes", "Decision Tree", "AdaBoost",
#                  "XGBoost", "LightGBM", "KNN"
# ==============================================================================
import os
import sys
import time
import numpy as np
import joblib
import sklearn
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

SEED = 42
DATASETS = ["Covid19-XRAYS", "DTD", "Iris Flowers", "Wildfire"]
ARCHITECTURES = ["AlexNet", "VGGNet", "ResNet", "GoogLeNet", "MobileNet", "InceptionV3"]


def creer(nom, nb_classes):
    if nom == "SVM (RBF)":
        return SVC(kernel="rbf", random_state=SEED)
    if nom == "Naïve Bayes":
        return GaussianNB()
    if nom == "Decision Tree":
        return DecisionTreeClassifier(random_state=SEED)
    if nom == "AdaBoost":
        return AdaBoostClassifier(random_state=SEED)
    if nom == "KNN":
        return KNeighborsClassifier(n_neighbors=5)
    if nom == "XGBoost":
        import xgboost as xgb
        objectif = "binary:logistic" if nb_classes == 2 else "multi:softprob"
        return xgb.XGBClassifier(random_state=SEED, objective=objectif, verbosity=0)
    if nom == "LightGBM":
        import lightgbm as lgb
        return lgb.LGBMClassifier(random_state=SEED, verbose=-1)
    raise ValueError(f"Classifieur inconnu : {nom}")


TOUS = ["SVM (RBF)", "Naïve Bayes", "Decision Tree", "AdaBoost", "XGBoost", "LightGBM", "KNN"]
choisis = sys.argv[1:] or TOUS
for c in choisis:
    if c not in TOUS:
        sys.exit(f"Nom inconnu : {c}\nNoms possibles : {TOUS}")

print("scikit-learn", sklearn.__version__)
os.makedirs("modeles_sauvegardes", exist_ok=True)

for ds in DATASETS:
    for arch in ARCHITECTURES:
        base = f"features_sauvegardees/{ds}_{arch}"
        X_train = np.load(f"{base}_X_train.npy"); y_train = np.load(f"{base}_y_train.npy")
        X_test = np.load(f"{base}_X_test.npy");  y_test = np.load(f"{base}_y_test.npy")

        scaler = StandardScaler()
        X_train_n = scaler.fit_transform(X_train)
        X_test_n = scaler.transform(X_test)
        le = LabelEncoder()
        y_train_e = le.fit_transform(y_train)
        nb_classes = len(le.classes_)

        for nom in choisis:
            t0 = time.time()
            clf = creer(nom, nb_classes).fit(X_train_n, y_train_e)
            acc = accuracy_score(y_test, le.inverse_transform(clf.predict(X_test_n)))
            joblib.dump({"model": clf, "scaler": scaler, "encoder": le},
                        f"modeles_sauvegardes/{ds}_{arch}_{nom}.pkl")
            print(f"{ds:14s} {arch:12s} {nom:14s} acc={acc:.4f} ({time.time()-t0:.1f}s)")

# Les scores du mode Auto seront recalculés au prochain lancement
cache = "modeles_sauvegardes/scores_modeles.json"
if os.path.exists(cache):
    os.remove(cache)
print("\nTerminé.")
