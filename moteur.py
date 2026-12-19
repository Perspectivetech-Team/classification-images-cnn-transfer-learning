# ==============================================================================
# MOTEUR DE PRÉDICTION (sans interface) — COULIBALY Hervé
# Utilisé par app_streamlit.py. Même extracteurs et même prétraitement que le notebook.
# ==============================================================================
import os
import json
import warnings
import numpy as np
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import InconsistentVersionWarning

# Les .pkl peuvent avoir été sauvegardés avec une version proche de scikit-learn
# (ex. 1.9.0 -> 1.10.0). Pour les objets simples (LabelEncoder, StandardScaler, SVM, KNN...)
# cela est sans conséquence ; on masque donc ce seul avertissement.
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

DOSSIER_FEATURES = "features_sauvegardees"
DOSSIER_MODELES = "modeles_sauvegardes"

CLASSES = {
    "Covid19-XRAYS": ["CT_COVID", "CT_NonCOVID"],
    "DTD": ["antelope", "badger", "butterfly", "cat", "chimpanzee",
            "cow", "dragonfly", "eagle", "elephant"],
    "Iris Flowers": ["iris-setosa", "iris-versicolour", "iris-virginica"],
    "Wildfire": ["fire", "nofire"],
}
DATASETS = list(CLASSES.keys())
ARCHITECTURES = ["AlexNet", "VGGNet", "ResNet", "GoogLeNet", "MobileNet", "InceptionV3"]
CLASSIFIEURS = ["SVM (RBF)", "Naïve Bayes", "Decision Tree", "AdaBoost",
                "XGBoost", "LightGBM", "KNN"]
AUTO = "Auto (meilleur)"
ARCH_IDENTIFICATION = "ResNet"


class Predicteur:
    def __init__(self):
        self._extracteurs = {}
        self._identifiants = {}
        self._features = {}          # (cle_image, arch) -> vecteur
        self._scores = None
        self._torch_pret = False

    # ---------------- extracteur (identique au notebook) ----------------
    def _init_torch(self):
        if self._torch_pret:
            return
        import torch
        import torch.nn as nn
        import torchvision.models as models
        from torchvision import transforms
        self.torch, self.nn, self.models = torch, nn, models
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self._torch_pret = True

    def _creer_extracteur(self, arch):
        nn, models = self.nn, self.models
        if arch == "AlexNet":
            m = models.alexnet(weights=models.AlexNet_Weights.DEFAULT)
            m.classifier[6] = nn.Identity()
        elif arch == "VGGNet":
            m = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
            m.classifier[6] = nn.Identity()
        elif arch == "ResNet":
            m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            m.fc = nn.Identity()
        elif arch == "GoogLeNet":
            m = models.googlenet(weights=models.GoogLeNet_Weights.DEFAULT)
            m.fc = nn.Identity()
        elif arch == "MobileNet":
            m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
            m.classifier = nn.Identity()
        elif arch == "InceptionV3":
            m = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
            m.fc = nn.Identity()
        else:
            raise ValueError(f"Architecture inconnue : {arch}")
        return m.to(self.device).eval()

    def extraire(self, image, cle, arch):
        """image : objet PIL ; cle : identifiant de l'image (pour le cache)."""
        if (cle, arch) in self._features:
            return self._features[(cle, arch)]
        self._init_torch()
        if arch not in self._extracteurs:
            self._extracteurs[arch] = self._creer_extracteur(arch)
        x = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            f = self._extracteurs[arch](x)
        if isinstance(f, tuple):
            f = f[0]
        f = f.cpu().numpy().reshape(1, -1)
        self._features[(cle, arch)] = f
        return f

    # ---------------- "quel dataset ?" ----------------
    def _identifiant(self, arch):
        if arch in self._identifiants:
            return self._identifiants[arch]
        chemin = f"{DOSSIER_MODELES}/identifiant_dataset_{arch}.joblib"
        if os.path.exists(chemin):
            modele = joblib.load(chemin)
        else:
            X, y = [], []
            for k, ds in enumerate(DATASETS):
                for partie in ("train", "test"):
                    a = np.load(f"{DOSSIER_FEATURES}/{ds}_{arch}_X_{partie}.npy")
                    X.append(a)
                    y += [k] * len(a)
            modele = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
            modele.fit(np.vstack(X), y)
            os.makedirs(DOSSIER_MODELES, exist_ok=True)
            joblib.dump(modele, chemin)
        self._identifiants[arch] = modele
        return modele

    # ---------------- scores de tous les modèles (mode Auto, onglet Performances) ----------------
    def scores(self, progression=None):
        if self._scores is not None:
            return self._scores
        chemin = f"{DOSSIER_MODELES}/scores_modeles.json"
        if os.path.exists(chemin):
            with open(chemin, encoding="utf-8") as f:
                self._scores = json.load(f)
            return self._scores
        res, n = {}, 0
        total = len(DATASETS) * len(ARCHITECTURES) * len(CLASSIFIEURS)
        for ds in DATASETS:
            for arch in ARCHITECTURES:
                Xt = np.load(f"{DOSSIER_FEATURES}/{ds}_{arch}_X_test.npy")
                yt = np.load(f"{DOSSIER_FEATURES}/{ds}_{arch}_y_test.npy")
                for clf in CLASSIFIEURS:
                    n += 1
                    if progression:
                        progression(n, total)
                    pkl = f"{DOSSIER_MODELES}/{ds}_{arch}_{clf}.pkl"
                    if not os.path.exists(pkl):
                        continue
                    try:
                        pack = joblib.load(pkl)
                        pred = pack["model"].predict(pack["scaler"].transform(Xt))
                        pred = pack["encoder"].inverse_transform(pred)
                        res[f"{ds}|{arch}|{clf}"] = float(np.mean(pred == yt))
                    except Exception:
                        continue
        os.makedirs(DOSSIER_MODELES, exist_ok=True)
        with open(chemin, "w", encoding="utf-8") as f:
            json.dump(res, f)
        self._scores = res
        return res

    def meilleure_combinaison(self, dataset, arch_choisie, clf_choisi):
        meilleur, meilleur_score = None, -1.0
        for cle, s in self.scores().items():
            ds, arch, clf = cle.split("|")
            if ds != dataset:
                continue
            if arch_choisie != AUTO and arch != arch_choisie:
                continue
            if clf_choisi != AUTO and clf != clf_choisi:
                continue
            if s > meilleur_score:
                meilleur, meilleur_score = (arch, clf), s
        if meilleur is None:
            raise FileNotFoundError("Aucun modèle .pkl trouvé pour cette combinaison.")
        return meilleur[0], meilleur[1], meilleur_score

    # ---------------- classe dans le dataset ----------------
    def _predire_classe(self, features, dataset, arch, clf_nom):
        chemin_pkl = f"{DOSSIER_MODELES}/{dataset}_{arch}_{clf_nom}.pkl"
        if not os.path.exists(chemin_pkl):
            raise FileNotFoundError(f"Modèle introuvable : {chemin_pkl}")
        pack = joblib.load(chemin_pkl)              # {"model", "scaler", "encoder"}
        X = pack["scaler"].transform(features)
        pred = pack["model"].predict(X)
        idx = int(pack["encoder"].inverse_transform(pred)[0])
        conf, proba_classes = None, None
        if hasattr(pack["model"], "predict_proba"):
            p = pack["model"].predict_proba(X)[0]
            conf = float(np.max(p))
            proba_classes = {}
            for col, c in enumerate(pack["model"].classes_):
                nom = CLASSES[dataset][int(pack["encoder"].classes_[int(c)])]
                proba_classes[nom] = float(p[col])
        return CLASSES[dataset][idx], conf, proba_classes

    def comparer_classifieurs(self, features, dataset, arch):
        """Résultat de chacun des 7 classifieurs pour ce dataset et cet extracteur."""
        lignes = []
        for clf in CLASSIFIEURS:
            try:
                classe, conf, _ = self._predire_classe(features, dataset, arch, clf)
                lignes.append({"Classifieur": clf, "Classe prédite": classe,
                               "Confiance": None if conf is None else round(conf * 100, 1)})
            except Exception:
                lignes.append({"Classifieur": clf, "Classe prédite": "indisponible",
                               "Confiance": None})
        return lignes

    # ---------------- prédiction ----------------
    def predire_depuis_features(self, f_id, arch_id, features_par_arch, arch_sel, clf_sel):
        proba_ds = self._identifiant(arch_id).predict_proba(f_id)[0]
        i = int(np.argmax(proba_ds))
        dataset = DATASETS[i]

        if arch_sel == AUTO or clf_sel == AUTO:
            arch, clf, score = self.meilleure_combinaison(dataset, arch_sel, clf_sel)
        else:
            arch, clf, score = arch_sel, clf_sel, None

        f = features_par_arch(arch)
        classe, conf, proba_classes = self._predire_classe(f, dataset, arch, clf)
        return {
            "dataset": dataset, "confiance_dataset": float(proba_ds[i]),
            "classe": classe, "confiance_classe": conf, "proba_classes": proba_classes,
            "arch": arch, "clf": clf, "score_test": score, "features": f,
            "detail": {d: float(p) for d, p in zip(DATASETS, proba_ds)},
        }

    def predire(self, image, cle, arch_sel, clf_sel):
        arch_id = ARCH_IDENTIFICATION if arch_sel == AUTO else arch_sel
        f_id = self.extraire(image, cle, arch_id)
        return self.predire_depuis_features(
            f_id, arch_id, lambda a: self.extraire(image, cle, a), arch_sel, clf_sel)
