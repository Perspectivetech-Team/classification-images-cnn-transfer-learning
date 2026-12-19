# ==============================================================================
# APPLICATION DE PRÉDICTION : choisir une image -> dataset + classe
# Auteur : COULIBALY Hervé
#
# Lancement (depuis la racine du projet) :   python App.py
# Utilise les modèles déjà entraînés (modeles_sauvegardes/*.pkl) et les
# caractéristiques sauvegardées (features_sauvegardees/*.npy).
#
# Nouveautés :
#  - changer l'extracteur ou le classifieur relance AUTOMATIQUEMENT la
#    prédiction sur la même image ;
#  - option "Auto (meilleur)" : l'application choisit, pour le dataset détecté,
#    la combinaison extracteur + classifieur la plus précise sur le jeu de test.
# ==============================================================================
import os
import json
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import joblib
from PIL import Image, ImageTk
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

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
ARCH_IDENTIFICATION = "ResNet"     # extracteur utilisé pour détecter le dataset en mode Auto
SEUIL_CONFIANCE = 0.60


class Predicteur:
    def __init__(self):
        self._extracteurs = {}
        self._identifiants = {}
        self._features = {}          # cache (chemin_image, arch) -> vecteur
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

    def extraire(self, chemin_image, arch):
        cle = (chemin_image, arch)
        if cle in self._features:                 # même image + même extracteur : instantané
            return self._features[cle]
        self._init_torch()
        if arch not in self._extracteurs:
            self._extracteurs[arch] = self._creer_extracteur(arch)
        image = Image.open(chemin_image).convert("RGB")
        x = self.transform(image).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            f = self._extracteurs[arch](x)
        if isinstance(f, tuple):
            f = f[0]
        f = f.cpu().numpy().reshape(1, -1)
        self._features[cle] = f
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

    # ---------------- scores de tous les modèles (pour le mode Auto) ----------------
    def scores(self, progression=None):
        """Précision test de chaque .pkl, calculée une seule fois puis mise en cache."""
        if self._scores is not None:
            return self._scores
        chemin = f"{DOSSIER_MODELES}/scores_modeles.json"
        if os.path.exists(chemin):
            with open(chemin, encoding="utf-8") as f:
                self._scores = json.load(f)
            return self._scores
        res, n, total = {}, 0, len(DATASETS) * len(ARCHITECTURES) * len(CLASSIFIEURS)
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
        """Meilleure (extracteur, classifieur) pour ce dataset, en respectant ce que l'utilisateur a fixé."""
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

    # ---------------- prédiction ----------------
    def _predire_classe(self, features, dataset, arch, clf_nom):
        chemin_pkl = f"{DOSSIER_MODELES}/{dataset}_{arch}_{clf_nom}.pkl"
        if not os.path.exists(chemin_pkl):
            raise FileNotFoundError(f"Modèle introuvable : {chemin_pkl}")
        pack = joblib.load(chemin_pkl)              # {"model", "scaler", "encoder"}
        X = pack["scaler"].transform(features)
        pred = pack["model"].predict(X)
        idx = int(pack["encoder"].inverse_transform(pred)[0])
        conf = None
        if hasattr(pack["model"], "predict_proba"):
            conf = float(np.max(pack["model"].predict_proba(X)[0]))
        return CLASSES[dataset][idx], conf

    def predire_depuis_features(self, f_id, arch_id, features_par_arch, arch_sel, clf_sel):
        """features_par_arch : fonction arch -> vecteur (pour pouvoir extraire à la demande)."""
        proba_ds = self._identifiant(arch_id).predict_proba(f_id)[0]
        i = int(np.argmax(proba_ds))
        dataset = DATASETS[i]

        if arch_sel == AUTO or clf_sel == AUTO:
            arch, clf, score = self.meilleure_combinaison(dataset, arch_sel, clf_sel)
        else:
            arch, clf, score = arch_sel, clf_sel, None

        classe, conf = self._predire_classe(features_par_arch(arch), dataset, arch, clf)
        return {
            "dataset": dataset, "confiance_dataset": float(proba_ds[i]),
            "classe": classe, "confiance_classe": conf,
            "arch": arch, "clf": clf, "score_test": score,
            "detail": {d: float(p) for d, p in zip(DATASETS, proba_ds)},
        }

    def predire(self, chemin_image, arch_sel, clf_sel):
        arch_id = ARCH_IDENTIFICATION if arch_sel == AUTO else arch_sel
        f_id = self.extraire(chemin_image, arch_id)
        return self.predire_depuis_features(
            f_id, arch_id, lambda a: self.extraire(chemin_image, a), arch_sel, clf_sel)


class Application(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Reconnaissance d'images : dataset et classe")
        self.geometry("600x760")
        self.predicteur = Predicteur()
        self.chemin = None

        cadre = tk.Frame(self)
        cadre.pack(pady=10)
        tk.Label(cadre, text="Extracteur :").grid(row=0, column=0, padx=5, pady=3, sticky="e")
        self.var_arch = tk.StringVar(value="ResNet")
        cb1 = ttk.Combobox(cadre, textvariable=self.var_arch,
                           values=[AUTO] + ARCHITECTURES, state="readonly", width=22)
        cb1.grid(row=0, column=1)
        tk.Label(cadre, text="Classifieur :").grid(row=1, column=0, padx=5, pady=3, sticky="e")
        self.var_clf = tk.StringVar(value="SVM (RBF)")
        cb2 = ttk.Combobox(cadre, textvariable=self.var_clf,
                           values=[AUTO] + CLASSIFIEURS, state="readonly", width=22)
        cb2.grid(row=1, column=1)

        # Changer l'extracteur ou le classifieur relance l'analyse de la même image
        cb1.bind("<<ComboboxSelected>>", lambda e: self.analyser())
        cb2.bind("<<ComboboxSelected>>", lambda e: self.analyser())

        tk.Button(self, text="📂  Choisir une image", font=("Arial", 12),
                  command=self.choisir_image).pack(pady=8)
        self.statut = tk.Label(self, text="Choisissez une image.", font=("Arial", 10))
        self.statut.pack()
        self.zone_image = tk.Label(self, bg="#eeeeee")
        self.zone_image.pack(pady=8)
        self.zone_resultat = tk.Label(self, text="", font=("Arial", 12),
                                      justify="left", wraplength=560)
        self.zone_resultat.pack(pady=8)

    def choisir_image(self):
        chemin = filedialog.askopenfilename(
            title="Sélectionner une image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"),
                       ("Tous les fichiers", "*.*")])
        if not chemin:
            return
        try:
            img = Image.open(chemin).convert("RGB")
        except Exception:
            messagebox.showerror("Erreur", "Ce fichier n'est pas une image lisible.")
            return
        self.chemin = chemin
        apercu = img.copy()
        apercu.thumbnail((320, 280))
        self.photo = ImageTk.PhotoImage(apercu)
        self.zone_image.config(image=self.photo)
        self.analyser()

    def _progression(self, n, total):
        if n % 8 == 0:
            self.statut.config(text=f"Première utilisation du mode Auto : évaluation des modèles ({n}/{total})...")
            self.update()

    def analyser(self):
        if not self.chemin:
            return                      # aucune image encore choisie
        self.statut.config(text="Analyse en cours (le 1er chargement d'un extracteur peut être long)...")
        self.update()
        try:
            if AUTO in (self.var_arch.get(), self.var_clf.get()):
                self.predicteur.scores(self._progression)
            t0 = time.time()
            r = self.predicteur.predire(self.chemin, self.var_arch.get(), self.var_clf.get())
            duree = (time.time() - t0) * 1000
        except Exception as e:
            self.statut.config(text="Erreur pendant la prédiction.")
            messagebox.showerror("Erreur", str(e))
            return

        txt = f"Dataset prédit : {r['dataset']}  ({r['confiance_dataset']*100:.1f} %)\n"
        txt += f"Classe prédite : {r['classe']}"
        if r["confiance_classe"] is not None:
            txt += f"  ({r['confiance_classe']*100:.1f} %)"
        txt += f"\nModèle utilisé : {r['arch']} + {r['clf']}"
        if r["score_test"] is not None:
            txt += f"  (précision test : {r['score_test']*100:.1f} %)"
        txt += "\n\nProbabilités par dataset :\n"
        for d, p in sorted(r["detail"].items(), key=lambda x: -x[1]):
            txt += f"   • {d} : {p*100:.1f} %\n"
        if r["confiance_dataset"] < SEUIL_CONFIANCE:
            txt += "\n⚠ Image probablement hors des 4 datasets : résultat peu fiable."
        txt += f"\nTemps : {duree:.0f} ms"
        self.zone_resultat.config(text=txt)
        self.statut.config(text="Terminé. Changez l'extracteur/classifieur ou choisissez une autre image.")


if __name__ == "__main__":
    Application().mainloop()
