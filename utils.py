# ==============================================================================
# MODULE STRUCTURE ET FONCTIONS UTILITAIRES POUR PIPELINE CNN (utils.py)
# ==============================================================================
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from torchvision import datasets
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

# ==============================================================================
# 1. ARCHITECTURE DU CNN PERSONNALISÉ
# ==============================================================================
class MonCNNCustom(nn.Module):
    def __init__(self, num_classes):
        """
        Constructeur du réseau : Initialisation et configuration des couches.
        """
        super(MonCNNCustom, self).__init__()
        
        # === BLOC CONVOLUTIF 1 ===
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        
        # === BLOC CONVOLUTIF 2 ===
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        # === BLOC CONVOLUTIF 3 ===
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        # === COUCHE DE REDUCTION SPATIALE ===
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # === COUCHES ENTIÈREMENT CONNECTÉES ===
        self.fc1 = nn.Linear(128 * 28 * 28, 256)
        self.dropout = nn.Dropout(p=0.5)
        self.fc2 = nn.Linear(256, num_classes)
        
    def forward(self, x):
        """
        Propagation avant (Forward pass)
        """
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        
        x = x.view(-1, 128 * 28 * 28)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# ==============================================================================
# 2. STRUCTURE DES DATASETS TRANSFORMS
# ==============================================================================
class DatasetTransforme(Dataset):
    """Permet d'appliquer des transformations PyTorch distinctes aux Subsets."""
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index):
        image_path, label = self.subset.dataset.samples[self.subset.indices[index]]
        image = Image.open(image_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label

    def __len__(self):
        return len(self.subset)

# ==============================================================================
# 3. CHARGEMENT ET DÉCOUVERTE DES DONNÉES
# ==============================================================================
def decouvrir_datasets(chemin_racine):
    """Scanne le répertoire pour identifier automatiquement les datasets."""
    datasets_trouves = []
    if not os.path.exists(chemin_racine):
        print(f"⚠️ Le dossier '{chemin_racine}' n'existe pas.")
        return datasets_trouves
    
    for nom in sorted(os.listdir(chemin_racine)):
        chemin = os.path.join(chemin_racine, nom)
        if os.path.isdir(chemin):
            sous_dossiers = [d for d in os.listdir(chemin) if os.path.isdir(os.path.join(chemin, d))]
            if len(sous_dossiers) >= 2:
                datasets_trouves.append((nom, chemin))
                print(f"   ✅ Dataset trouvé : '{nom}' ({len(sous_dossiers)} classes)")
    return datasets_trouves

def charger_dataset(chemin_dataset, proportion_test, batch_size, seed, transform_train, transform_test):
    """Génère les chargeurs de données avec répartition étanche 70/30."""
    dataset_complet = datasets.ImageFolder(root=chemin_dataset, transform=None)
    classes = dataset_complet.classes
    
    nb_total = len(dataset_complet)
    nb_test = int(nb_total * proportion_test)
    nb_train = nb_total - nb_test
    
    subset_train, subset_test = torch.utils.data.random_split(
        dataset_complet, [nb_train, nb_test],
        generator=torch.Generator().manual_seed(seed)
    )
    
    train_dataset = DatasetTransforme(subset_train, transform=transform_train)
    test_dataset = DatasetTransforme(subset_test, transform=transform_test)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    print(f"   📊 Total images : {nb_total} | Train : {nb_train} | Test : {nb_test}")
    return train_loader, test_loader, classes, dataset_complet

# ==============================================================================
# 4. EXTRACTION ET EVALUATION
# ==============================================================================
def extraire_features(modele, data_loader, device):
    """Extrait les descripteurs profonds gelés."""
    modele.eval()
    modele.to(device)
    toutes_features, tous_labels = [], []
    
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            features = modele(images)
            features = features.view(features.size(0), -1)
            toutes_features.append(features.cpu().numpy())
            tous_labels.append(labels.numpy())
            
    return np.vstack(toutes_features), np.concatenate(tous_labels)

def rapport_performance(y_vrai, y_pred, classes, titre="Modèle"):
    """Calcule les métriques et trace la matrice de confusion."""
    acc = accuracy_score(y_vrai, y_pred)
    prec = precision_score(y_vrai, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_vrai, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_vrai, y_pred, average='weighted', zero_division=0)
    
    print(f"\n{'='*60}\n 📊 RAPPORT DE PERFORMANCE — {titre}\n{'='*60}")
    print(f"   Accuracy  : {acc:.4f} ({acc*100:.1f}%)")
    print(f"   Precision : {prec:.4f}\n   Recall    : {rec:.4f}\n   F1-Score  : {f1:.4f}")
    
    print("\n📋 Rapport détaillé par classe :")
    print(classification_report(y_vrai, y_pred, target_names=classes, zero_division=0))
    
    cm = confusion_matrix(y_vrai, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Prédit')
    plt.ylabel('Réel')
    plt.title(f'Matrice de confusion - {titre}')
    plt.tight_layout()
    plt.show()
    
    return [acc, prec, rec, f1]
