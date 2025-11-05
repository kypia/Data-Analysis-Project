# Data-Analysis-Project
1. Réduction de dimension sur un jeu de données du World Happiness Report.
2. Analyse de la variance sur le jeu de données Elisa.

---

## ⚙️ Configuration et Installation (Conda)

Ce projet utilise un environnement Conda pour garantir la reproductibilité. 

1.  **Cloner le Dépôt :**
    ```bash
    git clone [https://github.com/votre_nom/Data-Analysis-Project.git](https://github.com/votre_nom/Data-Analysis-Project.git)
    cd Data-Analysis-Project
    ```

2.  **Créer et Activer l'Environnement :**
    L'environnement sera créé à partir du fichier `environment.yml` inclus.
    ```bash
    conda env create -f environment.yml
    conda activate DataScience  # (ou le nom spécifié dans le fichier .yml)
    ```
    *Si vous utilisez Spyder*, il doit être lancé depuis cet environnement.

**NB** : Utilisez cet environnement pour tout ce qui touche au cours, projets et TP de **DataScience** (Analyse de données, Machine Learning et Signal Processing). Il est là pour ça et cooked aux petits oignons.

---

## 📂 Structure du Projet

* `data/ACP/WHR2024.csv`: Fichier CSV léger (suivi par Git).
* `data/ANOVA/Elisa.csv`: Fichier CSV léger (suivi par Git).
* `docs/`: PDF des consignes.
* `scripts/`: Scripts Python.
* `notebooks/`: Notebooks Jupyter.
* `environment.yml`: Recette de l'environnement Conda.
