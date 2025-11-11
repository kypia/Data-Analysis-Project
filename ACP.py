import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import pandas as pd
data = pd.read_csv("data/ACP/WHR2024.csv")

parametres = data.columns
donnees = data.values
listePays = donnees[:, 0]
data = data.drop(columns='Country name')
matrice = data.values
pca = PCA() #On appelle le constructeur de PCA
pca.fit(matrice)