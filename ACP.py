import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import pandas as pd

data = pd.read_csv("data/ACP/WHR2024.csv") #Retourne un objet DataFrame sur lequel on peut appliquer des méthodes et piocher des attributs.
                      
pays = data.pop("Country name") #On enlève la colonne "Country name" et on retourne un objet Serie contenant les infos de cette colonne
listePays = pays.values    #Représentation Numpy de cette Serie (liste des pays)
#print(listePays)
features = data.columns  #Labels des colonnes
#print(features)

X = data.values     #Représentation Numpy du DataFrame
#print(matrice)

"""avant d'effectuer l'ACP, on doit faire un preprocessing des données, on les centre et on les réduit,
t'avais raison bg"""

std_X = StandardScaler().fit_transform(X) #On centre et on réduit nos données
std_X = pd.DataFrame(std_X,columns=features)
print(std_X.describe().round(3))

"""Problème : il y a des missing values, je ne sais pas si c'est intentionnel mais ça nique l'ACP.
Il faudrait peut être rajouter des valeurs moyennes pour ne pas biaiser le truc car juste mettre 0 c'est ciao
ou alors retirer ces pays."""

pca = PCA(n_components=2) #On appelle le constructeur de PCA pour conserver 2 PC



