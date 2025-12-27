import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt
import plotly.express as px

data = pd.read_csv("data/ACP/WHR2024.csv") #Retourne un objet DataFrame sur lequel on peut appliquer des méthodes et piocher des attributs.
                      
pays = data.pop("Country name") #On enlève la colonne "Country name" et on retourne un objet Serie contenant les infos de cette colonne
listePays = pays.values    #Représentation Numpy de cette Serie (liste des pays)
#print(listePays)

colonnes_a_enlever = ['Ladder score', 'upperwhisker', 'lowerwhisker']
Xraw=data.drop(columns=colonnes_a_enlever)

happiness_score = data['Ladder score']

features = Xraw.columns  #Labels des colonnes
#print(features)

X = Xraw.values     #Représentation Numpy du DataFrame
#print(matrice)

""" on utilise une méthode de scikitlearn pour combler les NaN, d'autres strat que la moyenne sont possibles"""

Ximp = SimpleImputer(missing_values=np.nan, strategy='mean').fit_transform(X) #On remplace les NaN par la moyenne de la colonne

"""avant d'effectuer l'ACP, on doit faire un preprocessing des données, on les centre et on les réduit"""

std_X = StandardScaler().fit_transform(Ximp) #On centre et on réduit nos données
std_X = pd.DataFrame(std_X,columns=features)
print(std_X.describe().round(3))

"""Avec ces données centrées et réduites, on aurait pu rajouter des zéros pour résoudre le problème des Nan"""

pca1 = PCA() #On appelle le constructeur de PCA

Xpca1 = pca1.fit_transform(std_X)

#Affichage de la variance des composantes 

plt.bar(range(1,len(pca1.explained_variance_)+1),pca1.explained_variance_)
plt.ylabel("Variance expliquée")
plt.xlabel("Composantes")
plt.plot(range(1,len(pca1.explained_variance_)+1),
         np.cumsum(pca1.explained_variance_),
         c='red',
         label="Variance expliquée cumulée")
plt.legend(loc='upper left')
plt.show()

# ---------------------------------------------------------------
import seaborn as sns

# Récupération des composantes (le mélange)
loadings = pd.DataFrame(pca1.components_.T, 
                        columns=[f'PC{i+1}' for i in range(len(features))], 
                        index=features)

plt.figure(figsize=(10, 8))
# On affiche la heatmap. Plus la couleur est foncée, plus la variable pèse dans la composante.
sns.heatmap(loadings, annot=True, cmap='RdBu', center=0, fmt=".2f")
plt.title("Preuve du mélange : De quoi sont composées les barres ?")
plt.xlabel("Les Composantes (Tes barres bleues)")
plt.ylabel("Tes variables d'origine")
plt.show()
# ---------------------------------------------------------------

#Affichage du nuage de points selon les 2 composantes principales

Xpca2 = PCA(n_components=2).fit_transform(std_X)

plt.figure()
scatter = plt.scatter(Xpca2[:,0],Xpca2[:,1],c=data['Ladder score'],cmap='Spectral')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.colorbar(scatter, label='Score de bonheur')
plt.show()

# 1. Création du DataFrame pour Plotly
# On repart des résultats de l'ACP (Xpca2)
df_plot = pd.DataFrame(Xpca2, columns=['PC1', 'PC2'])

# 2. Ajout des colonnes (Correction : on utilise .values pour éviter les erreurs d'index)
df_plot['Country'] = pays.values
df_plot['Happiness'] = happiness_score.values

# 3. Création du graphique interactif
fig = px.scatter(df_plot, 
                 x='PC1', 
                 y='PC2',
                 color='Happiness',      # La colonne qui donne la couleur
                 hover_name='Country',   # La colonne qui donne le nom au survol
                 title='ACP du Bonheur Mondial (Interactif)',
                 template='plotly_white',
                 color_continuous_scale='RdYlBu',
                 labels={'PC1': f"PC1 ({pca1.explained_variance_ratio_[0]:.1%} var)",
                         'PC2': f"PC2 ({pca1.explained_variance_ratio_[1]:.1%} var)"}
                 )

# Optionnel : Inverser l'échelle de couleur si Rouge = Triste et Bleu = Heureux
fig.update_layout(coloraxis_reversescale=True)

# 4. Affichage
#fig.show()

# Si fig.show() ne marche pas (page blanche), décommentez la ligne ci-dessous pour sauvegarder en HTML :
fig.write_html("acp_bonheur_interactif.html")
print("Graphique sauvegardé sous 'acp_bonheur.html'. Ouvrez ce fichier dans votre navigateur !")

#Avec 3 composantes

Xpca3 = PCA(n_components=3).fit_transform(std_X)

fig = plt.figure()

ax = fig.add_subplot(111,projection='3d')
scatter3d = ax.scatter(Xpca3[:,0], Xpca3[:,1], Xpca3[:,2], c=data['Ladder score'], cmap='Spectral')

ax.scatter(Xpca3[:,0],Xpca3[:,1],Xpca3[:,2],c=data['Ladder score'],cmap='Spectral')

ax.set_xlabel('PC1')
ax.set_ylabel('PC2')
ax.set_zlabel('PC3')

plt.colorbar(scatter3d, label='Score de bonheur')
plt.show()