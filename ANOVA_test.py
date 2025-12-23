import scipy.stats as stats
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#Création du dataframe pandas en lisant le csv avec tab comme séparateur
data = pd.read_csv("data/ANOVA/Elisa_HIV.csv", sep='\t')

y = data.values[:, 0]
x = data.values[:, 1]

runs = data.values[:, 2]

couleurs_dict = {
    1 : "g",
    2 : "r",
    3 : "b",
    4 : "magenta",
    5 : "yellow" 
}

couleurs_points = [couleurs_dict[run] for run in runs]

plt.scatter(x, y, c=couleurs_points)
plt.xlabel("Run (x)")
plt.ylabel("Optical density (y)")
plt.show()

"""Ajouter (si possible) plot de la décomposition de SCtot (Huygens)"""

#Tests d'hypothèse :

#1. Indépendance : on suppose l'indépendance (nettoyage de la machine entre chaque test)

#2. Population normale : on suppose que les populations issues de chaque catégorie 
# suivent une distribution normale. Nous utilisons ici un test de Shapiro sur chacun des lots

for i in range(5):
    print(f"Test de Shapiro pour le lot {i+1} (p-value): ", stats.shapiro(y[15*i:(15*(i+1))]).pvalue)

#Vérification avec QQplot (Quantile-Quantile)

fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(18, 10))
axes_flat = axes.flatten()

for i in range(5):
    data = y[15*i:(15*(i+1))]

    ax = axes_flat[i]
    stats.probplot(data, dist="norm", plot=ax)

    ax.set_title(f"QQ-plot via Scipy pour le lot {i+1}")
    ax.grid(True, alpha=0.3)

fig.delaxes(axes_flat[5])
plt.tight_layout()
plt.show()

"""A priori, les lots 1 et 5 ne suivent pas exactement une 'belle' loi normale 
de par leur p-value < 0.05 et visuellement sur les QQ-plot, les points ne concordent 
pas suffisamment avec la droite de Henry..."""

#3. Homoscédasticité : nous voulons vérifier que les variances de chaque 
# groupe ne sont pas trop écartées
# H0 : sigma égaux V.S H1 : au moins un des sigma diffère
# Nous utilisons ici le test de Levene
""""The Levene test tests the null hypothesis that all input samples are 
from populations with equal variances. Levene’s test is an alternative to 
Bartlett’s test bartlett in the case where there are significant deviations 
from normality. << from Scipy >>"""

lots = np.zeros((5, 15))
for i in range(5):
    lots[i] = y[15*i:(15*(i+1))]

print("p-value du test de Levene : ", stats.levene(*lots).pvalue)

"""La valeur de la p-value nous indique que nous pouvons pas rejeter H0 avec certitude"""

#Anova à 1 facteur : nous voulons ici regarder l'impact des lots sur la moyenne 
# (on exclue donc la distinctino en runs)
# H0 : les moyennes sont égales V.S H1 : au moins une des moyennes diffère des autres

print("Résultat de l'ANOVA 1 : ", stats.f_oneway(*lots))

"""L'ANOVA à un facteur effectuée sur les 5 lots nous donne une statistique 
f^ d'environ 3.9 ce qui suggère donc que les lots ont bien une influence sur les 
mesures. De plus, la p-value < 0.05 nous conforte dans cette idée. 
Nous rejetons donc H0"""

#ANOVA à 2 facteurs : 