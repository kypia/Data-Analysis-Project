import scipy.stats as stats
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.graphics.factorplots import interaction_plot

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
    valeurs = y[15*i:(15*(i+1))]

    ax = axes_flat[i]
    stats.probplot(valeurs, dist="norm", plot=ax)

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

print("p-value du test de Levene : ", stats.levene(*lots).pvalue, "\n")

"""La valeur de la p-value nous indique que nous pouvons pas rejeter H0 avec certitude"""

#Anova à 1 facteur : nous voulons ici regarder l'impact des lots sur la moyenne 
# (on exclue donc la distinctino en runs)
# H0 : les moyennes sont égales V.S H1 : au moins une des moyennes diffère des autres

print("Résultat de l'ANOVA 1 : ", stats.f_oneway(*lots), "\n")

"""L'ANOVA à un facteur effectuée sur les 5 lots nous donne une statistique 
f^ d'environ 3.9 ce qui suggère donc que les lots ont bien une influence sur les 
mesures. De plus, la p-value < 0.05 nous conforte dans cette idée. 
Nous rejetons donc H0"""

#Nous allons maintenant déterminer quel(s) lot(s) ont des moyennes qui s'éloignent le plus
# en utilisant un test de Tukey

valeurs = lots.flatten()
groupes = np.repeat(np.arange(5), 15)
resultats_tukey = pairwise_tukeyhsd(endog=valeurs, groups=groupes, alpha=0.05)
print(resultats_tukey, "\n")

""""Le test de Tukey nous montre qu'il y a un soucis au niveau des comparaisons des lots 2-5 et 3-5"""

#Visualisation

moyennes = np.mean(lots, axis=1)
moyenne_globale = np.mean(lots)
x = np.arange(len(moyennes))

plt.scatter(x, moyennes, color='blue', s=100, label='Moyenne du lot', zorder=5)
plt.axhline(y=moyenne_globale, color='red', linestyle='--', linewidth=2, label='Moyenne globale')
plt.vlines(x=x, ymin=moyenne_globale, ymax=moyennes, color='gray', alpha=0.5)
plt.title("Écart des moyennes par lot vs Moyenne globale")
plt.xlabel("Lots")
plt.ylabel("Moyennes")
plt.xticks(x, [f"Lot {i+1}" for i in x])
plt.legend()
plt.grid(True, alpha=0.3)

plt.show()

""""Après visualiastion, nous constatons clairement que la moyenne 
du groupe 5 s'éloigne le plus de la moyenne globale"""

#ANOVA à 2 facteurs : 

optical_density = data.values[:, 0]
lot = data.values[:, 1]
run = data.values[:, 2]
data = pd.DataFrame(np.transpose(np.asarray([optical_density, lot, run])), columns=['absorbance','lot', 'run'])

rl1 = ols('absorbance ~ C(lot) + C(run) + C(lot):C(run)', data=data).fit()
aov_table = sm.stats.anova_lm(rl1, typ=2)
print("Anova 2 :", aov_table)

#Nous concluons que les runs ont, comme les lots, une influence sur 
# la moyenne tout comme l'interaction entre eux 

fig, ax = plt.subplots(figsize=(10, 6))

# 3. Création du graphique d'interaction
# x       : La variable en abscisse (ici les Runs)
# trace   : La variable qui définit les lignes (ici les Lots)
# response: La variable mesurée (l'Absorbance / Optical Density)
interaction_plot(x=run, 
                 trace=lot, 
                 response=optical_density, 
                 colors=['red', 'blue', 'green', 'orange', 'purple'], 
                 markers=['D', '^', 'o', 's', 'x'], # Des formes différentes pour bien distinguer (Losange, Triangle...)
                 ms=10, # Taille des marqueurs
                 ax=ax)

# 4. Esthétique (Titres et Grille)
plt.title('Graphique d\'Interaction : Effet du Lot et du Run sur l\'Absorbance', fontsize=14)
plt.xlabel('Run', fontsize=12)
plt.ylabel('Absorbance Moyenne', fontsize=12)
plt.legend(title='Numéro de Lot', bbox_to_anchor=(1.05, 1), loc='upper left') # Légende sur le côté
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout() # Pour éviter que la légende soit coupée

# 5. Sauvegarde et Affichage
plt.show()