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



