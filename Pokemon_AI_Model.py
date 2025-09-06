# Imports
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from imblearn.under_sampling import RandomUnderSampler

import matplotlib.pyplot as plt
import seaborn as sns

#Reads the data
data = pd.read_csv("C:\Sathvik Desktop\Coding_Projects\Pokemon AI Model\pokemon.csv")
data.info()

datadup = data.copy()
datadup.drop(columns=["abilities", "against_bug", "against_dark","against_dragon", "against_electric", "against_fairy", "against_fight", "against_fire", "against_flying", "against_ghost", "against_grass", "against_ground", "against_ice", "against_normal", "against_poison", "against_psychic", "against_rock", "against_steel", "against_water", "base_egg_steps", "base_happiness", "base_total", "capture_rate", "classfication", "experience_growth", "height_m", "japanese_name", "percentage_male", "pokedex_number", "type1", "type2", "weight_kg", "generation"], inplace=True)

#Processes the data (deletes unwanted columns)
data.drop(columns=["abilities", "against_bug", "against_dark","against_dragon", "against_electric", "against_fairy", "against_fight", "against_fire", "against_flying", "against_ghost", "against_grass", "against_ground", "against_ice", "against_normal", "against_poison", "against_psychic", "against_rock", "against_steel", "against_water", "base_egg_steps", "base_happiness", "base_total", "capture_rate", "classfication", "experience_growth", "height_m", "japanese_name", "name", "percentage_male", "pokedex_number", "type1", "type2", "weight_kg", "generation"], inplace=True)

#Prints new data
print(data)

#Splits the data into data without the legendary column and data with it
X = data.drop(columns=["is_legendary"])
y = data["is_legendary"]

# Resamples the data so it is not as imbalanced
rus = RandomUnderSampler(random_state=42)
X_resampled, y_resampled = rus.fit_resample(X, y)
print("Original class distribution:", y.value_counts())
print("Resampled class distribution:", y_resampled.value_counts())

#ML Preprocessing
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.25, random_state=42)

scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

#Machine Learning model
def tune_model(X_train, y_train):
    param_grid = {
        "n_neighbors":range(1,21),
        "metric" : ["euclidean", "manhattan", "minkowski"],
        "weights" : ["uniform","distance"]
    }

    model = KNeighborsClassifier()
    grid_search = GridSearchCV(model, param_grid, cv=5, n_jobs=-1)
    grid_search.fit(X_train, y_train)
    return grid_search.best_estimator_


best_model = tune_model(X_train, y_train)



# Predictions and evaulate
def evaluate_model(model, X_test, y_test):
    prediction = model.predict(X_test)
    accuracy = accuracy_score(y_test, prediction)
    matrix = confusion_matrix(y_test, prediction)
    return accuracy, matrix

accuracy, matrix = evaluate_model(best_model, X_test, y_test)

print(f'Accuracy: {accuracy*100:.2f}%')
print(f'Confusion Matrix:')
print(matrix)


# Plot
def plot_model(matrix):
    plt.figure(figsize=(10,7))
    sns.heatmap(matrix, annot=True, fmt="d", xticklabels=["Not Legendary","Legendary"], yticklabels=["Not Legendary","Legendary"])
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Value")
    plt.ylabel("True Values")
    plt.show()


plot_model(matrix)

choice = 0
secondTime = False
while(not(choice == 1 or choice == 2 or choice == 3)):
  choice = int(input("Would you like to input the base stats (1), the name of the pokemon (2), or quit (3): "))
  if(secondTime):
    print("Enter a valid choice")
  secondTime = True

if(choice == 1):
  attack = int(input("What is the attack statistic of the Pokemon: "))
  defense = int(input("What is the defense statistic of the Pokemon: "))
  hp = int(input("What is the hp of the Pokemon: "))
  sp_attack = int(input("What is the special attack statistic of the Pokemon: "))
  sp_defense = int(input("What is the special defense statistic of the Pokemon: "))
  speed = int(input("What is the speed of the Pokemon: "))
  user_features = np.array([[attack, defense, hp, sp_attack, sp_defense, speed]])
elif(choice == 2):
  name = input("What is the name of the Pokemon: ")
  while(name not in list(datadup['name'])):
    print("Enter a valid Pokemon name")
    name = input("What is the name of the Pokemon: ")
  statrow = datadup.loc[datadup['name'] == name]
  liststatrow = statrow.values.tolist()[0]
  print(liststatrow)
  user_features = np.array([[liststatrow[0], liststatrow[1], liststatrow[2], liststatrow[4], liststatrow[5], liststatrow[6]]])
else:
  print("Quitting")
  quit()


user_features_scaled = scaler.transform(user_features)
prediction = best_model.predict(user_features_scaled)
print("This Pokemon is", "Legendary" if prediction[0] == 1 else "Not Legendary")
