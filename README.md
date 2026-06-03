# Projet Smart Grid

## Description

Ce projet a pour objectif de prédire et d'analyser la consommation énergétique dans un réseau électrique intelligent (Smart Grid) en utilisant des techniques d'intelligence artificielle et d'apprentissage automatique.

Le système exploite des données de consommation électrique, construit une représentation du réseau sous forme de graphe et applique différents modèles de prédiction, notamment des modèles LSTM et GCN-LSTM.

## Fonctionnalités

* Chargement et prétraitement des données énergétiques.
* Construction d'un graphe représentant le réseau électrique.
* Entraînement de modèles de prédiction basés sur le Deep Learning.
* Comparaison des performances de différents modèles.
* Visualisation des résultats et des métriques d'évaluation.

## Structure du projet

```text
Projet_Smart_Grid/
│
├── data/          # Chargement et préparation des données
├── graph/         # Construction du graphe du réseau
├── models/        # Modèles de Machine Learning et Deep Learning
├── utils/         # Fonctions utilitaires
├── tests/         # Tests du projet
├── main.py        # Point d'entrée principal
└── requirements.txt
```

## Prérequis

* Python 3.10 ou supérieur
* pip

## Installation

Cloner le dépôt :

```bash
git clone https://github.com/wassimlaaribi10/Projet_Smart_Grid.git
cd Projet_Smart_Grid
```

Créer un environnement virtuel :

### Windows

```bash
python -m venv smartgrid_env
smartgrid_env\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv smartgrid_env
source smartgrid_env/bin/activate
```

Installer les dépendances :

```bash
pip install -r requirements.txt
```

## Exécution

Lancer le programme principal :

```bash
python main.py
```

## Technologies utilisées

* Python
* NumPy
* Pandas
* Scikit-learn
* PyTorch
* NetworkX
* Matplotlib

## Auteur

Wassim Laaribi

## Licence

Projet académique réalisé dans le cadre d'un projet d'étude.
