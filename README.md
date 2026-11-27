# Analyse 2D des lésions de sclérose en plaques

Projet de vision par ordinateur médicale consacré à la détection et à la localisation de lésions de sclérose en plaques (SEP) sur des coupes cérébrales IRM FLAIR 2D.

## Objectif

Étudier comment trois tâches complémentaires peuvent améliorer l’analyse des mêmes coupes :

- **Classification** : prédire si une coupe contient au moins un pixel lésionnel annoté.
- **Explicabilité** : produire des cartes Grad-CAM et examiner leur localisation par rapport aux annotations expertes.
- **Segmentation** : prédire un masque lésionnel 2D et analyser les régions détectées ou manquées.
- **Collaboration entre tâches** : comparer une stratégie de collaboration à des modèles indépendants et mesurer ses effets sur les erreurs et les petites régions.

Ce projet est pédagogique et expérimental. Ses résultats ne constituent pas un outil de diagnostic médical.

## Jeux de données envisagés

Le protocole du projet prévoit deux jeux indépendants :

- **Mendeley MS** : jeu de développement envisagé, avec des images FLAIR et des masques de lésions experts.
- **MSSEG-1** : jeu de généralisation envisagé, avec des images FLAIR et des annotations de lésions. Sa préparation dépend de la vérification des fichiers, des annotations et de l’accès effectif aux données.

Les données médicales ne sont pas stockées dans ce dépôt GitHub. Les éventuels espaces de stockage de données et leurs accès sont gérés séparément. Les fichiers d’imagerie, masques, identifiants de patients et poids de modèles ne doivent pas être ajoutés ici.

## Protocole général

1. Vérifier la correspondance entre images FLAIR et masques, les dimensions, les orientations et les coupes disponibles.
2. Extraire les coupes 2D et dériver le label de classification à partir du masque expert.
3. Séparer les données par patient avant de créer les ensembles d’entraînement, de validation et de test.
4. Définir les mêmes règles de prétraitement pour les deux jeux, en ajustant les paramètres uniquement sur l’entraînement du jeu de développement.
5. Entraîner et sélectionner les modèles sur le jeu de développement; figer les modèles et seuils avant l’évaluation externe.
6. Évaluer le jeu de généralisation sans réentraînement ni ajustement de seuil pour l’expérience principale.

## Évaluations prévues

- **Classification** : matrice de confusion, précision, rappel/sensibilité, spécificité, F1 et AUC.
- **Grad-CAM** : Energy Inside sur les coupes positives, comparaison spatiale avec les masques et test de sanity check.
- **Segmentation** : Dice, IoU, précision et rappel pixel par pixel, plus analyse des régions détectées, manquées et faussement prédites.
- **Généralisation et collaboration** : comparaison des résultats sur les deux jeux, analyse croisée des erreurs et mesure du gain ou de la dégradation apporté par la collaboration.

## Structure prévue du dépôt

Ce dépôt commence par la documentation du projet. Les notebooks, scripts et résultats pourront être ajoutés ultérieurement si nécessaire. Aucun code ni jeu de données n’est inclus pour le moment.

## Références des jeux de données

- [Mendeley Data — MS lesion dataset](https://data.mendeley.com/datasets/8bctsm8jz7/1)
- [MSSEG-1 — portail Shanoir](https://shanoir.irisa.fr/shanoir-ng/challenge-request)