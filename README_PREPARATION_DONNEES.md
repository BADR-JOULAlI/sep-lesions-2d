# Brief de préparation des données — Projet SEP 2D

Ce document résume les informations à transmettre à la personne chargée de préparer les données du projet. Il décrit le travail attendu, sans fournir de code. Il faut suivre en priorité les consignes officielles du cours si elles diffèrent sur un détail pratique.

## 1. But du projet

Le projet étudie des coupes cérébrales **IRM FLAIR en 2D** pour analyser les lésions de sclérose en plaques. Les mêmes coupes et masques experts serviront à trois volets :

- classification d’une coupe : présence ou absence d’au moins un pixel annoté comme lésion;
- explicabilité du classifieur avec Grad-CAM;
- segmentation 2D des lésions et analyse des régions détectées ou manquées.

Le travail de préparation doit donc conserver l’association exacte entre chaque image, son masque, sa coupe et son patient.

## 2. Jeux prévus par le protocole

- **Dataset A — développement : Mendeley MS**. Il sert à préparer les données, puis à répartir les patients entre entraînement, validation et test interne.
- **Dataset B — généralisation : MSSEG-1**. Il sert à l’évaluation externe indépendante. Pour l’expérience principale, les modèles et seuils choisis sur A sont appliqués à B sans réentraînement ni réglage sur B.

Avant de figer ce choix, vérifier que les fichiers nécessaires sont effectivement accessibles, que les images FLAIR et masques se correspondent, et que le masque retenu pour MSSEG-1 est clairement identifié (consensus ou autre annotation définie par le projet). Signaler toute limite d’accès ou d’annotation au groupe.

## 3. Travail de préparation demandé

### Audit et inventaire

Pour chaque jeu, relever :

- nombre de patients, volumes, coupes, coupes positives et négatives;
- formats des fichiers, dimensions, orientation et géométrie disponible;
- modalités présentes et confirmation de la séquence FLAIR utilisée;
- disponibilité du masque pour chaque image/volume et méthode d’annotation retenue;
- fichiers manquants, doublons, masques vides, incohérences de dimensions ou autres anomalies.

Ne pas compter les coupes comme des patients : toutes les statistiques doivent préciser leur unité.

### Appariement et conversion en 2D

- À partir des volumes, extraire des coupes axiales 2D de FLAIR et les coupes correspondantes des masques.
- Garder un identifiant patient stable et pseudonymisé, un identifiant de volume et l’indice de coupe pour retrouver chaque paire.
- Vérifier l’alignement image/masque avant et après l’extraction. Les transformations spatiales doivent être appliquées de façon cohérente aux deux.
- Conserver les sources originales et documenter l’orientation et les transformations appliquées.
- Garder les coupes contenant le cerveau selon un critère simple, documenté et commun à A et B. Indiquer le nombre de coupes écartées et la raison.
- Pour un redimensionnement éventuel, choisir la même taille d’entrée pour A et B; interpolation linéaire pour les images et plus proche voisin pour les masques.

### Labels et masques

Pour chaque coupe, créer le label de classification à partir du masque expert :

- `1` si le masque contient au moins un pixel lésionnel;
- `0` si aucun pixel lésionnel n’est annoté.

Conserver le masque binaire pour la segmentation. Documenter la convention utilisée pour les masques vides et le traitement des annotations très petites; ne pas supprimer silencieusement les petites régions.

### Séparation des patients

- Faire les divisions **par patient**, avant toute séparation en coupes : les coupes d’un même patient ne doivent jamais se retrouver dans plusieurs ensembles.
- Sur A, enregistrer les patients affectés à entraînement, validation et test interne.
- Garder B indépendant pour le test externe principal.
- Ne calculer les paramètres appris de prétraitement et ne choisir les seuils qu’à partir de l’entraînement/validation de A, selon le protocole du groupe.
- Si un sous-ensemble de B est utilisé pour une analyse exploratoire ou une adaptation séparée, le documenter et le séparer du test externe final.

## 4. Manifest conseillé

Fournir un fichier CSV ou TSV avec une ligne par coupe et, au minimum, ces colonnes :

| Champ | Contenu |
|---|---|
| `dataset` | A ou B, avec le nom du jeu |
| `patient_id` | identifiant pseudonymisé stable |
| `volume_id` | identifiant du volume/source |
| `slice_index` | indice de coupe axiale |
| `split` | train, validation, test interne A, ou test externe B |
| `image_path` | chemin relatif vers la coupe FLAIR préparée |
| `mask_path` | chemin relatif vers le masque correspondant |
| `label` | 0 ou 1, calculé depuis le masque |
| `height`, `width` | dimensions de la coupe préparée |
| `positive_pixels` | nombre de pixels lésionnels du masque |
| `notes` | anomalie ou décision particulière, si applicable |

Le manifeste ne doit contenir ni nom de patient ni information directement identifiante.

## 5. Livrables à remettre au groupe

1. Un inventaire/audit écrit des deux jeux et des problèmes rencontrés.
2. Un manifeste complet avec les patients, coupes, chemins, labels et divisions.
3. Les images FLAIR et masques 2D préparés, conservés dans un espace de stockage séparé du dépôt GitHub.
4. Une courte description des conversions : orientation, critères de coupes gardées, taille d’entrée, interpolation, normalisation et convention des masques.
5. Quelques vérifications visuelles image + masque superposé, notamment des exemples positifs, négatifs et de petites lésions.
6. Un résumé des effectifs par patient et par coupe, y compris les positifs/négatifs et les exclusions.

## 6. Points de vigilance

- Vérifier l’alignement image/masque et les valeurs du masque; les masques ne doivent pas être interpolés en valeurs continues.
- Une coupe négative signifie seulement qu’aucun pixel lésionnel n’est annoté sur cette coupe. Cela ne signifie pas que le patient est sain.
- Une composante connexe sur une coupe 2D n’est pas nécessairement une lésion clinique 3D distincte.
- Ne pas mélanger les patients entre les ensembles et ne pas utiliser les annotations expertes comme entrée d’un modèle à l’inférence.
- Ne pas entraîner ni ajuster un modèle sur B dans l’évaluation externe principale.
- Ne pas déposer d’IRM, de masques, d’identifiants ou de données médicales sur GitHub. Partager les fichiers uniquement dans l’espace autorisé pour le projet.

## 7. Résumé à communiquer

La priorité est de produire des paires FLAIR/masque fiables, alignées et traçables, avec des coupes 2D et un manifeste organisé par patient. Le point méthodologique le plus important est de séparer les données par patient et de préserver MSSEG-1 comme jeu indépendant de généralisation.