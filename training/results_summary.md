# Résultats — Classification A avec normalisation par patient (v2)

## Protocole

- Jeu A : Mendeley MS. 60 dossiers audités; 9 acquisitions déclarées non axiales ont été exclues par la préparation; 51 patients retenus. L’exclusion des 9 a été documentée visuellement mais reste à faire valider par le groupe.
- Split avant découpage, par patient : 36 entraînement, 8 validation, 7 test interne.
- 1 210 coupes 2D préparées : 863 train, 191 validation, 156 test interne; 642 positives et 568 négatives au total.
- Prétraitement d’intensité : pour chaque patient, calcul de p1 et p99,5 sur les intensités FLAIR finies et > 0 de toutes ses coupes retenues; les mêmes bornes sont appliquées à toutes ses coupes. Les pixels de fond/padding nuls sont exclus des statistiques. Les bornes sont calculées séparément pour chaque patient, sans labels et sans apprentissage de paramètres globaux.
- ResNet-18 et DenseNet-121 initialisés avec les poids ImageNet. Meilleur epoch selon l’AUC ROC de validation; seuil choisi sur la validation en maximisant le F1.
- RTX 5070 Laptop GPU; graine 42.
- IC à 95 % par bootstrap patient (3 000 réplications; 7 patients au test interne).

## Test interne

| Modèle | Epoch retenu | Seuil validation | Exactitude | Précision | Rappel | Spécificité | F1 | AUC ROC (IC 95 % patient) | AUC PR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet-18 | 1 | 0,32 | 0,833 | 0,768 | 0,948 | 0,722 | 0,849 | 0,938 (0,894–0,972) | 0,942 |
| DenseNet-121 | 2 | 0,71 | 0,904 | 0,919 | 0,883 | 0,924 | 0,901 | 0,970 (0,946–0,990) | 0,964 |

Les seuils proviennent uniquement de la validation A. Le test interne comporte 156 coupes de seulement sept patients; les coupes d’un patient ne sont pas indépendantes. Les intervalles ont été calculés par rééchantillonnage des patients et restent incertains avec ce petit effectif. DenseNet-121 est meilleur sur ce test interne, sans que cela démontre une généralisation externe.

## Statut et limites

- Les checkpoints v2 remplacent la version précédente normalisée par coupe dans le dépôt modèle Hugging Face.
- Aucun patient, masque, volume, identifiant pseudonymisé ou prédiction par coupe n’est publié.
- Le jeu B n’a pas été évalué; les seuils et modèles doivent rester figés avant le test externe.
- La normalisation est par patient, mais repose sur les pixels FLAIR > 0 des coupes préparées (pas sur un masque cérébral expert). Les images Mendeley sont avec crâne, MSLesSeg est fourni sans crâne : ce décalage doit être documenté et évalué.
- Les 9 exclusions d’orientation restent à faire valider par le groupe avant le rapport final.

## Fichiers locaux

Les checkpoints, métriques JSON, historiques et prédictions internes restent dans un dossier local hors du dépôt Git. Les fichiers de prédictions internes contiennent des IDs pseudonymisés et ne doivent pas être publiés.
