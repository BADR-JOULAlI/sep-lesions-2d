# Résultats — Classification sur Mendeley A

## Protocole

- 60 paires FLAIR/masque auditées; 9 patients hors du split axial, selon la configuration de préparation; 51 patients utilisables.
- Split par patient : 36 entraînement, 8 validation, 7 test interne.
- 1 210 coupes préparées au total : 863 train, 191 validation, 156 test interne.
- ResNet-18 et DenseNet-121 initialisés avec les poids ImageNet.
- Meilleur epoch sélectionné sur l’AUC ROC de validation; seuil choisi sur la validation en maximisant le F1.
- Les métriques ci-dessous sont mesurées une seule fois sur le test interne. IC à 95 % calculés par bootstrap des patients (3 000 réplications; n = 7 patients).

## Test interne

| Modèle | Seuil | Exactitude | Précision | Rappel | Spécificité | F1 | AUC ROC (IC 95 % patient) | AUC PR | VP | FP | FN | VN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet-18 | 0,39 | 0,840 | 0,765 | 0,974 | 0,709 | 0,857 | 0,923 (0,877–0,968) | 0,919 | 75 | 23 | 2 | 56 |
| DenseNet-121 | 0,60 | 0,859 | 0,789 | 0,974 | 0,747 | 0,872 | 0,972 (0,962–0,986) | 0,970 | 75 | 20 | 2 | 59 |

## Interprétation prudente

DenseNet-121 obtient de meilleurs scores sur ce split interne; les deux modèles ont le même rappel au seuil validé, avec deux faux négatifs chacun. Le test ne comprend que sept patients : les coupes d’un même patient ne sont pas des observations indépendantes, et les intervalles restent très incertains avec si peu de patients. Ces résultats sont exploratoires et ne démontrent pas une performance clinique ni une généralisation externe.

Le jeu B n’a pas été évalué. Il faudra confirmer qu’il correspond bien au jeu indépendant demandé par le professeur (MSSEG-1) avant de rapporter une généralisation.

## Fichiers de sortie

Les checkpoints, prédictions complètes et fichiers JSON sont enregistrés hors du dépôt, dans `classification_runs_gpu`. Les tableaux de prédictions ne doivent pas être publiés avec des données médicales.
