# Classification — Projet SEP 2D

Ce dossier contient le script local d’entraînement de la classification par coupe IRM FLAIR : ResNet-18 et DenseNet-121 avec poids ImageNet, mêmes divisions par patient, et choix du seuil sur la validation.

## Données

Le script lit `manifest.csv` ainsi que les tableaux `.npy` préparés. Les données et les sorties d’entraînement doivent rester hors du dépôt Git. Les labels sont ceux du manifeste préparé. Pour chaque patient, les bornes p1/p99,5 sont calculées sur les pixels FLAIR finis et strictement positifs de toutes ses coupes retenues; les mêmes bornes sont appliquées à chacune de ses coupes. Le fond/padding nul est exclu des statistiques. L’image normalisée en niveaux de gris est répétée sur trois canaux puis normalisée pour les poids ImageNet.

## Lancement

Dans PowerShell, avec PyTorch installé et la variable `$prep` pointant vers le dossier préparé :

```powershell
python .\training\train_classification.py `
  --data-dir $prep `
  --output-dir C:\chemin\hors_du_depot\classification_runs `
  --models resnet18 densenet121 `
  --epochs 12 --patience 4 --batch-size 8
```

Le meilleur epoch est choisi selon l’AUC ROC de validation. Le seuil de décision est ensuite sélectionné sur la validation pour maximiser le F1. Le test interne n’est évalué qu’après le choix du modèle et du seuil. Les statistiques p1/p99,5 sont calculées séparément par examen, sans utiliser les labels ni apprendre de paramètres globaux sur validation/test.

## Sorties

Le dossier de sortie contient les checkpoints (`*_best.pt`), l’historique d’entraînement, les prédictions par coupe et les métriques JSON. Ces fichiers peuvent contenir des identifiants pseudonymisés; gardez-les hors de Git et partagez-les selon les règles du projet.

Les résultats mis à jour sont consignés dans [results_summary.md](results_summary.md). Ils portent uniquement sur le test interne de Mendeley A; aucun résultat externe sur B n’est encore disponible.
