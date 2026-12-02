# Fiche de traçabilité du baseline

> **État au 17 novembre 2026 :** à la demande de l’utilisateur, les sorties générées par les scripts (baseline, archives de runs et expériences) ont été supprimées pour permettre une relance propre. Ce fichier conserve un résumé textuel historique; ses chemins de données, rapports et bundles ne sont plus présents. Reproduis le pipeline avant de présenter ces métriques comme résultat courant.

Ce document garde les identifiants et métriques des anciens runs. Les artefacts mentionnés dans les sections suivantes ont été effacés; aucun de ces runs n’est actuellement disponible pour inspection fichier par fichier.

## Source et extraction

- Dataset source : `data/raw/ASL_Alphabet_Dataset/asl_alphabet_train/`; l’archive d’origine est gardée dans `data/archive/ASL_Alphabet_Dataset.zip`.
- Extraction initiale : `baseline/01_extraction/` (`asl_landmarks_features.csv`, `rst_step1.txt`, `preview/`). Le CSV contient une ligne par image, y compris les échecs; le rapport a le taux global et le détail par classe. Les anciens checkpoints `parts/` et rapports redondants ont été retirés après l’achèvement de l’extraction.
- Volume : 233 391 images; détection MediaPipe initiale 71,80 %, soit 167 565 réussites et 65 826 échecs.
- Récupération : `baseline/05_recovery/runs/2026-11-14_02-08-01/`; 29 750 échecs retrouvés sur 65 826, 36 076 toujours en échec. Le rapport contient aussi le contrôle de transformation des coordonnées.

## Préparation et entraînement

| Branche | Run de préparation | Résumé |
|---|---|---|
| Originale | `baseline/02_preparation_original/runs/2026-11-16_12-29-35/` | 160 976 lignes gardées; 65 826 échecs et 6 589 quasi-doublons retirés. |
| Avec récupération | `baseline/02_preparation_recovered/runs/2026-11-16_12-30-04/` | 190 402 lignes gardées; 36 076 échecs et 6 913 quasi-doublons retirés. |

Ces deux dossiers sont les deux branches de l’étape de préparation, pas deux moitiés d’un même traitement : l’une utilise les détections initiales, l’autre les détections initiales plus celles retrouvées. Chacune ne garde ici que son run corrigé. Les 29 750 images retrouvées donnent 29 426 lignes propres supplémentaires après préparation : la branche récupérée élimine aussi 324 quasi-doublons de plus. Les premiers essais `2026-11-16_12-26-22` (original) et `2026-11-16_12-26-46` (récupéré) sont archivés dans `archive/legacy/02_preparation_pre_block_fix/`.

La correction consiste à calculer les blocs à partir de toutes les images sources, y compris celles sans landmarks, puis à retirer les échecs du jeu de train. Les premiers runs calculaient les blocs seulement à partir des images présentes dans le CSV et produisaient donc un autre split. Chaque run corrigé garde son `landmarks_clean.csv`, son `removed_rows.csv` et un `rst_step2.txt`; le résumé du rapport remplace les deux petits CSV de comptes redondants.

- Entraînement retenu : `baseline/03_training_recovered/runs/2026-11-16_12-30-43/` et reproduction `.../2026-11-16_12-32-13/`. Les deux utilisent la préparation récupérée corrigée et la graine fixe 0.
- L’ancien entraînement `2026-11-16_12-27-38` utilisait le premier split (test de 38 063 exemples); il est maintenant dans `archive/legacy/03_training_pre_block_fix/` et n’est pas le modèle de référence.
- Les deux runs utilisent `baseline/02_preparation_recovered/runs/2026-11-16_12-30-04/landmarks_clean.csv` et reproduisent les métriques. Ils vérifient la reproductibilité, pas la performance sur deux splits indépendants.
- Test : 39 005 échantillons. MLP : exactitude 95,63 %, macro-F1 95,35 %. k-NN : exactitude 93,03 %, macro-F1 92,72 % (comparaison enregistrée; la webcam utilise le MLP).
- Bundle pour la démo : `baseline/03_training_recovered/mlp_bundle.pt`.

## Comparaison A/B de récupération

- Résultats et historique : `baseline/06_recovery_comparison/`.
- Runs reproduits avec la graine fixe 0 : `2026-11-16_12-31-06`, `2026-11-16_12-34-04`, `2026-11-16_12-39-00`.
- Référence originale : `baseline/02_preparation_original/runs/2026-11-16_12-29-35/landmarks_clean.csv`.
- Données augmentées : `baseline/05_recovery/runs/2026-11-14_02-08-01/asl_landmarks_avec_recuperation.csv`.
- Le test commun contient 33 652 exemples. Modèle MLP A (originales) : exactitude 97,28 %, macro-F1 96,83 %. Modèle MLP B (originales + récupérées) : exactitude 96,88 %, macro-F1 96,34 %. Écart B−A : −0,40 point d’exactitude.
- Les blocs des images de test et validation sont exclus des entraînements. Cette conclusion décrit ce split et cette graine; elle n’établit pas que la récupération est nuisible dans tous les contextes.

## Limites d’interprétation

Le score de 95,63 % vient du test de la préparation récupérée, tandis que 97,28 % et 96,88 % viennent du test commun contrôlé A/B. Ces jeux ne sont pas identiques; ne compare pas ces nombres comme s’ils provenaient du même test. Le classifieur de l’étape 3 est évalué sur 27 classes (`A`–`Z` et `del`), y compris des images fixes de J et Z; la démo webcam exclut J et Z de la saisie statique. Ces scores ne sont donc pas une mesure webcam sur les seules 24 lettres statiques.

Les anciens résultats restent sous `archive/legacy/`. Ils ne remplacent pas le baseline corrigé, car certaines expériences antérieures ne réservaient pas les blocs de récupération comme le fait l’analyse A/B corrigée. La mesure webcam avec de nouvelles personnes reste à faire.

L’étape 4 (`day4_test_detection.py`) est un diagnostic ponctuel de variantes MediaPipe, pas une étape qui transforme le dataset ou le modèle. Aucun run corrigé de cette étape n’est dans le baseline actuel; l’ancien diagnostic conservé est sous `archive/legacy/02_preparation/runs/2026-11-14_01-01-01/test_detection/`.

## Contenu des dossiers et redondances

### `baseline/01_extraction/`

- `asl_landmarks_features.csv` est la donnée de travail complète : une ligne par image, avec les 63 coordonnées si la main a été détectée, ou le statut et la raison si elle ne l’a pas été.
- `rst_step1.txt` est l’unique rapport de l’extraction; il donne les nombres globaux et le détail par classe. Les anciens `check_report.csv`, `check_report.txt` et `evolution_chart.png` répétaient ce bilan sous d’autres formes; ils ont été retirés du baseline.
- `preview/` contient 810 images annotées d’exemples réussis et ratés. Ce ne sont pas des copies des landmarks : elles servent au contrôle visuel MediaPipe. Le dossier est facultatif lors d’une nouvelle extraction (`--preview`).
- `parts/` n’est qu’un checkpoint temporaire par classe, utile si l’extraction est interrompue. Il a été supprimé après la fusion réussie. Le code ne le conserve après réussite que si `--keep-parts` est demandé.

### `baseline/02_preparation_original/` et `baseline/02_preparation_recovered/`

Ce sont deux branches parallèles de préparation. La première part des détections de la passe initiale; la seconde part du CSV de l’étape 5, où certaines images ratées ont été récupérées. La seconde ne remplace donc pas le dossier original : les deux sont nécessaires à la comparaison A/B.

Chaque run corrigé conserve trois éléments : `landmarks_clean.csv` (jeu modèle avec `block_id` et split train/validation/test), `removed_rows.csv` (trace des lignes éliminées et de leur motif) et `rst_step2.txt` (bilan et tableaux par classe et split). `run_history.csv` donne le résumé des runs du dossier. Les petits CSV de comptage qui répétaient les tableaux du rapport ont été retirés des runs de référence. Il n’y a plus de copie de 200–235 Mo de `landmarks_clean.csv` à la racine : le code d’entraînement doit lire le CSV du run horodaté.

Les premiers essais du 16 novembre sont gardés sous `archive/legacy/02_preparation_pre_block_fix/`. Ils ne sont pas une deuxième version de données à combiner : leur découpage par blocs était construit à partir des seules lignes détectées. Les rapports et données y restent comme traces historiques, mais ne servent pas aux métriques de référence.

### `baseline/03_training_recovered/`

La racine contient `mlp_bundle.pt`, copie opérationnelle du modèle MLP chargé par la webcam, et `run_history.csv`, résumé des entraînements. Chaque dossier `runs/<date>/` contient son propre rapport, les scores par lettre, la matrice de confusion, la courbe d’entraînement et les bundles du run. Le MLP est le modèle utilisé pour la démo; les bundles k-NN restent dans les runs pour conserver la comparaison demandée et permettre l’inférence k-NN. Ils ne sont pas chargés par défaut par la webcam. Les répétitions corrigées ont toutes le même test de 39 005 exemples et reproduisent les scores annoncés.

### `baseline/05_recovery/`

`asl_landmarks_avec_recuperation.csv` est la sortie complète de la seconde passe et l’entrée de la préparation récupérée et de l’analyse A/B. `rst_recuperation.txt` est le rapport lisible unique du run. `recuperees_par_classe.csv` rend le tableau par lettre réutilisable dans un tableur; `controle_mapping.csv` garde le contrôle numérique du retour des coordonnées agrandies vers l’image source. Ces CSV recoupent des nombres du RST, mais restent des traces structurées, pas des copies du gros CSV de landmarks. Le contrôle de mapping a redétecté 99 images sur 100 déjà réussies; la médiane de l’écart maximal par image est 0,0182 en coordonnées normalisées, mais le maximum observé atteint 0,5629. Le contrôle n’a pas de seuil réussite/échec et ce pire cas doit être vérifié avant de présenter la seconde passe comme validée sur toutes les images.

### `baseline/06_recovery_comparison/`

Chaque run répète l’expérience A/B avec le même test réservé. `rst_comparaison.txt` rassemble les résultats; `recall_par_lettre.csv` et `confusions_cles.csv` conservent les détails par classe et les confusions ciblées sous forme exploitable. `comparaison_history.csv` permet de comparer les trois reproductions sans ouvrir chaque dossier. Les trois runs corrigés sont gardés car ils reproduisent le résultat sur le même split et avec la même graine; ils vérifient l’exécution déterministe, pas la variabilité entre graines ni la généralisation à d’autres personnes. Le dossier vide d’un essai interrompu a été supprimé.

Les rapports RST sont donc uniques à l’intérieur de chaque run. Les CSV de diagnostic des étapes 5 et 6 ne constituent pas un deuxième rapport texte : ils préservent des tableaux structurés pour vérification et réutilisation. L’archive `archive/legacy/` peut contenir des fichiers supplémentaires produits par les anciennes versions; elle sert à garder la trace et ne définit pas les sorties actuelles du code.
