# Index des résultats

Les fichiers et dossiers générés par les scripts ont été supprimés pour repartir de zéro. Le dataset source, les scripts, les dépendances et les documents sont conservés.

## Où les prochains résultats seront écrits

Les commandes du [README principal](../README.md#reproduire-le-pipeline) créent un nouveau dossier daté sous `results/experiments/<date-heure>/`.

- L’étape 1 écrit le CSV complet et `rst_step1.txt`; `parts/` sert de checkpoint temporaire. Avec `--preview`, elle crée les images annotées et un comparatif côte à côte de BGR/OpenCV et RGB/MediaPipe. Les couleurs paraissent identiques à l’écran, car l’ordre RGB est converti à nouveau pour enregistrer correctement l’aperçu JPEG.
- Les étapes 2, 3, 5 et 6 créent des dossiers `runs/<horodatage>/` avec leurs rapports et traces.
- L’étape 4 écrit son diagnostic dans `test_detection/` à l’intérieur du run de préparation.
- L’étape 7 n’écrit pas de résultat de dataset; elle ouvre la webcam et utilise le MLP créé à l’étape 3.
- Le pilote de mots Day 17 écrit les inventaires et runs sous `results/experiments/wlasl_word_pilot/`; les séquences de landmarks restent sous `data/processed/wlasl_word_pilot/`.
- Day 18 ouvre la webcam pour tester le modèle de mots et n’écrit aucun fichier vidéo.

[`BASELINE.md`](BASELINE.md) conserve une note historique sur les anciens chiffres; les fichiers sources correspondants ont été supprimés. Il faut relancer les scripts avant d’utiliser de nouvelles métriques.
