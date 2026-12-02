# Clavier par épellation ASL

Application PC qui reconnaît les **formes statiques** de l’alphabet ASL avec une webcam. Un pilote vidéo séparé commence la reconnaissance de trois mots WLASL (`book`, `drink`, `computer`). J et Z demandent un mouvement et ne sont donc pas reconnues correctement par le classifieur d’image statique.

## Lire le projet dans l’ordre

1. Lis cette page et [l’index des résultats](results/README.md) pour comprendre l’objectif, les étapes et où les nouveaux résultats seront écrits.
2. Lis [`asl_pipeline/modeling.py`](asl_pipeline/modeling.py) : normalisation des 21 points et définition du MLP.
3. Lis [`asl_pipeline/data.py`](asl_pipeline/data.py) : tri stable et séparation par blocs de noms de fichiers.
4. Suis les scripts numérotés dans l’ordre ci-dessous. Le pilote vidéo des mots est séparé de la chaîne d’épellation des lettres.
5. Termine par [`asl_pipeline/webcam.py`](asl_pipeline/webcam.py), puis `language.py` et `gestures.py` pour voir la saisie, les suggestions et le choix par la deuxième main.

Les explications détaillées et les chiffres de chaque journée sont dans [`INDEX_RAPPORTS_JOURS_1_A_9.txt`](results/experiments/confidence_2026-11-18_18-57-56/INDEX_RAPPORTS_JOURS_1_A_9.txt).

## Parcours des données

```mermaid
flowchart LR
    A[Images ASL] --> B[01 MediaPipe: points de main]
    B --> C[02 Nettoyage et blocs train / val / test]
    C --> D[03 Entraînement et mesure MLP / k-NN]
    D --> E[07 Webcam: MLP lettres]
    E --> F[Texte épelé]
    F --> G[Filtre par préfixe et classement NLP bigramme]
    G --> H[Choix par 1, 2 ou 3 doigts de l'autre main]
    C --> I[04 Diagnostic des échecs de détection]
    I --> J[05 Seconde passe MediaPipe]
    J --> K[02 Préparation du jeu récupéré]
    K --> L[06 Comparaison A/B sur test commun]
    M[Clips WLASL isolés] --> N[Landmarks des deux mains]
    N --> O[32 frames normalisées + vitesses]
    O --> P[Conv1D + BiGRU]
    P --> Q[18 Webcam: prédiction de mots]
```

## Code et étapes

| Étape | Fichier | Rôle |
|---|---|---|
| 1 | [`day1_check.py`](day1_check.py) | Extrait les points de main pour toutes les images et note les réussites comme les échecs. |
| 2 | [`day2_prepare.py`](day2_prepare.py) | Nettoie les lignes et découpe les données en blocs train, validation et test. |
| 3 | [`day3_train_gpu.py`](day3_train_gpu.py) | Entraîne et mesure le MLP et le k-NN; la démo webcam charge le MLP `.pt` ou un modèle scikit-learn `.joblib`. |
| 3b | [`day3_realtime_models.py`](day3_realtime_models.py) | Compare Logistic Regression et ExtraTrees au MLP/k-NN, avec latence par prédiction et bundles utilisables par la webcam. |
| 4 | [`day4_test_detection.py`](day4_test_detection.py) | Applique la transformation retenue à toutes les images `aucune_main` (ou à un échantillon demandé avec `--n`) et mesure les nouvelles détections. |
| 5 | [`day5_recuperation.py`](day5_recuperation.py) | Retente les images sans main détectée avec agrandissement et marge, sans modifier les originaux. |
| 6 | [`day6_comparaison.py`](day6_comparaison.py) | Compare l’entraînement avec et sans données récupérées sur le même test réservé. |
| 7 | [`day7_webcam_demo.py`](day7_webcam_demo.py) | Saisie stable de lettres, suggestions, sélection par l’autre main et lecture vocale à la demande. |
| 8 | [`day8_collect_motion.py`](day8_collect_motion.py) | Enregistre des séquences de landmarks pour J et Z, sans sauvegarder la vidéo. |
| 9 | [`asl_pipeline/language.py`](asl_pipeline/language.py) | Classe les mots compatibles avec le préfixe selon un modèle bigramme local, sans dépendance externe. |
| 10 | [`day10_text_avatar.py`](day10_text_avatar.py) | Saisie une phrase et joue les animations A–Z d'un personnage 3D, avec une pause aux espaces. |
| 11 | [`day11_upper_body_avatar.py`](day11_upper_body_avatar.py) | Prototype Three.js séparé : personnage procédural cadré sur le buste et les mains, avant la création des poses ASL. |
| 17 | [`day17_wlasl_word_pilot.py`](day17_wlasl_word_pilot.py) | Pilote WLASL sur `book`, `drink` et `computer` : inventaire, extraction, Conv1D + BiGRU et évaluation vidéo. |
| 18 | [`day18_word_webcam_demo.py`](day18_word_webcam_demo.py) | Démo mots avec machine à états, source webcam ou vidéo, aperçu stabilisé et rejet des gestes incertains. |
| 19 | [`day19_sliding_buffer_benchmark.py`](day19_sliding_buffer_benchmark.py) | Compare des buffers glissants de 30 et 32 frames et le seuil 0,80 sur les clips test locaux. |
| 20 | [`day20_pose_ablation.py`](day20_pose_ablation.py) | Compare les bundles mains seules et mains + épaules/coudes/poignets; la webcam choisit le prétraitement depuis le bundle. |
| 22 | [`day22_wlasl_vocabulary_audit.py`](day22_wlasl_vocabulary_audit.py) | Audite le manifeste WLASL et prépare une sélection WLASL-100 avec les effectifs et splits par classe. |
Modules partagés : [`data.py`](asl_pipeline/data.py) (données et blocs), [`modeling.py`](asl_pipeline/modeling.py) (normalisation et MLP), [`vision.py`](asl_pipeline/vision.py) (images), [`webcam.py`](asl_pipeline/webcam.py) (inférence des lettres), [`word_model.py`](asl_pipeline/word_model.py) (features et Conv1D + BiGRU), [`sequence_utils.py`](asl_pipeline/sequence_utils.py) (rééchantillonnage temporel), [`pose_data.py`](asl_pipeline/pose_data.py) (extraction et normalisation du haut du corps), [`word_data.py`](asl_pipeline/word_data.py) (extraction vidéo), [`wlasl.py`](asl_pipeline/wlasl.py) (inventaire WLASL), [`word_webcam.py`](asl_pipeline/word_webcam.py) (inférence temporelle), [`language.py`](asl_pipeline/language.py) (classement des suggestions), [`signflow_avatar.py`](asl_pipeline/signflow_avatar.py) (serveur SignFlow), [`words_en.txt`](asl_pipeline/words_en.txt) et [`phrases_en.txt`](asl_pipeline/phrases_en.txt). Les tests sont dans [`tests/`](tests/).

## Day 10 — épellation du texte avec l'avatar 3D SignFlow

Day 10 ouvre une interface locale dans le navigateur. L'utilisateur saisit une phrase; le personnage SignFlow joue l'animation FBX de chaque lettre A–Z, avec une pause aux espaces. J et Z utilisent leurs clips animés. Les accents sont ramenés à leur lettre de base; la ponctuation marque une pause et n'est pas épelée. La vitesse des gestes est réglable et le modèle peut être tourné à la souris.

L'application sert l'interface et les assets depuis `127.0.0.1`; elle n'envoie pas le texte vers un service distant. Le rendu 3D utilise Three.js local, le modèle GLB et les clips FBX rangés sous `assets/signflow/`. La provenance et les licences sont documentées dans `assets/signflow/ASSET_ATTRIBUTION.txt`. Le dépôt SignFlow fournit le modèle et les 26 animations; les animations reproduisent les lettres, pas une traduction grammaticale du message.

Lance le mode navigateur avec l'une de ces commandes :

```powershell
$python = '.\venv\Scripts\python.exe'
& $python day10_text_avatar.py
# ou depuis le point d'entrée de la webcam :
& $python day7_webcam_demo.py --text-avatar
```

Le navigateur s'ouvre automatiquement. Garde le terminal ouvert pour que le serveur local continue; `Ctrl+C` l'arrête. Aucun modèle MLP ni webcam n'est requis. Sans `--text-avatar`, `day7_webcam_demo.py` lance toujours la démo webcam habituelle.

## Day 11 — avatar Three.js du haut du corps

Cette page construit un buste et deux mains articulées dans Three.js, puis permet d'épeler un texte. La paume est un volume elliptique lissé, avec un poignet étroit, un relief de pouce et des plis qui suivent sa surface. Les phalanges arrondies et effilées se plient progressivement vers la paume, indépendamment de leur écartement. Les lettres A, C, M, N, O, P, S et T ont des placements de pouce distincts. J est animé par l'auriculaire, tandis que Z suit une trajectoire du poignet avec le coude recalculé pour garder des longueurs de bras constantes. Les lettres se fondent les unes vers les autres et un espace marque une courte pause. La grille permet d'afficher une pose seule, et la souris permet d'inspecter les doigts en tournant le personnage.

Les mains sont fabriquées à partir de volumes et de phalanges paramétriques. Elles restent stylisées ; les poses et mouvements doivent être vérifiés visuellement et validés par une personne compétente en ASL avant d'être présentés comme exacts. Le prototype partage les modules Three.js locaux de SignFlow, mais utilise son propre HTML, CSS et JavaScript.

```powershell
& .\venv\Scripts\python.exe day11_upper_body_avatar.py
```

Le serveur affiche l'adresse locale et ouvre le navigateur. Garde le terminal ouvert pendant la visualisation ; `Ctrl+C` arrête le serveur. Clique sur une lettre pour l'afficher, ou saisis un texte et clique sur **Épeler**. J et Z tracent un mouvement pendant leur lecture. **Arrêter** interrompt la séquence et remet les doigts au repos.

## Comprendre les résultats

Le score du modèle sur les données séparées n’est pas une mesure de précision webcam. L’expérience actuelle et ses rapports sont conservés dans `results/experiments/confidence_2026-11-18_18-57-56/`. [`results/BASELINE.md`](results/BASELINE.md) garde aussi des chiffres plus anciens sous forme historique ; ne les confonds pas avec les résultats de l’expérience actuelle.

Après une nouvelle exécution, commence par `rst_step1.txt` (détection), puis `rst_step2.txt` (nettoyage et découpage), `rst_step3_gpu.txt` (scores), `rst_recuperation.txt` (seconde passe) et `rst_comparaison.txt` (A/B). `removed_rows.csv` liste les suppressions; les CSV de scores et de confusion donnent les détails par lettre.

Les anciens scores d’entraînement portaient sur 27 classes (`A` à `Z` et `del`), dont des images fixes de J et Z. La démo webcam exclut J et Z; ces scores ne représentent pas une précision webcam sur les 24 lettres statiques.

Le split par blocs de noms évite que des blocs consécutifs soient partagés entre train, validation et test. Ces blocs ne remplacent pas une séparation par personne. Le test webcam avec de nouvelles personnes reste à réaliser.

## Dossiers

```text
assets/mediapipe/                     modèle de détection des mains
assets/signflow/                      personnage GLB, animations A-Z et Three.js local
assets/three_upper_body/              prototype Three.js indépendant du buste et des mains
data/raw/ASL_Alphabet_Dataset/        images d’origine extraites
data/archive/ASL_Alphabet_Dataset.zip archive d’origine conservée
asl_pipeline/                         fonctions et interface partagées
tests/                                tests des fonctions du projet
results/experiments/                  nouveaux runs reproductibles (dossier daté)
results/README.md                     organisation des résultats à venir
results/BASELINE.md                   résumé textuel historique, artefacts effacés
venv/                                 environnement Python local
```

Les sorties de l’expérience actuelle sont conservées sous `results/experiments/confidence_2026-11-18_18-57-56/`; un nouveau lancement crée un autre dossier daté. L’étape 1 garde un CSV complet et un seul `rst_step1.txt`; ses CSV par classe sont des checkpoints temporaires, supprimés après fusion réussie. Ajoute `--preview` pour créer des exemples annotés et des comparaisons BGR/RGB dans `preview/color_conversion/`. Les deux côtés doivent avoir les mêmes couleurs à l’écran : la conversion change l’ordre des canaux en mémoire pour MediaPipe, pas l’apparence réelle de l’image. Les étapes 2, 3, 5 et 6 créent des runs horodatés.

## Installer et lancer

Le dossier comprend déjà un environnement local `venv`. Pour activer la lecture vocale, installe le moteur dans cet environnement :

```powershell
& .\venv\Scripts\python.exe -m pip install "pyttsx3>=2.90"
```

La synthèse utilise la voix système hors ligne. Après avoir entraîné le MLP, lance la démo webcam depuis PowerShell. Cette commande choisit le bundle du run `training_040/train_70_val_15_test_15` le plus récent, même si d’autres dossiers de résultats ont des noms différents :

```powershell
$model = Get-ChildItem .\results\experiments -Filter 'mlp_bundle.pt' -Recurse |
  Where-Object { $_.FullName -match 'training_040\\train_70_val_15_test_15\\mlp_bundle\.pt$' } |
  Sort-Object LastWriteTime -Descending | Select-Object -First 1
.\venv\Scripts\python.exe day7_webcam_demo.py `
  --model $model.FullName `
  --landmarker .\assets\mediapipe\hand_landmarker.task `
  --camera 0 --writing-hand Right --threshold 0.80 --stable-seconds 1.0
```

L’interface webcam présente la lettre et sa confiance, une barre de stabilité, le texte épelé, les suggestions et les raccourcis. Le squelette menthe indique la main d’épellation ; l’ambre indique la main de sélection. Par défaut, la main droite épelle et la main gauche reste disponible pour choisir les suggestions. Montre la main droite à la caméra. Pour épeler avec la gauche, passe `--writing-hand Left`; `--writing-hand auto` reprend l'ancien choix de la première main montrée seule. La touche `M` permet toujours de sélectionner manuellement une main en ne montrant qu'elle. Une lettre reconnue avec assez de confiance est ajoutée après une seconde de stabilité. Pour répéter la même lettre, retire la main environ 0,35 seconde.

Après au moins deux lettres, jusqu’à trois mots du lexique anglais local apparaissent. Le préfixe limite les candidats ; un modèle bigramme les classe selon leur fréquence dans un petit corpus de phrases et le mot complet précédent. Avec l’autre main, lève 1, 2 ou 3 doigts et garde le geste 0,65 seconde pour choisir la suggestion correspondante. Baisse les doigts avant un autre choix. Le compteur de doigts est une heuristique à valider avec les webcams de nouvelles personnes.

## NLP léger pour la prédiction de mots

La liste `words_en.txt` fixe le vocabulaire et le préfixe épelé fixe les candidats possibles. `language.py` classe ces candidats avec des fréquences de mots et de bigrammes apprises au chargement depuis [`phrases_en.txt`](asl_pipeline/phrases_en.txt). Un lissage donne aussi un score aux enchaînements absents du petit corpus. Le modèle est hors ligne, ne stocke pas les textes saisis entre les lancements et ne peut pas inventer un mot hors lexique.

`phrases_en.txt` est un corpus de démarrage constitué de phrases courantes, pas un corpus représentatif de l’anglais. Il sert à démontrer le classement contextuel ; il ne permet pas encore d’annoncer une précision de prédiction. La prochaine évaluation doit mesurer les résultats Top-1 et Top-3 sur des mots et phrases distincts du corpus, puis enrichir les données si nécessaire.

Appuie sur `T` pour lire à voix haute la phrase actuellement affichée. Cette commande est à la demande ; elle lit le texte saisi et n’interrompt pas la webcam. Appuie sur `V`, puis tape une lettre cible (A–I ou K–Y) pour démarrer le contrôle de 10 secondes. Ajuste ta main si la prédiction diffère, puis garde la cible stable une seconde. `Space` ajoute une espace, `Backspace` efface, `C` vide le texte et `Q` quitte.

Le seuil 0,80 est provisoire et n’est pas calibré sur de nouvelles personnes. J et Z sont exclues de la saisie statique.

## Pilote de reconnaissance des mots signés

Le pilote ajoute une voie vidéo indépendante de la saisie statique des lettres. Il commence avec trois glosses ASL de WLASL : `book`, `drink` et `computer`. Chaque clip reste dans un seul split vidéo. MediaPipe extrait les deux mains; le prétraitement commun centre les points sur les poignets, normalise par l’échelle de la paume, rééchantillonne à 32 frames et calcule les vitesses. Le modèle Conv1D + BiGRU apprend ensuite à distinguer ces trois classes. La webcam affiche un candidat pendant le mouvement, valide le mot à la fin de la séquence et affiche `INCONNU` sous le seuil calibré sur la validation.

Le téléchargement complet n’est pas nécessaire : `--download --audit-only` récupère seulement le manifeste et compte les clips des trois mots. La commande de téléchargement des vidéos cible ensuite chaque fichier du sous-ensemble. KaggleHub doit avoir accès au dataset. Utilise `--kaggle-login` pour saisir le jeton de manière interactive au cours du même lancement que le téléchargement : `kagglehub.login()` conserve l’authentification pour le processus courant, elle ne suffit donc pas si elle est exécutée dans une commande Python séparée. Les méthodes d’authentification sont décrites dans la [documentation KaggleHub](https://github.com/Kaggle/kagglehub#authenticate). N’envoie pas de jeton Kaggle dans le chat. Si les fichiers du dataset ont un autre chemin que `videos/<video_id>.mp4`, ajuste `--manifest-path` ou `--video-path-template`.

```powershell
$python = '.\venv\Scripts\python.exe'
& $python -m pip install -r requirements-word-pilot.txt
# Diagnostiquer les noms et chemins des fichiers Kaggle sans télécharger les données
& $python day17_wlasl_word_pilot.py --list-kaggle-files --kaggle-login

# Télécharger seulement les dossiers des trois mots du pilote
& $python day17_wlasl_word_pilot.py --download-class-folders --words book drink computer --kaggle-login

# Reprendre seulement computer après une coupure; les vidéos déjà terminées sont gardées
& $python day17_wlasl_word_pilot.py --download-class-folders --words computer --kaggle-login

# Baseline historique : séquence issue du clip entier, conservée pour comparaison
& $python day17_wlasl_word_pilot.py --extract-class-folders --train --words book drink computer --device auto

# Extraire le segment du signe, puis entraîner une nouvelle version sans écraser la baseline
$stamp = Get-Date -Format 'yyyy-MM-dd_HH-mm-ss'
$movementFeatures = ".\data\processed\wlasl_word_pilot\sequences_movement_segment_$stamp.npz"
& $python day17_wlasl_word_pilot.py --extract-class-folders --train --segment-signs `
  --class-folder-features $movementFeatures --device auto --epochs 80 --patience 12 `
  --start-speed 0.12 --end-speed 0.06 --ready-seconds 0.45 `
  --quiet-seconds 0.50 --min-motion-path 0.025 --occlusion-grace-seconds 0.20

# Auditer chaque clip : taux de détection, vitesse, votes d'ouverture, segments,
# prédiction entière/segmentée et comparaison exacte des features
$model = Get-ChildItem .\results\experiments\wlasl_word_pilot -Filter 'best_model.pt' -Recurse |
  Sort-Object LastWriteTime -Descending | Select-Object -First 1 -ExpandProperty FullName
& $python day21_word_pipeline_diagnostics.py `
  --features $movementFeatures `
  --model $model --device auto --start-speed 0.12 --end-speed 0.06 `
  --quiet-seconds 0.50 --min-motion-path 0.025 --occlusion-grace-seconds 0.20

# Comparer le buffer glissant 30/32 frames et le seuil proposé de 0,80, sans téléchargement
& $python day19_sliding_buffer_benchmark.py --device auto --buffer-lengths 30 32 --stride 4 --threshold 0.80

# Comparer mains seules à mains + épaules/coudes/poignets, sur le même split vidéo
& $python day20_pose_ablation.py --device auto

# 1. Télécharger le dataset entier comme dans kagglehub.dataset_download(handle), puis auditer
& $python day17_wlasl_word_pilot.py --download --download-full-dataset --audit-only --kaggle-login

# Variante légère : ne récupérer que le manifeste pour voir les effectifs
& $python day17_wlasl_word_pilot.py --download --audit-only --kaggle-login

# 2. Télécharger le sous-ensemble, extraire les landmarks et entraîner sur GPU si disponible
& $python day17_wlasl_word_pilot.py --download --extract --train --device auto --kaggle-login

# Tester un clip isolé sans caméra : le fichier doit contenir un seul signe.
# Les paramètres de segmentation et de rejet sont lus dans le bundle.
& $python day18_word_webcam_demo.py --model $model --video .\data\raw\wlasl_word_pilot\dataset\SL\book\07070.mp4 --video-single-sign --device auto

# 4. Webcam : essaie les index 0, 1 et 2, et DSHOW, MSMF puis ANY pour chacun
& $python day18_word_webcam_demo.py --model $model --device auto --camera-indices 0 1 2 --camera-backend auto

# Modèle avec pose : sélectionner le bundle combiné le plus récent
$poseModel = Get-ChildItem .\results\experiments\wlasl_word_pilot -Filter 'best_model.pt' -Recurse |
  Where-Object { $_.FullName -match 'pose_ablation_.*hands_plus_pose\\best_model\.pt$' } |
  Sort-Object LastWriteTime -Descending | Select-Object -First 1 -ExpandProperty FullName
& $python day18_word_webcam_demo.py --model $poseModel --camera-indices 0 1 2 --device auto
```

Place les mains dans le cadre et attends l'état `PRÊT`. L'entrée des mains ne déclenche pas une prédiction : le système attend une pose stable, puis un mouvement détecté sur plusieurs frames. Une courte perte de détection (0,20 s) ne désarme plus immédiatement le segmenter. Pour le nouveau modèle, un geste se termine après 0,50 s de calme; les réglages d'ouverture, de pause, de mouvement minimal et de tolérance d'occlusion sont enregistrés dans le bundle afin que l'entraînement et la webcam les partagent. Un mot n'est ajouté qu'après vérification du seuil de confiance et de la marge minimale calibrés sur la validation. Les touches sont `Q` pour quitter, `C` pour effacer la phrase, `Retour arrière` pour annuler le dernier mot, `+/-` pour changer le seuil et `,/.` pour changer la marge.

Le diagnostic effectué le 26 novembre 2026 sur les 32 clips locaux a ouvert au moins un segment pour chaque clip; un clip `drink` a produit deux segments et a été exclu de l'entraînement, car son étiquette vidéo ne permet pas d'attribuer automatiquement les deux segments. L'entraînement segmenté utilise 31 clips, des poids de classes calculés sur le split train, et garde les clips dans leurs splits vidéo. Sur le petit test local de cinq clips, la baseline clip entier obtient 3/5 (60 %) et le nouveau modèle segmenté 4/5 (80 %). Avec seuil 0,572 et marge 0,08 calibrés sur cinq clips de validation, 2/5 clips de test sont acceptés et les deux sont corrects. Cet échantillon est trop petit pour conclure à une reconnaissance fiable en webcam ou avec de nouvelles personnes.

Pour le nouveau modèle, le diagnostic des 32 clips trouve 28 prédictions Top-1 correctes au total, mais ce chiffre mélange train, validation et test et n'est donc pas une précision de généralisation. La comparaison des features correspondant aux segments d'entraînement donne un écart maximal de 0 et 31/31 correspondances exactes; le clip restant a deux segments et a été exclu de l'entraînement. Les identifiants des personnes ne sont pas disponibles; le split est par vidéo, pas par signataire. Les scores faibles/rejetés persistent, en particulier sur les gestes difficiles et certains clips `computer`; il faut ajouter des clips variés de plusieurs personnes avant de revendiquer une amélioration robuste.

La commande webcam affiche le FPS mesuré sur l'ordinateur et le 95e percentile du temps de boucle à la fermeture. Une lecture vidéo locale est limitée par le FPS du fichier et ne remplace pas la mesure webcam. Aucune caméra physique ne renvoyant d'image lors de l'inspection de ce poste, le FPS webcam reste à mesurer avec la commande caméra ci-dessus.

La commande webcam s'arrête avec un message expliquant les index et backends essayés si aucune caméra ne renvoie d'image. Le modèle mains + pose exige le Pose Landmarker local; la variante mains seules n'en a pas besoin. Le test par vidéo valide le chemin technique, mais ne mesure pas la précision webcam avec de nouvelles personnes.

Day 20 réutilise les séquences mains et les splits locaux, ajoute six points du haut du corps (épaules, coudes, poignets) normalisés par la largeur des épaules, puis réentraîne les deux variantes. Le rapport, les modèles, les matrices de confusion, la couverture de pose par vidéo et les prédictions appariées sont conservés dans un dossier `pose_ablation_*`. Le modèle Pose Landmarker est celui de [MediaPipe](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker?tab=Python); la variante combinée reste expérimentale : les résultats actuels ne montrent pas encore de gain global.

## Étendre le vocabulaire avec WLASL-100

Le modèle actuel reste le pilote à trois mots. Day 22 prépare un sous-ensemble de 100 glosses fréquentes, garde `book`, `drink` et `computer` s'ils passent le contrôle des effectifs, vérifie la présence de train/validation/test et écrit `class_inventory.csv`, `summary.json` et `selected_words.txt`. L'audit ne télécharge pas les vidéos. Le manifeste officiel décrit WLASL-100/300/1000/2000; les vidéos du dataset Kaggle doivent ensuite être récupérées séparément.

```powershell
$python = '.\venv\Scripts\python.exe'
$dataset = '.\data\raw\wlasl_word_pilot'
$manifest = Join-Path $dataset 'WLASL_v0.3.json'

# Télécharge seulement le manifeste public puis choisit 100 glosses assez fournies
& $python .\day22_wlasl_vocabulary_audit.py `
  --manifest $manifest --download-manifest --dataset-dir $dataset `
  --max-classes 100 --min-videos 10
$sourceAudit = Get-ChildItem .\results\experiments\wlasl_word_pilot -Directory |
  Where-Object { $_.Name -like 'vocabulary_audit_*' } |
  Where-Object { -not ((Get-Content (Join-Path $_.FullName 'summary.json') -Raw | ConvertFrom-Json).require_local_videos) } |
  Sort-Object LastWriteTime -Descending | Select-Object -First 1
$words = Get-Content (Join-Path $sourceAudit.FullName 'selected_words.txt')

# Télécharge les dossiers Kaggle correspondant seulement à cette liste
& $python .\day17_wlasl_word_pilot.py `
  --download-class-folders --words $words --kaggle-login
# En cas d'interruption, relance la même commande : les vidéos complètes sont gardées,
# les fichiers incomplets sont vérifiés par taille et retéléchargés individuellement.

# Ré-audite les clips reçus; écarte une classe si un split officiel manque localement
& $python .\day22_wlasl_vocabulary_audit.py `
  --manifest $manifest --dataset-dir $dataset --max-classes 100 `
  --min-videos 10 --require-local
$audit = Get-ChildItem .\results\experiments\wlasl_word_pilot -Directory |
  Where-Object { $_.Name -like 'vocabulary_audit_*' } |
  Sort-Object LastWriteTime -Descending | Select-Object -First 1
$words = Get-Content (Join-Path $audit.FullName 'selected_words.txt')

# L'archive des features garde un nom horodaté; le modèle reprend les réglages segmenter
$stamp = Get-Date -Format 'yyyy-MM-dd_HH-mm-ss'
$features = ".\data\processed\wlasl_word_pilot\wlasl100_segments_$stamp.npz"
& $python .\day17_wlasl_word_pilot.py `
  --extract-class-folders --train --segment-signs --words $words `
  --class-folder-features $features --device auto --epochs 80 --patience 12 `
  --start-speed 0.12 --end-speed 0.06 --ready-seconds 0.45 `
  --quiet-seconds 0.50 --min-motion-path 0.025 --occlusion-grace-seconds 0.20
```

Day 17 reprend les splits du manifeste si celui-ci est présent. Les clips restent dans leur split par vidéo; les données de signataires sont utilisées lorsqu'elles figurent dans le manifeste. L'extraction exclut les clips ambigus ou sans mouvement. Le rapport du modèle liste les classes sans exemple de validation ou de test après extraction. Pour tenter les 2 000 glosses plus tard, `--max-classes 0` sélectionne toutes celles qui ont au moins 10 vidéos et un exemple dans chacun des splits, mais cela demande beaucoup plus de vidéos et de calcul.

## Préparer la reconnaissance de J et Z

J et Z demandent une séquence de mouvement ; les photos fixes actuelles ne suffisent pas. Day 8 collecte des fenêtres webcam étiquetées pour construire ensuite un classifieur temporel. Pour chaque personne, lance une collecte par étiquette :

```powershell
$python = '.\venv\Scripts\python.exe'
$out = '.\results\experiments\motion_letters'
& $python day8_collect_motion.py --person P01 --label J --repetitions 20 --duration 1.5 --writing-hand Right --out $out
& $python day8_collect_motion.py --person P01 --label Z --repetitions 20 --duration 1.5 --writing-hand Right --out $out
```

Quand la fenêtre affiche `ESPACE`, place la main puis appuie sur Espace : le compte à rebours laisse deux secondes pour te préparer, puis la capture dure 1,5 seconde. Fais le mouvement demandé une fois par capture. Utilise un identifiant anonyme différent pour chaque personne (`P02`, `P03`, etc.). Le script écrit les landmarks, les horodatages et les labels dans un run unique ; il n’enregistre pas les images webcam. Les images où la main cible n’est pas détectée restent marquées `missing` et ne devront pas servir d’exemples positifs. Comme le collecteur ne prend que J et Z, il faudra calibrer le rejet et vérifier les fausses détections avec des séquences qui ne sont pas J ou Z avant d’activer ces lettres.

Day 8 prépare les données ; il ne reconnaît pas encore J/Z dans Day 7. Il faudra vérifier les séquences, entraîner un modèle temporel, séparer les essais par personne et mesurer les faux positifs avant d’activer ces lettres dans le clavier. La caméra Windows n’étant pas accessible lors du dernier essai, la collecte devra être lancée une fois les permissions caméra rétablies.

## Reproduire le pipeline

Les commandes suivantes utilisent le dataset local. Exécute-les dans PowerShell depuis le dossier du projet. `--copy-images` n’est pas activé : les originaux ne sont pas copiés à nouveau.

```powershell
$images = '.\data\raw\ASL_Alphabet_Dataset\asl_alphabet_train'
$python = '.\venv\Scripts\python.exe'
$stamp = Get-Date -Format 'yyyy-MM-dd_HH-mm-ss'
$experimentRoot = ".\results\experiments\$stamp"

# 1. Script day1 : extraction complète et quelques aperçus annotés
& $python day1_check.py --data $images --out (Join-Path $experimentRoot '01_extraction') --workers 4 --preview --samples 10

# 2. Préparation du jeu original
& $python day2_prepare.py `
  --csv (Join-Path $experimentRoot '01_extraction\asl_landmarks_features.csv') `
  --img_dir $images --out (Join-Path $experimentRoot '02_preparation_original')
$originalPrepRun = Get-ChildItem (Join-Path $experimentRoot '02_preparation_original\runs') -Directory |
  Sort-Object Name -Descending | Select-Object -First 1

# 3. Entraînement de comparaison original
& $python day3_train_gpu.py `
  --data (Join-Path $originalPrepRun.FullName 'landmarks_clean.csv') `
  --out (Join-Path $experimentRoot '03_training_original')

# 4. Tester la transformation retenue sur toutes les images sans détection
& $python day4_test_detection.py --img_dir $images --run $originalPrepRun.FullName --n 0 --workers 4

# 5. Seconde passe sur les échecs de l’extraction
& $python day5_recuperation.py `
  --csv (Join-Path $experimentRoot '01_extraction\asl_landmarks_features.csv') `
  --img_dir $images --out (Join-Path $experimentRoot '05_recovery') --workers 4
$recoveryRun = Get-ChildItem (Join-Path $experimentRoot '05_recovery\runs') -Directory |
  Sort-Object Name -Descending | Select-Object -First 1
$recoveryCsv = Join-Path $recoveryRun.FullName 'asl_landmarks_avec_recuperation.csv'

# Scripts day2 et day3 : préparation et entraînement du jeu récupéré
& $python day2_prepare.py `
  --csv $recoveryCsv --img_dir $images `
  --out (Join-Path $experimentRoot '02_preparation_recovered')
$recoveredPrepRun = Get-ChildItem (Join-Path $experimentRoot '02_preparation_recovered\runs') -Directory |
  Sort-Object Name -Descending | Select-Object -First 1
& $python day3_train_gpu.py `
  --data (Join-Path $recoveredPrepRun.FullName 'landmarks_clean.csv') `
  --out (Join-Path $experimentRoot '03_training_recovered')

# 6. Script day6 : comparaison A/B avec les mêmes blocs de test et de validation
& $python day6_comparaison.py `
  --ref (Join-Path $originalPrepRun.FullName 'landmarks_clean.csv') `
  --new $recoveryCsv --out (Join-Path $experimentRoot '06_recovery_comparison')

# 7. Script day7 : démo webcam avec le MLP récupéré
& $python day7_webcam_demo.py `
  --model (Join-Path $experimentRoot '03_training_recovered\mlp_bundle.pt') `
  --landmarker '.\assets\mediapipe\hand_landmarker.task' `
  --camera 0 --writing-hand Right --threshold 0.80 --stable-seconds 1.0
```

Le pipeline complet est long. La commande day1 génère 10 aperçus par classe; retire `--preview --samples 10` pour les désactiver. Les scripts day2 et day3 sont lancés une deuxième fois sur la branche récupérée. Le rapport indexé en haut de cette page décrit les étapes Day 1 à Day 9 ; la webcam n’a pas encore été évaluée avec de nouvelles personnes et la prédiction NLP n’a pas encore de score Top-1/Top-3.

## Comparer trois seuils MediaPipe

Pour comparer `min_hand_detection_confidence` à 0,50, 0,45 et 0,40, lance day1 trois fois sur le même dataset, avec un dossier de sortie distinct pour chaque seuil :

```powershell
$images = '.\data\raw\ASL_Alphabet_Dataset\asl_alphabet_train'
$python = '.\venv\Scripts\python.exe'
$stamp = Get-Date -Format 'yyyy-MM-dd_HH-mm-ss'
$compareRoot = ".\results\experiments\confidence_$stamp"
$out050 = Join-Path $compareRoot 'confidence_050'
$out045 = Join-Path $compareRoot 'confidence_045'
$out040 = Join-Path $compareRoot 'confidence_040'

& $python day1_check.py --data $images --out $out050 --workers 4 --min-hand-detection-confidence 0.50 --preview --samples 10
& $python day1_check.py --data $images --out $out045 --workers 4 --min-hand-detection-confidence 0.45 --preview --samples 10
& $python day1_check.py --data $images --out $out040 --workers 4 --min-hand-detection-confidence 0.40 --preview --samples 10

& $python compare_day1_confidence.py `
  --csv-050 (Join-Path $out050 'asl_landmarks_features.csv') `
  --csv-045 (Join-Path $out045 'asl_landmarks_features.csv') `
  --csv-040 (Join-Path $out040 'asl_landmarks_features.csv') `
  --out (Join-Path $compareRoot 'comparison')
```

Chaque run écrit son CSV, son rapport `rst_step1.txt` et 10 aperçus par classe. La comparaison écrit un bilan global, le détail par classe et le nombre d'images qui passent de `fail` à `ok` (ou l'inverse) par rapport à 0,50. Elle mesure le taux de détection; elle ne mesure pas à elle seule la précision des landmarks ou la qualité des lettres reconnues.

## Comparer cinq proportions train/validation/test

Après Day 1, cette commande relance Day 2 pour les trois seuils, puis Day 3 pour les cinq proportions choisies. Les mêmes graines sont gardées entre les essais. Day 3 recalcule les blocs en mémoire, donc il ne crée pas cinq copies du gros CSV nettoyé.

```powershell
$python = '.\venv\Scripts\python.exe'
$images = '.\data\raw\ASL_Alphabet_Dataset\asl_alphabet_train'
$compareRoot = '.\results\experiments\confidence_2026-11-18_18-57-56'

foreach ($threshold in @('040', '045', '050')) {
  $day1Csv = Join-Path $compareRoot "confidence_$threshold\asl_landmarks_features.csv"
  $prepOut = Join-Path $compareRoot "preparation_$threshold"
  & $python day2_prepare.py --csv $day1Csv --img_dir $images --out $prepOut
  if ($LASTEXITCODE -ne 0) { throw "Échec de Day 2 pour le seuil $threshold" }

  $prepRun = Get-ChildItem (Join-Path $prepOut 'runs') -Directory |
    Sort-Object Name -Descending | Select-Object -First 1
  & $python compare_split_ratios.py `
    --data (Join-Path $prepRun.FullName 'landmarks_clean.csv') `
    --out (Join-Path $compareRoot "training_$threshold")
  if ($LASTEXITCODE -ne 0) { throw "Échec de Day 3 pour le seuil $threshold" }
}
```

`compare_split_ratios.py` entraîne le MLP et le k-NN pour `80/10/10`, `75/15/10`, `70/15/15`, `65/15/20` et `60/20/20`. Les rapports par seuil et la synthèse sont conservés sous `$compareRoot`; `split_ratio_comparison_all_thresholds.csv` rassemble les quinze essais. Les pourcentages sont appliqués aux blocs et les parts en nombre d'images peuvent donc différer légèrement. Chaque précision de test porte sur le test de son propre split; ces scores ne remplacent pas un test webcam sur de nouvelles personnes.

## Comparer des modèles adaptés au temps réel

Pour tester deux alternatives légères sur le même split `0,40 / 70-15-15` que le MLP de référence :

```powershell
$python = '.\venv\Scripts\python.exe'
$experimentRoot = '.\results\experiments\confidence_2026-11-18_18-57-56'
$prepared = Join-Path $experimentRoot 'preparation_040\runs\2026-11-18_20-43-49\landmarks_clean.csv'
$mlp = Join-Path $experimentRoot 'training_040\train_70_val_15_test_15\mlp_bundle.pt'
$out = Join-Path $experimentRoot 'realtime_models_040_70_15_15'
& $python day3_realtime_models.py --data $prepared --mlp-bundle $mlp --out $out
```

Le script compare **Logistic Regression** et **ExtraTrees** au MLP et au k-NN sur les mêmes exemples. Il écrit l’exactitude, le macro-F1, la couverture au seuil de rejet initial `0,80`, la latence médiane et p95 du classifieur seul, ainsi que la taille des nouveaux modèles. Les artefacts `.joblib` peuvent être testés avec `day7_webcam_demo.py --model <fichier.joblib>`. Les latences rapportées n’incluent pas MediaPipe ni la capture caméra; mesure aussi le débit complet sur webcam avant de retenir un modèle.

## Dépendances et vérifications

Pour recréer l’environnement :

```powershell
python -m pip install -e ".[vision,training,test]"
```

Pour vérifier la suite unitaire :

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

Ces tests vérifient la logique des fonctions. Ils ne mesurent pas les performances webcam en situation réelle.
