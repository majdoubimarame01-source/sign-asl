# Provenance de la version combinee

- Code alphabet statique copie depuis vf/lastversion asl_sign.
- Poids lettres : models/mlp_bundle_A-Z_pondere.pt. SHA-256 : CBCE0D47CD7E0FC434A50830D3EEB0E11998A0774A1CB81A25800082113F23D6
- MediaPipe Tasks : assets/mediapipe/hand_landmarker.task. SHA-256 : FBC2A30080C3C557093B5DDFC334698132EB341044CCEE322CCF8BCF3607CDE1
- Ancienne banque DTW (48 clips) conservee : data/word_references/.
- Banque DTW de référence mains seules conservée : data/word_references_clean/ (81 clips utilisables, 13 classes).
- Rapport historique de la variante mains seules : results/clean_motion_training_20261201_192526/ (accuracy stricte 61,9 % avec le seuil de distance 24).
- Banque DTW utilisée par défaut : data/word_references_body/, reconstruite depuis les mêmes vidéos `vf/combined/mot` avec HandLandmarker et PoseLandmarker.
- Variante corps : 441 angles de forme pour chaque main, plus un vecteur de 14 caractéristiques par frame (positions des coudes et poignets relatives au centre et à la largeur des épaules). Le poids de corps par défaut est 2; le seuil de distance passe à 32, la marge reste à 8 %.
- Les repères du corps sont extraits avec `assets/mediapipe/pose_landmarker_lite.task`; leurs modèles ne sont chargés par la webcam que pour la banque pose-corps.
- Résultat d'extraction : 81 vidéos utilisables sur 82, 13 classes; visibilité moyenne des épaules valide sur 98,6 % des images échantillonnées. Rapport : results/clean_motion_training_20261202_003003/.
- Comparaison mains seules / pose-corps : results/body_feature_comparison_20261202_003034/. Sur le holdout de 21 vidéos, la configuration poids 2/seuil 32 obtient 81,0 % d'accuracy avec rejets, 81,0 % de couverture et 100 % d'accuracy parmi les prédictions acceptées. Les poids et seuils ayant été balayés sur ce holdout, ce résultat est exploratoire; il doit être confirmé sur de nouvelles personnes.
- Le dossier mot/a est absent, donc a n'est pas une classe dynamique active.
- Une video understand/60545 a ete exclue car la main est visible dans une seule des 20 images echantillonnees.
- Le reconnaisseur reste un DTW par références; aucun réseau neuronal dynamique n'a été entraîné.
- Les dossiers sources et videos propres ne sont pas modifies par l'extraction; les nouveaux fichiers sont ecrits dans la banque active.

## Avatar 3D et séquences de landmarks

- Une référence a été extraite depuis chaque classe présente dans `vf/combined/mot` (13 classes). Les clips et identifiants exacts sont consignés dans `assets/three_upper_body/motion_manifest.csv`.
- Les fichiers `assets/three_upper_body/motions/*.json` contiennent, frame par frame, 33 points de pose, 21 points de la main gauche et 21 points de la main droite. Les coordonnées sont conservées en x/y/z normalisés.
- Les modèles d'extraction autonomes sont `assets/mediapipe/hand_landmarker.task` et `assets/mediapipe/pose_landmarker_lite.task`.
- `asl_pipeline/extract_avatar_motions.py` permet de reconstruire ces séquences; le catalogue du lecteur est `assets/three_upper_body/dtw_reference_words.json`.
- Dans `assets/three_upper_body/upper_body.js`, `playKnownSignMotion()` parcourt et interpole toutes les frames, `applyRecordedHandMotion()` retargete bras et paume, puis `applyLandmarkFingerChain()` applique les directions des chaînes de landmarks aux articulations des doigts.
- Avant l'animation, chaque landmark nul ou invalide est traité séparément : interpolation linéaire entre sa dernière détection précédente et sa première détection suivante; au début/à la fin, la valeur valide la plus proche est reprise. Un landmark absent de toute la vidéo reste nul.
- Le retargeting prend x/y majoritairement depuis le poignet de la main, réduit la profondeur MediaPipe, limite la portée au squelette et applique un décalage latéral léger; l'articulation visible du poignet suit aussi le bras animé.
- L'utilisateur écrit une phrase complète puis la lance une fois avec le bouton ou Ctrl+Entrée. Chaque mot connu joue son clip; chaque mot absent du catalogue est épelé. Les apostrophes sont retirées avant le découpage, donc « I'm » devient « IM » et s'épelle I puis M.
- Cette animation est un retargeting vers un avatar procédural; elle ne reproduit pas à l'identique l'anatomie, le vêtement ou la biomécanique du signataire source.

