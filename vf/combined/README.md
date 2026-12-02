# Sign ASL

Prototype local d’accessibilité combinant l’épellation ASL statique, un avatar 3D et une dictée vocale.

## Fonctions

- Reconnaissance webcam de lettres ASL statiques avec le modèle MLP inclus (J et Z nécessitent un mouvement et ne font pas partie du classifieur statique).
- Avatar 3D procédural qui épelle les textes A–Z. Des séquences locales de signes peuvent être rejouées lorsqu’elles sont présentes.
- Dictée microphone vers texte en continu avec Google Cloud Speech-to-Text; les résultats provisoires puis confirmés apparaissent dans le champ de phrase.
- Les résultats vocaux peuvent être lus ensuite par l’avatar.

Ce prototype reconnaît de l’épellation et quelques signes isolés lorsqu’une banque de référence locale est installée. Ce n’est pas un traducteur complet de l’ASL.

## Démarrer l’avatar et la dictée vocale

Python 3.12 est recommandé. Depuis la racine de ce dépôt, dans PowerShell :

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r .\requirements.txt
```

Google Speech-to-Text nécessite un projet Google Cloud avec l’API activée et la facturation configurée. Installe [Google Cloud CLI](https://docs.cloud.google.com/sdk/docs/install-sdk), puis authentifie-toi et sélectionne le projet dans la même fenêtre PowerShell :

```powershell
gcloud auth application-default login
$env:GOOGLE_CLOUD_PROJECT = 'ID_DU_PROJET_GOOGLE'
```

Pour parler en français au lieu de l’anglais par défaut (`en-US`) :

```powershell
$env:ASL_STT_LANGUAGE = 'fr-FR'
```

Lance l’avatar :

```powershell
python .\avatar_demo.py
```

Autorise le microphone dans Chrome ou Edge, clique sur **Dicter à la voix**, puis parle. Le texte provisoire s’affiche pendant la dictée; arrête l’écoute pour finaliser. Clique ensuite sur **Lire la phrase** pour l’épeler avec l’avatar. L’audio est transmis en direct à Google pour transcription et n’est pas enregistré par l’application.

## Webcam de reconnaissance ASL

Le code de la webcam et les modèles sont inclus. Les vidéos sources, les séquences de landmarks et les résultats d’expérience restent locaux et sont volontairement exclus du dépôt public. Pour entraîner ou lancer la reconnaissance des mots, il faut fournir les vidéos sous `mot/`, puis construire les références nécessaires :

```powershell
python .\train_clean_dynamic_model.py --archive-existing
python .\combined_webcam.py --camera 0 --writing-hand Right --mirror
```

Pour la détection des lettres seulement, le jeu de références de mots n’est pas nécessaire. Retire `--mirror` si le côté de la main affiché ne correspond pas à ton usage.

## Contenu et confidentialité

- `data/`, `mot/`, `results/` et `assets/three_upper_body/motions/*.json` ne sont pas publiés : ils contiennent des vidéos, des repères de mouvement dérivés ou des résultats liés au dataset.
- Les identifiants Application Default Credentials restent dans le profil local Google Cloud; aucun token ni fichier de credentials ne doit être ajouté au dépôt.
- L’installation de l’application ne télécharge aucun dataset.
- Les dépendances locales Three.js conservent leur licence dans `assets/signflow/vendor/three/LICENSE.txt`.

## Évaluation

Les résultats historiques sont conservés localement dans `results/` et ne sont pas joints à ce dépôt. Les chiffres du rapport sont exploratoires : le petit jeu de validation n’assure pas une séparation complète par signataire. Il faut mesurer la précision, les rejets et le FPS sur de nouvelles personnes avant de présenter un résultat webcam comme une performance générale.
