#!/usr/bin/env python3
"""Point d'entrée Day 7 pour la démo webcam d'épellation ASL.

La capture, la prédiction, la validation, les suggestions et les raccourcis sont
implémentés dans ``asl_pipeline.webcam`` afin que cette logique soit aussi testable
sans lancer l'interface graphique.
"""

import sys

from asl_pipeline.upper_body_avatar import main as text_avatar_main
from asl_pipeline.webcam import main as webcam_main


if __name__ == "__main__":
    if "--text-avatar" in sys.argv[1:]:
        arguments = [argument for argument in sys.argv[1:] if argument != "--text-avatar"]
        raise SystemExit(text_avatar_main(arguments))

    raise SystemExit(webcam_main())
