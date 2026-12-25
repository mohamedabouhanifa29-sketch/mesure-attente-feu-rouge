"""Ce que tous les programmes partagent : les dossiers, le nombre d'images par seconde, la lecture des vidéos."""
import json
from pathlib import Path

import cv2

RACINE = Path(__file__).resolve().parents[1]
DONNEES = RACINE / "donnees"
RESULTATS = RACINE / "resultats"
FPS = 25                        # les vidéos ont 25 images par seconde


def lire(video, detections=None, detecteur=None):
    """Donne, image par image : son numéro, l'image, et les véhicules détectés.

    detections : fichier .json calculé à l'avance (démo fluide)
    detecteur  : ou bien le réseau YOLOX, qui calcule en direct (plus lent)
    """
    film = cv2.VideoCapture(str(video))
    if not film.isOpened():
        raise FileNotFoundError(video)
    prevu = json.loads(detections.read_text()) if detections else None
    n = 0
    while True:
        ok, image = film.read()
        if not ok:              # fin de la vidéo
            return
        yield n, image, prevu[n] if prevu else detecteur(image)
        n += 1
