"""Démo en direct : fenêtre avec la vidéo annotée et le masque de mouvement.

Touches : Espace = pause, M = masque affiché/caché, R = recommencer, Q ou Echap = quitter.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

from comptage import SCENES, traiter

DOSSIER = Path(__file__).resolve().parent
TITRE = "Comptage de vehicules"


class Arret(Exception):
    pass


class Recommencer(Exception):
    pass


class Afficheur:
    def __init__(self, fps):
        self.periode, self.masque_visible, self.debut = 1 / fps, True, time.perf_counter()

    def __call__(self, n, image, masque, detections, annotee):
        if self.masque_visible:
            h, l = annotee.shape[:2]
            vignette = cv2.cvtColor(cv2.resize(masque, (l // 4, h // 4)), cv2.COLOR_GRAY2BGR)
            annotee[8:8 + h // 4, l - l // 4 - 8:l - 8] = vignette
            cv2.rectangle(annotee, (l - l // 4 - 8, 8), (l - 8, 8 + h // 4), (255, 255, 255), 1)
        cv2.imshow(TITRE, annotee)
        retard = self.debut + n * self.periode - time.perf_counter()
        self.touche(cv2.waitKey(max(1, int(retard * 1000))))

    def touche(self, code):
        code &= 0xFF
        if code in (ord("q"), 27) or cv2.getWindowProperty(TITRE, cv2.WND_PROP_VISIBLE) < 1:
            raise Arret
        if code == ord("m"):
            self.masque_visible = not self.masque_visible
        if code == ord("r"):
            raise Recommencer
        if code == ord(" "):
            t = time.perf_counter()
            while True:
                suite = cv2.waitKey(50) & 0xFF
                if suite == ord(" "):
                    break
                if suite in (ord("q"), 27) or cv2.getWindowProperty(TITRE, cv2.WND_PROP_VISIBLE) < 1:
                    raise Arret
            self.debut += time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", choices=SCENES, default="autoroute")
    ap.add_argument("--methode", choices=["MOG2", "KNN"], default="MOG2")
    a = ap.parse_args()
    video = DOSSIER / "videos" / {"autoroute": "autoroute.mp4", "route": "route.avi"}[a.scene]
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()
    cv2.namedWindow(TITRE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(TITRE, 1120, 630)
    while True:
        try:
            evenements = traiter(video, SCENES[a.scene], a.methode, observateur=Afficheur(fps))
        except Recommencer:
            continue
        except Arret:
            break
        print(f"Total : {len(evenements)} vehicules comptes")
        # la dernière image reste affichée jusqu'à une touche
        code = 255
        while code == 255 and cv2.getWindowProperty(TITRE, cv2.WND_PROP_VISIBLE) >= 1:
            code = cv2.waitKey(100) & 0xFF
        if code != ord("r"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
