"""Dessin à l'écran : couleurs, textes et fenêtre. Rien à calculer ici."""
import time

import cv2

from commun import FPS

# Couleurs OpenCV : (bleu, vert, rouge)
BLANC, GRIS, GRIS_FONCE = (240, 240, 240), (150, 150, 150), (90, 90, 90)
BLEU, VERT, ORANGE, ROUGE = (255, 140, 30), (0, 200, 0), (0, 165, 255), (50, 50, 235)


def texte(image, t, x, y, taille=.6, couleur=BLANC, gras=1):
    cv2.putText(image, t, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, taille, couleur, gras, cv2.LINE_AA)


class Fenetre:
    """Touches : Espace = pause, R = recommencer, Q ou Echap = quitter."""

    def __init__(self, titre, largeur, hauteur):
        self.titre, self.debut, self.action = titre, time.perf_counter(), None
        cv2.namedWindow(titre, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(titre, largeur, hauteur)

    def ouverte(self):
        return cv2.getWindowProperty(self.titre, cv2.WND_PROP_VISIBLE) >= 1

    def montrer(self, n, vue):
        """Affiche l'image n au bon moment, pour garder la vitesse normale de la vidéo."""
        cv2.imshow(self.titre, vue)
        self.touche(cv2.waitKey(max(1, int((self.debut + n / FPS - time.perf_counter()) * 1000))) & 0xFF)

    def touche(self, c):
        if c in (ord("q"), 27) or not self.ouverte():
            self.action = "quitter"
        elif c == ord("r"):
            self.action = "recommencer"
        elif c == ord(" "):
            t = time.perf_counter()
            while self.ouverte():
                c = cv2.waitKey(50) & 0xFF
                if c in (ord("q"), 27, ord("r")):
                    return self.touche(c)
                if c == ord(" "):
                    break
            self.debut += time.perf_counter() - t


def jouer(vues, titre, largeur, hauteur, sortie=None):
    """Montre une suite d'images dans une fenêtre, ou l'enregistre dans le fichier `sortie`.
    `vues` est une fonction qui repart du début à chaque appel (touche R)."""
    if sortie:
        film = None
        for vue in vues():
            if film is None:
                film = cv2.VideoWriter(sortie, cv2.VideoWriter_fourcc(*"mp4v"), FPS, vue.shape[1::-1])
            film.write(vue)
        film.release()
        return
    while True:
        fenetre = Fenetre(titre, largeur, hauteur)
        for n, vue in enumerate(vues()):
            fenetre.montrer(n, vue)
            if fenetre.action:
                break
        while not fenetre.action:               # fin : la dernière image reste affichée
            fenetre.touche(cv2.waitKey(100) & 0xFF)
        if fenetre.action == "quitter":
            break
    cv2.destroyAllWindows()
