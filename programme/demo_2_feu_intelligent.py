"""DÉMO 2 : SIMULATION. Le même trafic devant un feu à durée fixe et devant un feu intelligent.

10 minutes de trafic montrées en 60 secondes. La règle du feu est dans feu_intelligent.py.
Touches : Espace = pause, R = recommencer, Q ou Echap = quitter.
"""
import argparse
from collections import deque

import cv2
import numpy as np

from affichage import GRIS, ORANGE, ROUGE, VERT, jouer, texte
from commun import FPS
from feu_intelligent import PAS, CarrefourSimule, arrivees

DUREE, ACCELERATION = 600, 10   # 600 secondes de trafic, montrées 10 fois plus vite
FIXE = (30, 30)                 # feu fixe : 30 s de vert pour chaque rue
L, H, BORD = 630, 560, 60               # un carrefour ; BORD = demi-largeur de la route
CX, CY = 400, 330
COULEURS = [(200, 200, 200), (60, 60, 60), (190, 120, 40), (60, 60, 170), (230, 230, 230)]


def debits(t):
    """La rue A est chargée pendant 5 minutes, puis c'est la rue B."""
    return (900, 200) if t < DUREE / 2 else (200, 900)


class Dessin:
    """Un carrefour animé. Les voitures avancent vers leur place dans la file."""

    def __init__(self, titre, durees, voitures):
        self.titre, self.c, self.voitures = titre, CarrefourSimule(durees), voitures
        self.files, self.parties, self.vues = (deque(), deque()), [], [0, 0]
        self.pas, self.numero = 0, 0

    def avancer(self, t, dt):
        while self.pas < len(self.voitures) and self.pas * PAS <= t:
            avant = list(self.c.passees)
            for rue, n in enumerate(self.voitures[self.pas]):
                for _ in range(n):
                    self.numero += 1
                    self.files[rue].append([460., COULEURS[self.numero % len(COULEURS)]])
            self.c.avancer(self.voitures[self.pas])
            for rue in (0, 1):
                for _ in range(self.c.passees[rue] - avant[rue]):
                    self.parties.append([rue, *self.files[rue].popleft()])
            self.pas += 1
        for file in self.files:
            for place, v in enumerate(file):      # distance à la ligne d'arrêt, en pixels
                v[0] = max(place * 32., v[0] - 150 * dt)
        for v in self.parties:
            v[1] -= 150 * dt
        self.parties = [v for v in self.parties if v[1] > -500]

    def image(self):
        im = np.full((H, L, 3), (70, 95, 70), np.uint8)
        cv2.rectangle(im, (0, CY - BORD // 2), (L, CY + BORD // 2), (75, 75, 75), -1)
        cv2.rectangle(im, (CX - BORD // 2, 0), (CX + BORD // 2, H), (75, 75, 75), -1)
        for rue, file in enumerate(self.files):
            for d, couleur in file:
                self.voiture(im, rue, d, couleur)
        for rue, d, couleur in self.parties:
            self.voiture(im, rue, d, couleur)
        for rue, (x, y) in enumerate(((CX - 48, CY + 50), (CX + 52, CY - 48))):
            cv2.circle(im, (x, y), 15, (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(im, (x, y), 12, (0, 220, 0) if self.c.au_vert(rue) else ROUGE, -1, cv2.LINE_AA)
        cv2.rectangle(im, (0, 0), (L, 62), (36, 36, 36), -1)
        texte(im, self.titre, 15, 40, .9, gras=2)
        for rue, (x, y) in enumerate(((15, CY + 62), (110, 100))):
            texte(im, f"rue {'AB'[rue]} : {len(self.files[rue])} en attente", x, y, .65, gras=2)
        return im

    @staticmethod
    def voiture(im, rue, d, couleur):
        if rue == 0:
            x, y, l, h = CX - BORD // 2 - 32 - d, CY - 9, 26, 18
        else:
            x, y, l, h = CX - 9, CY - BORD // 2 - 32 - d, 18, 26
        cv2.rectangle(im, (int(x), int(y)), (int(x + l), int(y + h)), couleur, -1, cv2.LINE_AA)


def composer(fixe, malin, t):
    bas = np.full((160, 2 * L + 1, 3), 36, np.uint8)
    for x, d, couleur in ((0, fixe, ORANGE), (L + 1, malin, VERT)):
        texte(bas, "attente moyenne", x + 15, 35, .65)
        texte(bas, f"{d.c.moyenne:.0f} s", x + 15, 100, 1.9, couleur, 4)
        texte(bas, f"voitures passees : {sum(d.c.passees)}", x + 300, 60, .65)
        texte(bas, f"encore en attente : {sum(map(len, d.c.files))}", x + 300, 92, .65)
    qui = "rue A chargee" if t < DUREE / 2 else "rue B chargee"
    texte(bas, f"SIMULATION, pas une mesure   |   minute {int(t // 60)}:{int(t % 60):02}, vitesse x{ACCELERATION}   |   {qui}"
               "   |   memes voitures des deux cotes", 15, 142, .55, GRIS)
    trait = np.full((H, 1, 3), 255, np.uint8)
    return np.vstack([np.hstack([fixe.image(), trait, malin.image()]), bas])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sortie", help="enregistrer une vidéo .mp4 au lieu d'ouvrir la fenêtre")
    options = ap.parse_args()
    fixe = malin = None

    def vues():
        nonlocal fixe, malin
        voitures = arrivees(debits, DUREE, graine=0)                # les mêmes voitures pour les deux feux
        fixe = Dessin(f"Feu fixe ({FIXE[0]} s / {FIXE[1]} s)", FIXE, voitures)
        malin = Dessin("Feu intelligent (camera)", None, voitures)
        dt = ACCELERATION / FPS
        for n in range(int(DUREE / dt)):
            fixe.avancer(n * dt, dt)
            malin.avancer(n * dt, dt)
            yield composer(fixe, malin, n * dt)

    jouer(vues, "Feu fixe et feu intelligent", 1261, 720, options.sortie)
    print(f"SIMULATION. Attente moyenne : feu fixe {fixe.c.moyenne:.0f} s, feu intelligent {malin.c.moyenne:.0f} s")


if __name__ == "__main__":
    main()
