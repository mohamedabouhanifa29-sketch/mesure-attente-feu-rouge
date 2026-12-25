"""ÉTAPE 4 : CHRONOMÉTRER. Mesurer le temps d'attente de chaque voiture arrêtée.

Idée : on compare la position d'une voiture à celle qu'elle avait une demi-seconde avant.
Si elle n'a presque pas bougé, elle est arrêtée et son chrono avance.
"""
from collections import defaultdict

import cv2
import numpy as np

from commun import FPS

RECUL = 12                      # 12 images = une demi-seconde environ
SEUIL_ARRET = .25               # arrêtée = moins d'un quart de sa longueur par seconde
REPRISE = .4                    # distance maximale pour reprendre un chrono, en largeurs de voiture


def dans(zone, x, y):
    """Le point est-il à l'intérieur de la zone (polygone) ?"""
    return cv2.pointPolygonTest(zone, (float(x), float(y)), False) >= 0


class Attente:
    """zone : partie de la route où l'on mesure l'attente."""

    def __init__(self, zone):
        self.zone = zone
        self.positions = defaultdict(dict)      # {voiture: {image: (x, y)}}
        self.images = defaultdict(list)         # {voiture: [images où elle est arrêtée]}
        self.n, self.historique = -1, []        # historique : nombre de voitures arrêtées à chaque image

    def maj(self, vehicules):
        """vehicules : {numéro: (x centre, y centre, largeur, hauteur)}. Renvoie les voitures arrêtées."""
        self.n += 1
        arretes = []
        for i, (x, y, l, h) in vehicules.items():
            self.positions[i][self.n] = (x, y)
            avant = self.positions[i].get(self.n - RECUL)
            if avant and dans(self.zone, x, y):
                deplacement = np.hypot(x - avant[0], y - avant[1])
                vitesse = deplacement / max(l, h) * FPS / RECUL     # en longueurs de voiture par seconde
                if vitesse < SEUIL_ARRET:
                    self.images[i].append(self.n)
                    arretes.append(i)
        self.historique.append(len(arretes))
        return arretes

    def secondes(self, i):
        """Le chrono : nombre d'images à l'arrêt, divisé par 25."""
        return len(self.images[i]) / FPS

    def des_le_debut(self, i):
        """Déjà arrêtée au début de la vidéo : la vraie attente est plus longue (signe > à l'écran)."""
        return bool(self.images[i]) and self.images[i][0] < FPS

    def bilan(self):
        """{voiture: secondes}, pour les attentes de plus d'une seconde."""
        return {i: self.secondes(i) for i in self.images if self.secondes(i) > 1}


class AttenteStable(Attente):
    """Au carrefour, les voitures sont petites et se cachent entre elles. Une voiture arrêtée le
    reste donc, même perdue de vue un instant, tant qu'elle n'a pas avancé d'une demi-longueur.

    ancres : {voiture: position où elle s'est arrêtée}"""

    def __init__(self, zone):
        super().__init__(zone)
        self.ancres = {}

    def maj(self, vehicules):
        nouveaux = super().maj(vehicules)
        for i, (x, y, l, h) in vehicules.items():
            if i in self.ancres:
                ax, ay = self.ancres[i]
                if np.hypot(x - ax, y - ay) > .5 * max(l, h) or abs(x - ax) > .5 * l:
                    del self.ancres[i]          # elle est repartie
                    if abs(x - ax) > 2 * abs(y - ay):
                        del self.images[i]      # glisser de côté est impossible : c'est la voisine
                else:                           # toujours là : le temps où elle était cachée compte aussi
                    self.images[i].extend(range(self.images[i][-1] + 1, self.n + 1))
            elif i in nouveaux:
                self.ancres[i] = (x, y)         # elle vient de s'arrêter
                self.reprendre(i, vehicules)
        arretes = [i for i in vehicules if i in self.ancres]
        self.historique[-1] = len(arretes)
        return arretes

    def reprendre(self, i, vehicules):
        """Même place qu'une voiture arrêtée perdue de vue depuis moins de 5 s : c'est la même."""
        (x, y), largeur = self.ancres[i], vehicules[i][2]
        for j, (ax, ay) in list(self.ancres.items()):
            perdue = j != i and j not in vehicules and self.n - self.images[j][-1] < 5 * FPS
            if perdue and np.hypot(x - ax, y - ay) < REPRISE * largeur:
                self.images[i] = list(range(self.images[j][0], self.n + 1))
                self.positions[i] = {**self.positions[j], **self.positions[i]}
                del self.images[j], self.ancres[j]
                return
