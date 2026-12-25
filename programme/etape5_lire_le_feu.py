"""ÉTAPE 5 : LIRE LE FEU. Déduire sa couleur et repérer le rouge inutile.

La caméra voit le feu de dos : sa lumière n'est pas visible. On la DÉDUIT des voitures :
  - première rangée arrêtée                     -> ROUGE
  - une voiture entre dans le rond-point        -> VERT
  - aucune information depuis 4 secondes        -> ?
Rouge inutile : le feu est rouge et le rond-point est vide depuis 1 seconde.
"""
import numpy as np

from commun import FPS
from etape4_chronometrer import AttenteStable, dans

# Zones dessinées sur l'image, en pixels
FILE = np.float32([(225, 60), (270, 60), (480, 230), (650, 440), (95, 545), (235, 400), (245, 250)])
ROND_POINT = np.float32([(95, 545), (650, 440), (1280, 470), (1280, 570), (960, 572), (740, 610),
                         (460, 720), (0, 720), (0, 590)])
PREMIERE_RANGEE = 300           # y plus grand que 300 : la voiture est juste devant le feu
VIDE = FPS                      # 25 images = 1 seconde


class Carrefour:
    def __init__(self):
        self.attente = AttenteStable(FILE)
        self.feu, self.depuis = "?", 0          # couleur, et nombre d'images depuis la dernière information
        self.vide = 0                           # nombre d'images de suite avec le rond-point vide
        self.etats, self.inutile = [], []       # couleur et rouge inutile, à chaque image

    def vient_du_feu(self, i):
        """La voiture a été vue plus tôt près du feu : ce n'est pas une voiture du rond-point."""
        return any(y < PREMIERE_RANGEE + 60 and dans(FILE, x, y) for x, y in self.attente.positions[i].values())

    def une_voiture_part(self, vehicules, avant):
        """Une voiture était dans la file à l'image d'avant et elle est maintenant dans le rond-point."""
        return any(avant[i] and dans(FILE, *avant[i]) and dans(ROND_POINT, x, y) and self.vient_du_feu(i)
                   for i, (x, y, _, _) in vehicules.items())

    def premiere_rangee_arretee(self, vehicules):
        return any(vehicules[i][1] > PREMIERE_RANGEE for i in self.arretes)

    def maj(self, vehicules):
        """vehicules : {numéro: (x centre, y centre, largeur, hauteur)}"""
        avant = {i: self.attente.positions[i].get(self.attente.n) for i in vehicules}
        self.arretes = self.attente.maj(vehicules)          # étape 4

        # La couleur du feu
        self.depuis += 1
        if self.une_voiture_part(vehicules, avant):
            self.feu, self.depuis = "VERT", 0
        elif self.premiere_rangee_arretee(vehicules):
            if self.feu != "VERT" or self.depuis > 2 * FPS:     # après un vert, on attend 2 s pour être sûr
                self.feu, self.depuis = "ROUGE", 0
        elif self.depuis > 4 * FPS:
            self.feu = "?"
        self.etats.append(self.feu)

        # Le rouge inutile
        voitures_en_face = sum(dans(ROND_POINT, x, y) for x, y, _, _ in vehicules.values())
        self.vide = 0 if voitures_en_face else self.vide + 1
        self.rouge_inutile = self.feu == "ROUGE" and self.vide >= VIDE
        self.inutile.append(self.rouge_inutile)
