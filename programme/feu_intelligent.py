"""LE FEU INTELLIGENT. Simulation d'un carrefour à deux rues : feu à durée fixe ou feu qui s'adapte à la file.

Ceci est une SIMULATION : les voitures sont tirées au hasard, rien ne vient d'une vidéo.
Hypothèses, par voie : une voiture passe toutes les 2 s, 2 s perdues au démarrage,
3 s de rouge partout entre deux verts, et la caméra rate 4 % des voitures.
"""
from collections import deque

import numpy as np

PAS = .5                        # la simulation avance par demi-seconde
PASSAGE = 2.                    # une voiture passe toutes les 2 s
DEMARRAGE = 2.                  # temps perdu quand le feu passe au vert
ROUGE_PARTOUT = 3.              # sécurité : tout le monde au rouge entre deux verts
OUBLI = .04                     # la caméra rate 4 % des voitures
VERT_MIN, VERT_MAX = 6, 60      # durée du vert, en secondes


def changer_de_rue(vert, file, en_face):
    """Règle du feu intelligent. vert : secondes de vert déjà données ;
    file, en_face : voitures vues par la caméra dans la rue au vert et dans l'autre rue."""
    if not en_face or vert < VERT_MIN:          # personne n'attend en face, ou vert trop court : on reste
        return False
    return file == 0 or vert >= VERT_MAX        # plus de file, ou vert trop long : on change


class CarrefourSimule:
    """durees = (vert rue A, vert rue B) pour un feu fixe, None pour le feu adaptatif."""

    def __init__(self, durees=None, graine=0):
        self.durees, self.hasard = durees, np.random.default_rng(graine)
        self.t, self.files, self.attentes = 0., (deque(), deque()), []
        self.rue, self.debut_vert, self.prochain = 0, 0., DEMARRAGE
        self.passees = [0, 0]

    def au_vert(self, rue):
        return rue == self.rue and self.t >= self.debut_vert

    def vues(self, rue):
        """Nombre de voitures vues par la caméra : elle en oublie quelques-unes."""
        return int(self.hasard.binomial(len(self.files[rue]), 1 - OUBLI))

    def fini(self):
        vert = self.t - self.debut_vert
        if self.durees:
            return vert >= self.durees[self.rue]
        return vert >= 0 and changer_de_rue(vert, self.vues(self.rue), self.vues(1 - self.rue))

    def changer(self):
        self.rue = 1 - self.rue
        self.debut_vert = self.t + ROUGE_PARTOUT
        self.prochain = self.debut_vert + DEMARRAGE

    def avancer(self, arrivees):
        """arrivees = (nombre de voitures arrivées rue A, rue B) pendant ce pas de 0,5 s."""
        for file, n in zip(self.files, arrivees):
            file.extend([self.t] * n)
        if self.fini():
            self.changer()
        file = self.files[self.rue]
        if self.au_vert(self.rue) and self.t >= self.prochain and file:
            self.attentes.append(self.t - file.popleft())
            self.passees[self.rue] += 1
            self.prochain = self.t + PASSAGE
        self.t += PAS

    @property
    def moyenne(self):
        """Attente moyenne, voitures encore dans la file comprises."""
        toutes = self.attentes + [self.t - a for f in self.files for a in f]
        return float(np.mean(toutes)) if toutes else 0.


def arrivees(debits, duree, graine):
    """debits : fonction t -> (voitures/heure rue A, rue B). Mêmes voitures pour tous les feux."""
    h = np.random.default_rng(graine)
    return [tuple(h.poisson(np.array(debits(t)) * PAS / 3600)) for t in np.arange(0, duree, PAS)]


def simuler(durees, voitures, graine=0):
    c = CarrefourSimule(durees, graine)
    for a in voitures:
        c.avancer(a)
    return c


SCENARIOS = {"Calme": lambda t: (200, 200),
             "Une rue chargee": lambda t: (700, 200),
             "Deux rues chargees": lambda t: (600, 600),
             "Trafic qui change": lambda t: (900, 200) if t % 1200 < 600 else (200, 900)}

if __name__ == "__main__":
    print("Attente moyenne par voiture, en secondes (20 simulations d'une heure)\n")
    print(f"{'':20}{'fixe 30/30':>12}{'meilleur fixe':>16}{'intelligent':>13}")
    for nom, debits in SCENARIOS.items():
        essais = [arrivees(debits, 3600, g) for g in range(20)]
        moy = lambda d, n=20: np.mean([simuler(d, v, g).moyenne for g, v in enumerate(essais[:n])])
        # meilleur feu fixe : cherché pour CE trafic, ce qu'un vrai feu fixe ne peut pas faire à chaque instant
        choix = min(((a, b) for a in range(8, 61, 6) for b in range(8, 61, 6)), key=lambda d: moy(d, 3))
        print(f"{nom:20}{moy((30, 30)):12.1f}{moy(choix):10.1f} {choix[0]:2}/{choix[1]:<2}{moy(None):13.1f}")
