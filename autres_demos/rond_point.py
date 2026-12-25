"""Rond-point marocain : comptage sur deux lignes (étape 3), petits taxis, motos, niveau de circulation.

  rond_point.py            détection YOLOX en direct
  rond_point.py --rapide   mêmes détections, calculées à l'avance (démo fluide)
Touches : Espace = pause, R = recommencer, Q = quitter.
"""
import argparse
import csv
import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "programme"))   # pour trouver les étapes 1 à 5

import cv2
import numpy as np

from affichage import BLANC, BLEU, GRIS, ORANGE, VERT, jouer, texte
from commun import DONNEES, FPS, RESULTATS, lire
from etape1_detecter import MOTO, YOLOX
from etape2_suivre import Suivi

VIDEO = DONNEES / "video_5.mp4"
DETECTIONS = DONNEES / "detections_5.json"
LIGNES = {"droite": ((900, 300), (900, 1010)), "gauche": ((190, 60), (190, 360))}
# Partie de la chaussée où l'on mesure la circulation
CHAUSSEE = np.int32([(250, 30), (800, 30), (680, 160), (690, 260), (900, 390), (1230, 510),
                     (1230, 730), (1090, 980), (0, 980), (0, 330)])
SEUIL_BLEU = .01                # part de pixels bleu vif à partir de laquelle on parle de petit taxi
NIVEAUX = [(12, "FLUIDE", (0, 190, 0)), (25, "DENSE", (0, 190, 255)), (101, "CHARGE", (40, 40, 230))]


def part_bleue(image, boite):
    """Part de pixels d'un bleu vif, la couleur des petits taxis de cette vidéo."""
    x, y, l, h = map(int, boite)
    zone = image[max(0, y + h // 10):y + h * 3 // 4, max(0, x + l // 8):x + l * 7 // 8]
    if not zone.size:
        return 0.
    b, g, r = np.moveaxis(cv2.GaussianBlur(zone, (3, 3), 0).astype(np.float32), 2, 0)
    return float(((b > 50) & (b - r > .55 * b) & (b - g > .27 * b)).mean())


class Trafic:
    """Occupation de la chaussée (en %), lissée sur 2 secondes, et niveau de circulation."""

    def __init__(self, taille):
        self.zone = np.zeros(taille, np.uint8)
        cv2.fillPoly(self.zone, [CHAUSSEE], 1)
        self.zone = cv2.resize(self.zone, None, fx=.25, fy=.25, interpolation=cv2.INTER_NEAREST)
        self.surface, self.recent, self.historique = int(self.zone.sum()), deque(maxlen=2 * FPS), []

    def maj(self, boites):
        m = np.zeros_like(self.zone)
        for x, y, l, h in boites:
            cv2.rectangle(m, (int(x / 4), int(y / 4)), (int((x + l) / 4), int((y + h) / 4)), 1, -1)
        self.recent.append(100 * int((m & self.zone).sum()) / self.surface)
        self.historique.append(float(np.mean(self.recent)))
        return self.historique[-1]


def niveau(occupation):
    return next((nom, couleur) for limite, nom, couleur in NIVEAUX if occupation < limite)


class Analyse:
    def __init__(self, taille=(1070, 1280)):
        self.suivi, self.trafic, self.n = Suivi(LIGNES), Trafic(taille), -1

    def maj(self, image, detections):
        self.n += 1
        # une boîte plus haute que 400 px n'est pas un véhicule dans cette vue
        visibles = self.suivi.maj([d for d in detections if d[3] < 400])
        for t in visibles:
            if image is not None and t.vues % 3 == 0:
                t.bleu.append(part_bleue(image, t.boite))
        self.occupation = self.trafic.maj([t.boite for t in visibles])
        return visibles

    def total(self, ligne):
        return sum(nom == ligne for _, nom, _ in self.suivi.passages)

    @property
    def vehicules(self):
        return list({t.id: t for _, _, t in self.suivi.passages}.values())


def est_taxi(t):
    return t.classe != MOTO and len(t.bleu) > 0 and float(np.median(t.bleu)) > SEUIL_BLEU


def dessiner(image, a, visibles, rapide):
    vue = image.copy()
    for nom, (p, q) in LIGNES.items():
        cv2.line(vue, p, q, (0, 0, 255), 4)
    for t in visibles:
        x, y, l, h = map(int, t.boite)
        taxi = est_taxi(t)
        couleur = BLEU if taxi else VERT if t.lignes else ORANGE
        cv2.polylines(vue, [np.int32(list(t.trace)[-25:])], False, couleur, 3)
        cv2.rectangle(vue, (x, y), (x + l, y + h), couleur, 3)
        nom = "TAXI" if taxi else "MOTO" if t.classe == MOTO else ""
        texte(vue, f"{nom} {t.id}".strip(), x, y - 8, .8, couleur, 2)
    vue = cv2.resize(vue, (861, 720), interpolation=cv2.INTER_AREA)
    p = np.full((720, 400, 3), 36, np.uint8)
    nom, couleur = niveau(a.occupation)
    v = a.vehicules
    texte(p, "Vehicules comptes", 20, 40, .7)
    texte(p, str(a.total("droite") + a.total("gauche")), 20, 120, 2.6, VERT, 6)
    texte(p, f"sortie droite : {a.total('droite')}", 190, 85, .6, GRIS)
    texte(p, f"sortie gauche : {a.total('gauche')}", 190, 115, .6, GRIS)
    texte(p, "Petits taxis", 20, 185, .7)
    texte(p, str(sum(map(est_taxi, v))), 260, 192, 1.3, BLEU, 3)
    texte(p, "Motos", 20, 240, .7)
    texte(p, str(sum(t.classe == MOTO for t in v)), 260, 247, 1.3, ORANGE, 3)
    texte(p, "Circulation", 20, 310, .7)
    cv2.rectangle(p, (20, 328), (380, 398), couleur, -1)
    texte(p, nom, 40, 377, 1.4, (255, 255, 255), 4)
    texte(p, f"route occupee a {a.occupation:.0f} %", 20, 432, .65)
    x0, y0, l, h, maxi = 20, 640, 360, 150, 50
    for limite, _, c in NIVEAUX[:2]:
        y = int(y0 - limite / maxi * h)
        cv2.line(p, (x0, y), (x0 + l, y), c, 1)
    pts = [(x0 + int(i / 1200 * l), int(y0 - min(o, maxi) / maxi * h)) for i, o in enumerate(a.trafic.historique)]
    cv2.polylines(p, [np.int32(pts)], False, BLANC, 2, cv2.LINE_AA)
    cv2.line(p, (x0, y0), (x0 + l, y0), GRIS, 1)
    texte(p, "occupation au cours du temps (48 s)", x0, y0 + 24, .5, GRIS)
    texte(p, "detections calculees a l'avance" if rapide else "YOLOX en direct", x0, 700, .5, GRIS)
    return np.hstack([vue, p])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapide", action="store_true")
    ap.add_argument("--sortie", help="enregistrer une vidéo .mp4 au lieu d'ouvrir la fenêtre")
    options = ap.parse_args()
    a = None

    def vues():
        nonlocal a
        a = Analyse()
        source = lire(VIDEO, DETECTIONS) if options.rapide else lire(VIDEO, detecteur=YOLOX())
        for n, image, detections in source:
            yield dessiner(image, a, a.maj(image, detections), options.rapide)

    jouer(vues, "Trafic au Maroc", 1261, 720, options.sortie)
    v = a.vehicules
    print(f"Comptes : {len(a.suivi.passages)} | petits taxis : {sum(map(est_taxi, v))} | "
          f"motos : {sum(t.classe == MOTO for t in v)}")
    if a.n > 1100:
        with open(RESULTATS / "maroc_passages.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["seconde", "sortie", "type"])
            for i, nom, t in a.suivi.passages:
                w.writerow([round(i / FPS, 1), nom, "petit taxi" if est_taxi(t) else "moto" if t.classe == MOTO else "autre"])


if __name__ == "__main__":
    main()
