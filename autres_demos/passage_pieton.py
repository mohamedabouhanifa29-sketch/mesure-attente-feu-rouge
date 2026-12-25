"""Temps d'attente des voitures arrêtées devant un passage piéton, sur une vidéo marocaine.

  passage_pieton.py            détections calculées à l'avance (démo fluide)
  passage_pieton.py --direct   détection YOLOX en direct
Touches : Espace = pause, R = recommencer, Q = quitter.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "programme"))   # pour trouver les étapes 1 à 5

import cv2
import numpy as np

from affichage import GRIS, ORANGE, ROUGE, VERT, jouer, texte
from commun import DONNEES, FPS, RESULTATS, lire
from etape1_detecter import YOLOX
from etape2_suivre import SuiviSansDoublon
from etape4_chronometrer import Attente

VIDEO = DONNEES / "video_6_feu.mp4"
DETECTIONS = DONNEES / "detections_6.json"
# Chaussée du sens de circulation qui vient vers la caméra
ZONE = np.float32([(40, 362), (560, 505), (1000, 630), (1280, 700), (1280, 1069), (700, 1069), (370, 900), (40, 745)])


class Analyse:
    def __init__(self):
        self.suivi, self.attente = SuiviSansDoublon({}, absences_max=75), Attente(ZONE)

    def maj(self, detections):
        visibles = self.suivi.maj([d for d in detections if d[2] > 60 and d[3] < 400])
        self.arretes = self.attente.maj({t.id: (*t.centre, *t.boite[2:]) for t in visibles})
        return visibles


def dessiner(image, a, visibles, direct):
    vue, w = image.copy(), a.attente
    cv2.polylines(vue, [np.int32(ZONE)], True, (200, 200, 200), 2, cv2.LINE_AA)
    for t in sorted(visibles, key=lambda t: t.id in a.arretes):
        x, y, l, h = map(int, t.boite)
        if t.id in a.arretes:
            cv2.rectangle(vue, (x, y), (x + l, y + h), ROUGE, 3)
            nom = f"{'>' if w.des_le_debut(t.id) else ''}{w.secondes(t.id):.0f} s"
            cx, cy = int(t.centre[0]) - 13 * len(nom), int(t.centre[1])
            cv2.rectangle(vue, (cx - 6, cy - 34), (cx + 26 * len(nom) + 2, cy + 10), ROUGE, -1)
            texte(vue, nom, cx, cy, 1.2, (255, 255, 255), 3)
        else:
            cv2.rectangle(vue, (x, y), (x + l, y + h), VERT, 2)
    vue = cv2.resize(vue, (861, 720), interpolation=cv2.INTER_AREA)
    p = np.full((720, 400, 3), 36, np.uint8)
    n, attentes = len(a.arretes), [w.secondes(i) for i in a.arretes]
    texte(p, "MESURE SUR LA VIDEO", 20, 34, .6, GRIS)
    texte(p, "Voitures a l'arret", 20, 72, .7)
    texte(p, str(n), 20, 150, 2.4, ROUGE if n else VERT, 6)
    texte(p, "Attente la plus longue en ce moment", 20, 200, .6)
    texte(p, f"{max(attentes, default=0):.0f} s", 20, 250, 1.4, ORANGE, 3)
    texte(p, "Attente moyenne en ce moment", 20, 295, .6)
    texte(p, f"{np.mean(attentes) if n else 0:.0f} s", 20, 345, 1.4, ORANGE, 3)
    x0, y0, l, h, maxi = 20, 500, 360, 110, 10
    pts = [(x0 + int(i / 1523 * l), int(y0 - v / maxi * h)) for i, v in enumerate(w.historique)]
    cv2.polylines(p, [np.int32(pts)], False, ROUGE, 2, cv2.LINE_AA)
    cv2.line(p, (x0, y0), (x0 + l, y0), GRIS, 1)
    texte(p, "voitures a l'arret au cours du temps (61 s)", x0, y0 + 24, .5, GRIS)
    cv2.line(p, (0, 550), (400, 550), GRIS, 1)
    texte(p, "CE QU'UN FEU INTELLIGENT FERAIT", 20, 578, .6, GRIS)
    cv2.circle(p, (48, 625), 24, VERT if n else (90, 90, 90), -1, cv2.LINE_AA)
    texte(p, "demander le vert" if n else "rien a demander", 88, 633, .8, gras=2)
    texte(p, "(proposition, voir la demo 2)", 88, 660, .5, GRIS)
    texte(p, "YOLOX en direct" if direct else "detections calculees a l'avance", x0, 704, .5, GRIS)
    return np.hstack([vue, p])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--direct", action="store_true")
    ap.add_argument("--sortie", help="enregistrer une vidéo .mp4 au lieu d'ouvrir la fenêtre")
    options = ap.parse_args()
    a = None

    def vues():
        nonlocal a
        a = Analyse()
        source = lire(VIDEO, detecteur=YOLOX()) if options.direct else lire(VIDEO, DETECTIONS)
        for n, image, detections in source:
            yield dessiner(image, a, a.maj(detections), options.direct)

    jouer(vues, "Temps d'attente", 1261, 720, options.sortie)
    w, bilan = a.attente, a.attente.bilan()
    if bilan:
        print(f"{len(bilan)} voitures ont attendu plus d'une seconde | attente moyenne "
              f"{np.mean(list(bilan.values())):.0f} s | la plus longue {max(bilan.values()):.0f} s")
    if w.n > 1500:
        with open(RESULTATS / "attentes.csv", "w", newline="", encoding="utf-8") as f:
            e = csv.writer(f)
            e.writerow(["debut_s", "attente_s", "deja_arretee_au_debut"])
            for i, s in sorted(bilan.items(), key=lambda x: w.images[x[0]][0]):
                e.writerow([round(w.images[i][0] / FPS, 1), round(s, 1), "oui" if w.des_le_debut(i) else "non"])


if __name__ == "__main__":
    main()
