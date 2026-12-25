"""DÉMO 1 : un vrai carrefour marocain. Attente de chaque voiture, couleur du feu, rouge inutile.

Le programme principal. Pour chaque image, il enchaîne les étapes :
  1. détecter -> 2. suivre -> 4. chronométrer -> 5. lire le feu -> dessiner
(l'étape 3, compter sur une ligne, sert dans autres_demos/rond_point.py)

Les détections ont été calculées à l'avance avec YOLOX pour que la démo soit fluide ;
tout le reste est calculé en direct.
Touches : Espace = pause, R = recommencer, Q = quitter.
"""
import argparse
import csv

import cv2
import numpy as np

from affichage import BLANC, GRIS, GRIS_FONCE, ORANGE, ROUGE, VERT, jouer, texte
from commun import DONNEES, FPS, RESULTATS, lire
from etape2_suivre import SuiviSansDoublon
from etape4_chronometrer import dans
from etape5_lire_le_feu import FILE, ROND_POINT, Carrefour

VIDEO = DONNEES / "video_3_feu.mp4"
DETECTIONS = DONNEES / "detections_3.json"
POSITION_DU_FEU = (369, 203)
COULEUR = {"ROUGE": ROUGE, "VERT": (0, 210, 0), "?": GRIS_FONCE}
ORANGE_VIF = (0, 130, 255)
NOMBRE_IMAGES = 2193            # longueur de la vidéo, pour la courbe du bas


class Analyse:
    """Tout le calcul, sans le dessin."""

    def __init__(self):
        self.suivi = SuiviSansDoublon(lignes={}, absences_max=75)   # on garde une voiture cachée pendant 3 s
        self.carrefour = Carrefour()

    def maj(self, detections):
        detections = [d for d in detections if d[2] > 25 and d[3] < 300]    # tailles possibles d'une voiture
        visibles = self.suivi.maj(detections)                               # étape 2
        self.carrefour.maj({t.id: (*t.centre, *t.boite[2:]) for t in visibles})     # étapes 4 et 5
        return visibles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sortie", help="enregistrer une vidéo .mp4 au lieu d'ouvrir la fenêtre")
    options = ap.parse_args()
    analyse = None

    def vues():
        nonlocal analyse
        analyse = Analyse()
        for n, image, detections in lire(VIDEO, DETECTIONS):        # étape 1, déjà calculée
            visibles = analyse.maj(detections)
            yield dessiner(image, analyse.carrefour, visibles)

    jouer(vues, "Carrefour avec feu", 1055, 750, options.sortie)
    resultats(analyse.carrefour)


def resultats(c):
    """Phrase finale et tableau resultats/carrefour_attentes.csv."""
    bilan = c.attente.bilan()
    if bilan:
        print(f"{len(bilan)} voitures ont attendu plus d'une seconde | la plus longue {max(bilan.values()):.0f} s | "
              f"feu rouge {c.etats.count('ROUGE') / FPS:.0f} s, dont {sum(c.inutile) / FPS:.0f} s inutiles")
    if c.attente.n > 2100:          # seulement si la vidéo a été vue jusqu'au bout
        with open(RESULTATS / "carrefour_attentes.csv", "w", newline="", encoding="utf-8") as f:
            tableau = csv.writer(f)
            tableau.writerow(["debut_s", "attente_s", "deja_arretee_au_debut"])
            for i, s in sorted(bilan.items(), key=lambda x: c.attente.images[x[0]][0]):
                tableau.writerow([round(c.attente.images[i][0] / FPS, 1), round(s, 1),
                                  "oui" if c.attente.des_le_debut(i) else "non"])


# ---------- Dessin ----------
def dessiner(image, c, visibles):
    return np.vstack([dessiner_video(image, c, visibles), dessiner_tableau(c)])


def dessiner_video(image, c, visibles):
    vue, attente = image.copy(), c.attente

    # Les voitures : en rouge avec leur chrono si elles attendent, en vert si elles roulent
    for t in sorted(visibles, key=lambda t: t.centre[1]):
        x, y, l, h = map(int, t.boite)
        if t.id in c.arretes and attente.secondes(t.id) >= 1:
            cv2.rectangle(vue, (x, y), (x + l, y + h), ROUGE, 2)
            chrono = f"{'>' if attente.des_le_debut(t.id) else ''}{attente.secondes(t.id):.0f} s"
            cv2.rectangle(vue, (x, y), (x + 12 * len(chrono) + 4, y + 22), ROUGE, -1)
            texte(vue, chrono, x + 3, y + 17, .6, (255, 255, 255), 2)
        elif dans(FILE, *t.centre) or dans(ROND_POINT, *t.centre):
            cv2.rectangle(vue, (x, y), (x + l, y + h), VERT, 2)

    # Le feu
    couleur, (fx, fy) = COULEUR[c.feu], POSITION_DU_FEU
    cv2.rectangle(vue, (fx - 16, fy - 24), (fx + 16, fy + 24), couleur, 3)
    cv2.circle(vue, (fx, fy), 9, couleur, -1, cv2.LINE_AA)
    cv2.line(vue, (fx + 18, fy - 24), (fx + 60, fy - 95), couleur, 2, cv2.LINE_AA)
    cv2.rectangle(vue, (fx + 50, fy - 128), (fx + 365, fy - 95), (36, 36, 36), -1)
    texte(vue, f"FEU : {c.feu} (deduit des voitures)", fx + 58, fy - 105, .55, couleur if c.feu != "?" else GRIS, 2)

    # Le bandeau du rouge inutile
    if c.rouge_inutile:
        cv2.rectangle(vue, (330, 640), (950, 700), ORANGE_VIF, -1)
        texte(vue, f"{len(c.arretes)} voitures attendent, personne ne passe", 350, 679, .85, (255, 255, 255), 2)
    return vue


def dessiner_tableau(c):
    bas = np.full((190, 1280, 3), 36, np.uint8)
    n, attentes = len(c.arretes), [c.attente.secondes(i) for i in c.arretes]
    for i, (couleur, nom) in enumerate(((ROUGE, "ROUGE"), (VERT, "VERT"))):
        cv2.circle(bas, (60, 60 + 65 * i), 27, couleur if c.feu == nom else GRIS_FONCE, -1, cv2.LINE_AA)

    # Les trois chiffres
    chiffres = ((130, "Voitures arretees", f"{n}", ROUGE if n else VERT),
                (390, "Plus longue attente", f"{max(attentes, default=0):.0f} s", ORANGE),
                (650, "Rouge inutile (total)", f"{sum(c.inutile) / FPS:.0f} s", ORANGE_VIF))
    for x, titre, valeur, couleur in chiffres:
        texte(bas, titre, x, 40, .65)
        texte(bas, valeur, x, 115, 2., couleur, 4)

    # La courbe des voitures arrêtées, avec la couleur du feu en dessous
    x0, y0, largeur, maxi = 920, 140, 330, 12
    historique = c.attente.historique
    for i in range(0, len(historique), 5):
        x = x0 + int(i / NOMBRE_IMAGES * largeur)
        cv2.line(bas, (x, y0 + 4), (x, y0 + 12), COULEUR[c.etats[i]], 1)
    points = [(x0 + int(i / NOMBRE_IMAGES * largeur), int(y0 - v / maxi * 100)) for i, v in enumerate(historique)]
    cv2.polylines(bas, [np.int32(points)], False, BLANC, 2, cv2.LINE_AA)
    texte(bas, "voitures arretees et feu au cours du temps", x0, y0 + 34, .45, GRIS)
    texte(bas, "Rouge inutile : des voitures attendent alors que le rond-point est vide depuis 1 s", 130, 160, .5, GRIS)
    texte(bas, "detections calculees a l'avance ; suivi, chronos et feu calcules en direct", 130, 180, .45, GRIS)
    return bas


if __name__ == "__main__":
    main()
