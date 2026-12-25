"""Sujet 21 - Comptage et suivi de véhicules par vision classique (OpenCV).

  1. Prétraitement  : soustraction de fond MOG2 ou KNN + morphologie
  2. Extraction     : contours -> filtrage par aire -> centroïdes
  3. Association    : suivi par distance entre centroïdes, ligne virtuelle
  4. Reconnaissance : trajectoires et compteur au franchissement de la ligne

Exemple :
  python comptage.py videos/autoroute.mp4 --scene autoroute --sortie resultats/autoroute.mp4
"""
import argparse
import csv
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class Scene:
    """Réglages propres à une caméra, en pixels de la vidéo d'origine."""
    ligne: tuple            # ((x1, y1), (x2, y2))
    roi: list               # polygone : seule cette zone est analysée
    aire_min: int           # aire minimale d'un contour (px²)
    distance_max: float     # distance maximale d'association (px)
    noyau: int = 5          # taille du noyau morphologique


SCENES = {
    "autoroute": Scene(
        ligne=((150, 400), (1240, 400)),
        roi=[(420, 180), (900, 180), (1279, 520), (1279, 719), (0, 719), (0, 600)],
        aire_min=700, distance_max=90, noyau=5),
    "route": Scene(
        ligne=((160, 18), (160, 150)),
        roi=[(0, 5), (319, 40), (319, 90), (80, 175), (0, 175)],
        aire_min=250, distance_max=50, noyau=3),
}


# ---------- 1. Prétraitement ----------
class Pretraitement:
    def __init__(self, methode="MOG2", noyau=5, historique=300, seuil=None):
        if methode == "MOG2":
            self.fond = cv2.createBackgroundSubtractorMOG2(historique, seuil or 40, True)
        elif methode == "KNN":
            self.fond = cv2.createBackgroundSubtractorKNN(historique, seuil or 600, True)
        else:
            raise ValueError(f"méthode inconnue : {methode}")
        self.ouverture = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (noyau, noyau))
        self.fermeture = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3 * noyau, 3 * noyau))

    def __call__(self, image, masque_roi):
        brut = self.fond.apply(cv2.GaussianBlur(image, (5, 5), 0))
        # OpenCV code les ombres en 127 et le mouvement en 255 : on retire les ombres
        masque = cv2.threshold(brut, 200, 255, cv2.THRESH_BINARY)[1]
        masque = cv2.bitwise_and(masque, masque_roi)
        masque = cv2.morphologyEx(masque, cv2.MORPH_OPEN, self.ouverture)
        return cv2.morphologyEx(masque, cv2.MORPH_CLOSE, self.fermeture)


# ---------- 2. Extraction de caractéristiques ----------
@dataclass
class Detection:
    centroide: tuple
    boite: tuple
    aire: float


def a_fusionner(a, b, ecart):
    """Deux boîtes alignées et presque jointives sont des morceaux du même véhicule."""
    (xa, ya, la, ha), (xb, yb, lb, hb) = a, b
    commun_x = min(xa + la, xb + lb) - max(xa, xb)      # < 0 : distance entre boîtes
    commun_y = min(ya + ha, yb + hb) - max(ya, yb)
    aligne_x, aligne_y = commun_x > .5 * min(la, lb), commun_y > .5 * min(ha, hb)
    marge = ecart * max(la, lb, ha, hb)
    return (aligne_x and commun_y > -marge) or (aligne_y and commun_x > -marge)


def extraire(masque, aire_min, ecart=.25):
    contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # pare-brise et toit ont souvent la couleur de la route : le véhicule sort en morceaux
    groupes = [c for c in contours if cv2.contourArea(c) >= aire_min / 10]
    fusion = ecart > 0
    while fusion:
        fusion = False
        for i in range(len(groupes)):
            for j in range(i + 1, len(groupes)):
                if a_fusionner(cv2.boundingRect(groupes[i]), cv2.boundingRect(groupes[j]), ecart):
                    groupes[i] = np.vstack([groupes[i], groupes.pop(j)])
                    fusion = True
                    break
            if fusion:
                break
    detections = []
    for contour in groupes:
        contour = cv2.convexHull(contour)
        m = cv2.moments(contour)
        if m["m00"] >= aire_min:
            detections.append(Detection((m["m10"] / m["m00"], m["m01"] / m["m00"]),
                                        cv2.boundingRect(contour), m["m00"]))
    return detections


# ---------- 3. Suivi par distance ----------
@dataclass
class Piste:
    id: int
    centroide: tuple
    boite: tuple
    trajectoire: deque = field(default_factory=lambda: deque(maxlen=40))
    vitesse: tuple = (0.0, 0.0)
    vues: int = 1
    absences: int = 0
    compte: bool = False

    def prediction(self):
        k = self.absences + 1
        return (self.centroide[0] + k * self.vitesse[0], self.centroide[1] + k * self.vitesse[1])


class Suivi:
    """Associe détections et pistes en minimisant la somme des distances
    entre position prédite et centroïde détecté (algorithme hongrois)."""

    def __init__(self, distance_max, absences_max=8):
        self.distance_max, self.absences_max = distance_max, absences_max
        self.pistes, self.suivant = [], 1

    def maj(self, detections):
        paires = []
        if self.pistes and detections:
            p = np.array([t.prediction() for t in self.pistes])
            d = np.array([x.centroide for x in detections])
            distances = np.linalg.norm(p[:, None] - d[None], axis=2)
            # coût élevé au-delà du seuil : une association impossible n'évince pas une bonne
            cout = np.where(distances <= self.distance_max, distances, 1e6)
            paires = [(i, j) for i, j in zip(*linear_sum_assignment(cout)) if cout[i, j] < 1e6]

        for i, j in paires:
            t, x = self.pistes[i], detections[j]
            k = t.absences + 1
            v = tuple((n - a) / k for n, a in zip(x.centroide, t.centroide))
            t.vitesse = v if t.vues == 1 else tuple(.6 * a + .4 * b for a, b in zip(t.vitesse, v))
            t.centroide, t.boite, t.absences = x.centroide, x.boite, 0
            t.vues += 1
            t.trajectoire.append(x.centroide)

        apparies_p, apparies_d = {i for i, _ in paires}, {j for _, j in paires}
        for i, t in enumerate(self.pistes):
            if i not in apparies_p:
                t.absences += 1
        self.pistes = [t for t in self.pistes if t.absences <= self.absences_max]
        for j, x in enumerate(detections):
            if j not in apparies_d:
                t = Piste(self.suivant, x.centroide, x.boite)
                t.trajectoire.append(x.centroide)
                self.pistes.append(t)
                self.suivant += 1
        return self.pistes


# ---------- 4. Franchissement et comptage ----------
def cote(p, ligne):
    (x1, y1), (x2, y2) = ligne
    return (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1)


def franchit(a, b, ligne):
    """Sens (+1 / -1) si le segment a->b coupe la ligne virtuelle, sinon 0."""
    ca, cb = cote(a, ligne), cote(b, ligne)
    if (ca < 0) == (cb < 0):
        return 0
    if (cote(ligne[0], (a, b)) < 0) == (cote(ligne[1], (a, b)) < 0):
        return 0            # coupe le prolongement de la ligne, pas la ligne
    return 1 if cb >= 0 else -1


class Compteur:
    def __init__(self, ligne, vues_min=4):
        self.ligne, self.vues_min = ligne, vues_min
        self.evenements = []
        self.total = {1: 0, -1: 0}

    def maj(self, pistes, n):
        for t in pistes:
            # "véhicule reconnu" : piste vue au moins vues_min fois, comptée une seule fois
            if t.compte or t.absences or t.vues < self.vues_min:
                continue
            pts = list(t.trajectoire)
            for a, b in zip(pts, pts[1:]):
                sens = franchit(a, b, self.ligne)
                if sens:
                    t.compte = True
                    self.total[sens] += 1
                    self.evenements.append(dict(image=n, id=t.id, x=round(b[0]), y=round(b[1]), sens=sens))
                    break


# ---------- Affichage et boucle principale ----------
def dessiner(image, pistes, compteur, vues_min):
    e = max(1, image.shape[1] // 640)
    flash = compteur.evenements and compteur.evenements[-1]["image"] >= compteur.n - 4
    cv2.line(image, *compteur.ligne, (0, 255, 0) if flash else (0, 0, 255), 2 * e)
    for t in pistes:
        if t.vues < vues_min or t.absences:
            continue
        couleur = (0, 200, 0) if t.compte else (0, 200, 255)
        x, y, l, h = t.boite
        cv2.rectangle(image, (x, y), (x + l, y + h), couleur, e)
        cv2.polylines(image, [np.int32(t.trajectoire)], False, (255, 120, 0), e)
        cv2.circle(image, tuple(map(int, t.centroide)), 2 * e, (0, 0, 255), -1)
        cv2.putText(image, f"#{t.id}", (x, max(10, y - 4)), 0, .35 * e, couleur, e)
    texte = f"Vehicules : {sum(compteur.total.values())}"
    cv2.rectangle(image, (0, 0), (135 * e, 22 * e), (0, 0, 0), -1)
    cv2.putText(image, texte, (5 * e, 15 * e), 0, .45 * e, (255, 255, 255), e)


def traiter(video, scene, methode="MOG2", seuil=None, historique=300, vues_min=4,
            ecart=.25, sortie=None, observateur=None):
    """Traite une vidéo et renvoie la liste des franchissements."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)
    l, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    roi = np.zeros((h, l), np.uint8)
    cv2.fillPoly(roi, [np.int32(scene.roi)], 255)
    pre = Pretraitement(methode, scene.noyau, historique, seuil)
    suivi, compteur = Suivi(scene.distance_max), Compteur(scene.ligne, vues_min)
    film = cv2.VideoWriter(str(sortie), cv2.VideoWriter_fourcc(*"mp4v"),
                           cap.get(cv2.CAP_PROP_FPS), (l, h)) if sortie else None
    n = 0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        masque = pre(image, roi)
        detections = extraire(masque, scene.aire_min, ecart)
        pistes = suivi.maj(detections)
        compteur.n = n
        compteur.maj(pistes, n)
        if film or observateur:
            annotee = image.copy()
            dessiner(annotee, pistes, compteur, vues_min)
            if film:
                film.write(annotee)
            if observateur:
                observateur(n, image, masque, detections, annotee)
        n += 1
    cap.release()
    if film:
        film.release()
    return compteur.evenements


def evaluer(evenements, reference, tolerance_images=20, tolerance_px=80, axe="x"):
    """Compare les franchissements à la référence manuelle, un pour un."""
    if not evenements or not reference:
        return dict(comptes=len(evenements), reference=len(reference), vrais=0,
                    faux=len(evenements), manques=len(reference), precision=0.0, rappel=0.0)
    dt = np.abs(np.subtract.outer([e["image"] for e in evenements], [r[0] for r in reference]))
    dx = np.abs(np.subtract.outer([e[axe] for e in evenements], [r[1] for r in reference]))
    cout = np.where((dt <= tolerance_images) & (dx <= tolerance_px), dt + dx / 10, 1e6)
    vrais = int((cout[linear_sum_assignment(cout)] < 1e6).sum())
    return dict(comptes=len(evenements), reference=len(reference), vrais=vrais,
                faux=len(evenements) - vrais, manques=len(reference) - vrais,
                precision=vrais / len(evenements), rappel=vrais / len(reference))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Comptage de véhicules")
    ap.add_argument("video")
    ap.add_argument("--scene", choices=SCENES, default="autoroute")
    ap.add_argument("--methode", choices=["MOG2", "KNN"], default="MOG2")
    ap.add_argument("--sortie", help="vidéo annotée (.mp4)")
    ap.add_argument("--csv", help="liste des franchissements")
    a = ap.parse_args()
    ev = traiter(a.video, SCENES[a.scene], a.methode, sortie=a.sortie)
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, ["image", "id", "x", "y", "sens"])
            w.writeheader()
            w.writerows(ev)
    print(f"{len(ev)} véhicules comptés")
