"""ÉTAPE 1 : DÉTECTER. Trouver chaque véhicule dans une image.

Le sujet propose la soustraction de fond (MOG2 ou KNN) : voir autoroute_mog2/comptage.py.
Elle marche sur autoroute, mais pas ici : à un feu, les voitures sont arrêtées et collées.
On utilise donc YOLOX, un réseau de neurones déjà entraîné à reconnaître les véhicules.

Entrée : une image.   Sortie : une liste de (x, y, largeur, hauteur, classe, score).
"""
import cv2
import numpy as np

from commun import DONNEES

CLASSES = [2, 3, 5, 7]          # numéros des classes dans la base COCO : voiture, moto, bus, camion
MOTO = 3


class YOLOX:
    def __init__(self, taille=416, modele="yolox_tiny.onnx"):
        self.taille = taille
        self.reseau = cv2.dnn.readNet(str(DONNEES / modele))
        # Le réseau répond sur trois grilles (cases de 8, 16 et 32 pixels).
        # On prépare la position de chaque case pour retrouver les pixels de l'image.
        cases, pas = [], []
        for p in (8, 16, 32):
            n = taille // p
            yy, xx = np.mgrid[:n, :n]
            cases.append(np.stack([xx, yy], -1).reshape(-1, 2))
            pas.append(np.full((n * n, 1), p))
        self.cases, self.pas = np.concatenate(cases), np.concatenate(pas)

    def __call__(self, image):
        # 1. Réduire l'image à la taille du réseau, sans la déformer (le reste est gris)
        t = self.taille
        r = min(t / image.shape[0], t / image.shape[1])
        petite = cv2.resize(image, None, fx=r, fy=r)
        entree = np.full((t, t, 3), 114, np.uint8)
        entree[:petite.shape[0], :petite.shape[1]] = petite

        # 2. Faire passer l'image dans le réseau
        self.reseau.setInput(cv2.dnn.blobFromImage(entree))
        s = self.reseau.forward()[0]

        # 3. Garder seulement les véhicules dont le score dépasse 0,1
        scores = s[:, 4:5] * s[:, [5 + c for c in CLASSES]]
        garde = scores.max(1) > .1
        s, scores, confiance = s[garde], scores[garde], scores[garde].max(1)
        if not len(s):
            return []

        # 4. Convertir les cases en rectangles, en pixels de l'image d'origine
        dimensions = np.exp(s[:, 2:4]) * self.pas[garde] / r
        coins = (s[:, :2] + self.cases[garde]) * self.pas[garde] / r - dimensions / 2
        boites = np.hstack([coins, dimensions])

        # 5. Une voiture peut avoir plusieurs rectangles : NMS garde le meilleur
        gardees = np.array(cv2.dnn.NMSBoxes(boites.tolist(), confiance.tolist(), .1, .6)).ravel()
        return [(*boites[i].tolist(), CLASSES[int(scores[i].argmax())], float(confiance[i])) for i in gardees]
