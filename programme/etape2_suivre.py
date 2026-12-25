"""ÉTAPE 2 : SUIVRE. Garder le même numéro pour la même voiture, d'une image à l'autre.

Pour chaque nouvelle image :
  1. prédire où chaque voiture devrait être (filtre de Kalman : position + vitesse)
  2. associer chaque détection à la voiture prédite la plus proche (algorithme hongrois)
  3. corriger la position des voitures retrouvées
  4. donner un nouveau numéro aux détections restées seules

Une voiture suivie s'appelle ici une « piste ».
"""
from collections import Counter, deque

import numpy as np
from scipy.optimize import linear_sum_assignment

from etape3_compter import compter

# Kalman. L'état d'une voiture : [x, y, vitesse x, vitesse y], en pixels et pixels par image
TRANSITION = np.eye(4) + np.diag([1, 1], 2)     # nouvelle position = position + vitesse
MESURE = np.eye(2, 4)                           # on mesure seulement x et y, pas la vitesse


class Piste:
    """Une voiture suivie : son numéro, sa position, sa vitesse, sa trajectoire."""

    def __init__(self, numero, boite, classe, score):
        x, y, l, h = boite
        self.id, self.boite, self.score = numero, boite, score
        self.etat = np.array([x + l / 2, y + h / 2, 0, 0])          # centroïde, vitesse nulle au départ
        self.incertitude = np.diag([(.1 * l) ** 2, (.1 * h) ** 2, (.12 * l) ** 2, (.12 * h) ** 2])
        self.vues, self.absences = 1, 0         # nombre d'images où elle est vue ; absences de suite
        self.classes, self.bleu = Counter({classe: score}), []
        self.trace, self.lignes = deque([tuple(self.etat[:2])], maxlen=60), set()

    def predire(self):
        """Kalman, partie 1 : avancer la voiture selon sa vitesse. On devient un peu moins sûr."""
        _, _, l, h = self.boite
        self.etat = TRANSITION @ self.etat
        bruit = np.array([.01 * l, .01 * h, .012 * l, .012 * h]) ** 2
        self.incertitude = TRANSITION @ self.incertitude @ TRANSITION.T + np.diag(bruit)

    def corriger(self, boite, classe, score):
        """Kalman, partie 2 : mélanger la prédiction et la détection, selon la confiance en chacune."""
        x, y, l, h = boite
        bruit = np.diag([(.05 * l) ** 2, (.05 * h) ** 2])
        gain = self.incertitude @ MESURE.T @ np.linalg.inv(self.incertitude[:2, :2] + bruit)
        ecart = np.array([x + l / 2, y + h / 2]) - self.etat[:2]
        self.etat = self.etat + gain @ ecart
        self.incertitude = (np.eye(4) - gain @ MESURE) @ self.incertitude
        self.boite, self.score = boite, score
        self.vues, self.absences = self.vues + 1, 0
        self.classes[classe] += score

    @property
    def centre(self):
        return tuple(self.etat[:2])

    @property
    def classe(self):
        """Type le plus souvent reconnu (voiture, moto...)."""
        return self.classes.most_common(1)[0][0]


class Suivi:
    """lignes : {nom: (point 1, point 2)}, les lignes virtuelles de comptage (étape 3)."""

    def __init__(self, lignes, sur=.35, faible=.12, absences_max=20, vues_min=4):
        self.lignes, self.sur, self.faible = lignes, sur, faible
        self.absences_max, self.vues_min = absences_max, vues_min
        self.pistes, self.suivant, self.n = [], 1, -1
        self.passages = []                      # (numéro d'image, nom de la ligne, piste)

    @staticmethod
    def associer(pistes, detections, distance_max):
        """Algorithme hongrois : les paires dont la distance totale est la plus petite."""
        if not pistes or not detections:
            return []
        cout = np.full((len(pistes), len(detections)), 1e6)         # 1e6 = association interdite
        for i, t in enumerate(pistes):
            for j, d in enumerate(detections):
                x, y, l, h = d[0]
                # distance entre centroïdes, comptée en tailles de voiture
                distance = np.hypot((x + l / 2 - t.etat[0]) / (.5 * (l + t.boite[2])),
                                    (y + h / 2 - t.etat[1]) / (.5 * (h + t.boite[3])))
                taille = abs(np.log(l * h / (t.boite[2] * t.boite[3])))     # différence de taille
                if distance < distance_max and taille < 1.1:
                    cout[i, j] = distance + .2 * taille
        return [(i, j) for i, j in zip(*linear_sum_assignment(cout)) if cout[i, j] < 1e6]

    def maj(self, detections):
        """À appeler à chaque image. Renvoie les voitures visibles maintenant."""
        self.n += 1
        d = [(x[:4], x[4], x[5]) for x in detections]               # (boîte, classe, score)

        # 1. Prédire
        for t in self.pistes:
            t.predire()

        # 2 et 3. Associer et corriger : d'abord les détections sûres, puis les faibles,
        #         qui sont souvent des voitures en partie cachées
        restantes, nouvelles = list(self.pistes), []
        sures = [x for x in d if x[2] >= self.sur]
        faibles = [x for x in d if self.faible <= x[2] < self.sur]
        for groupe, distance_max in ((sures, .6), (faibles, .4)):
            paires = self.associer(restantes, groupe, distance_max)
            for i, j in paires:
                restantes[i].corriger(*groupe[j])
            if groupe is sures:
                prises = {j for _, j in paires}
                nouvelles = [x for j, x in enumerate(sures) if j not in prises]
            trouvees = {i for i, _ in paires}
            restantes = [t for i, t in enumerate(restantes) if i not in trouvees]
        for t in restantes:
            t.absences += 1

        # Étape 3 : la trajectoire coupe-t-elle une ligne ?
        for t in self.pistes:
            t.trace.append(t.centre)
            if t.vues >= self.vues_min and not t.absences:
                compter(t, self.lignes, self.n, self.passages)

        # 4. Oublier les voitures parties, numéroter les nouvelles
        self.pistes = [t for t in self.pistes
                       if t.absences <= (self.absences_max if t.vues >= self.vues_min else 2)]
        for x in nouvelles:
            self.pistes.append(Piste(self.suivant, *x))
            self.suivant += 1
        return self.visibles()

    def visibles(self):
        return [t for t in self.pistes if t.vues >= self.vues_min and not t.absences]


def recouvrement(a, b):
    """Part de la plus petite des deux boîtes couverte par l'autre (0 à 1)."""
    l = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(0, l) * max(0, h) / min(a[2] * a[3], b[2] * b[3])


class SuiviSansDoublon(Suivi):
    """Pour les files d'attente : une voiture arrêtée ne doit pas recevoir un deuxième numéro,
    sinon son chrono serait coupé en deux."""

    def maj(self, detections):
        super().maj(detections)
        anciennes = [t for t in self.pistes if t.vues > 1]
        self.pistes = [t for t in self.pistes
                       if t.vues > 1 or all(recouvrement(t.boite, o.boite) < .5 for o in anciennes)]
        return self.visibles()
