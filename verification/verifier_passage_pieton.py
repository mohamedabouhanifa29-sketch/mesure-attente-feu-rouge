"""Compare les temps d'attente mesurés à ceux des annotations des auteurs (MoVITS, CC BY 4.0)."""
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

RACINE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RACINE / "programme"), str(RACINE / "autres_demos")]      # pour trouver les programmes

from commun import DONNEES, FPS
from etape4_chronometrer import Attente
from passage_pieton import DETECTIONS, ZONE, Analyse

if __name__ == "__main__":
    detections, e = json.loads(DETECTIONS.read_text()), 1280 / 2456
    with zipfile.ZipFile(DONNEES / "annotations_6.zip") as z:
        donnees = json.loads(z.read("annotations/instances_default.json"))
    images = defaultdict(dict)
    for a in donnees["annotations"]:
        x, y, l, h = (v * e for v in a["bbox"])
        images[a["image_id"] - 1][a["attributes"]["track_id"]] = (x + l / 2, y + h / 2, l, h)
    vrai, a = Attente(ZONE), Analyse()
    for n, d in enumerate(detections):
        vrai.maj(images[n])
        a.maj(d)
    r, m = vrai.bilan(), a.attente.bilan()

    def communes(i, j):
        """Images où les deux sont à l'arrêt au même endroit (moins de 60 px)."""
        p, q = vrai.positions[i], a.attente.positions[j]
        return sum(np.hypot(p[f][0] - q[f][0], p[f][1] - q[f][1]) < 60
                   for f in set(vrai.images[i]) & set(a.attente.images[j]))

    ri, mj = list(r), list(m)
    c = np.array([[communes(i, j) for j in mj] for i in ri])
    paires = [(ri[i], mj[j]) for i, j in zip(*linear_sum_assignment(-c)) if c[i, j] > FPS / 2]
    print("reference   mesure")
    for i, j in paires:
        print(f"{r[i]:7.1f} s {m[j]:7.1f} s")
    ecarts = [abs(r[i] - m[j]) for i, j in paires]
    print(f"\n{len(r)} attentes de plus d'une seconde dans la reference, {len(m)} mesurees, {len(paires)} en commun")
    print(f"ecart par voiture : median {np.median(ecarts):.1f} s, moyen {np.mean(ecarts):.1f} s, maximum {max(ecarts):.1f} s")
    x, y = np.array(vrai.historique), np.array(a.attente.historique)
    print(f"nombre de voitures a l'arret : ecart moyen {abs(x - y).mean():.1f}, "
          f"au plus une voiture d'ecart {100 * np.mean(abs(x - y) <= 1):.0f} % du temps")
