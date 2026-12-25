"""Compare la démo du carrefour aux annotations des auteurs (MoVITS, vidéo 3, CC BY 4.0)."""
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
from demo_1_carrefour import DETECTIONS, Analyse
from etape5_lire_le_feu import Carrefour

if __name__ == "__main__":
    e = 1280 / 2456                             # vidéo réduite, 400 lignes de ciel coupées en haut
    with zipfile.ZipFile(DONNEES / "annotations_3.zip") as z:
        donnees = json.loads(z.read("annotations/instances_default.json"))
    images = defaultdict(dict)
    for a in donnees["annotations"]:
        x, y, l, h = a["bbox"]
        images[a["image_id"] - 1][a["attributes"]["track_id"]] = \
            ((x + l / 2) * e, (y - 400 + h / 2) * e, l * e, h * e)
    vrai, a = Carrefour(), Analyse()
    for n, d in enumerate(json.loads(DETECTIONS.read_text())):
        vrai.maj(images[n])
        a.maj(d)
    c = a.carrefour
    r, m = vrai.attente.bilan(), c.attente.bilan()

    def communes(i, j):
        """Images où les deux sont à l'arrêt au même endroit (moins de 25 px)."""
        p, q = vrai.attente.positions[i], c.attente.positions[j]
        return sum(np.hypot(p[f][0] - q[f][0], p[f][1] - q[f][1]) < 25
                   for f in set(vrai.attente.images[i]) & set(c.attente.images[j]) & set(p) & set(q))

    ri, mj = list(r), list(m)
    k = np.array([[communes(i, j) for j in mj] for i in ri])
    paires = [(ri[i], mj[j]) for i, j in zip(*linear_sum_assignment(-k)) if k[i, j] > FPS / 2]
    for i, j in paires:
        print(f"reference {r[i]:5.1f} s   mesure {m[j]:5.1f} s")
    ecarts = [abs(r[i] - m[j]) for i, j in paires]
    print(f"\n{len(r)} attentes de plus d'une seconde dans la reference, {len(m)} mesurees, {len(paires)} en commun")
    print(f"ecart par voiture : median {np.median(ecarts):.1f} s, moyen {np.mean(ecarts):.1f} s, maximum {max(ecarts):.1f} s")
    x, y = np.array(vrai.attente.historique), np.array(c.attente.historique)
    print(f"voitures arretees : ecart moyen {abs(x - y).mean():.1f}, maximum {x.max()} (reference) et {y.max()} (mesure)")
    print(f"etat du feu identique {100 * np.mean([p == q for p, q in zip(vrai.etats, c.etats)]):.0f} % du temps")
    print(f"feu rouge : {vrai.etats.count('ROUGE') / FPS:.1f} s et {c.etats.count('ROUGE') / FPS:.1f} s, "
          f"rouge inutile : {sum(vrai.inutile) / FPS:.1f} s et {sum(c.inutile) / FPS:.1f} s")
