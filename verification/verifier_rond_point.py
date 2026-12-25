"""Vérifie le comptage avec les annotations publiées par les auteurs des vidéos (MoVITS, CC BY 4.0).

  (quelques secondes, lit donnees/annotations_5.zip et donnees/detections_5.json)
"""
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

RACINE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RACINE / "programme"), str(RACINE / "autres_demos")]      # pour trouver les programmes

from commun import DONNEES
from etape3_compter import coupe
from rond_point import DETECTIONS, LIGNES, Analyse, Trafic, niveau


def reference(fichier, echelle=1280 / 2456):
    """Boîtes annotées, par image, et passages de ligne de chaque véhicule annoté."""
    with zipfile.ZipFile(fichier) as z:
        donnees = json.loads(z.read("annotations/instances_default.json"))
    images, pistes = defaultdict(list), defaultdict(list)
    for a in donnees["annotations"]:
        x, y, l, h = (v * echelle for v in a["bbox"])
        images[a["image_id"] - 1].append((x, y, l, h))
        pistes[a["attributes"]["track_id"]].append((a["image_id"] - 1, (x + l / 2, y + h / 2)))
    passages = []
    for p in pistes.values():
        p.sort()
        for nom, ligne in LIGNES.items():
            for (i, a), (j, b) in zip(p, p[1:]):
                if j - i < 30 and coupe(a, b, ligne):
                    passages.append((j, nom, b))
                    break
    return images, passages


def distance(point, trace):
    return min(np.hypot(x - point[0], y - point[1]) for x, y in trace)


if __name__ == "__main__":
    images, passages = reference(DONNEES / "annotations_5.zip")
    analyse, vrai = Analyse(), Trafic((1070, 1280))
    for n, d in enumerate(json.loads(DETECTIONS.read_text())):
        analyse.maj(None, d)
        vrai.maj(images[n])
    for nom in LIGNES:
        r = [p for p in passages if p[1] == nom]
        c = [p for p in analyse.suivi.passages if p[1] == nom]
        # même véhicule : moins de 0,6 s et de 110 px d'écart, un pour un
        cout = np.array([[abs(a[0] - b[0]) if abs(a[0] - b[0]) <= 15 and distance(a[2], b[2].trace) < 110 else 1e6
                          for b in c] for a in r])
        justes = int((cout[linear_sum_assignment(cout)] < 1e6).sum())
        print(f"Sortie {nom:7}: reference {len(r)}, comptes {len(c)}, justes {justes}, "
              f"manques {len(r) - justes}, en trop {len(c) - justes}")
    a, b = np.array(analyse.trafic.historique), np.array(vrai.historique)
    print(f"Occupation : ecart moyen {abs(a - b).mean():.1f} point, "
          f"meme niveau {100 * np.mean([niveau(x)[0] == niveau(y)[0] for x, y in zip(a, b)]):.0f} % du temps")
