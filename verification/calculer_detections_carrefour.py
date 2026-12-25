"""Calcule donnees/detections_3.json (environ 15 minutes). Déjà fait : inutile pour la démo.

Image entière avec YOLOX-tiny, puis zoom sur la file avec YOLOX-s, plus précis : les voitures
y sont petites et sombres. Il faut donnees/yolox_s.onnx (Megvii, licence Apache 2.0), non fourni ici.
"""
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "programme"))   # pour trouver les étapes

from demo_1_carrefour import DETECTIONS, VIDEO
from etape1_detecter import YOLOX

X, Y, L, H = 220, 170, 320, 290         # zoom sur la file

if __name__ == "__main__":
    tout, file = YOLOX(), YOLOX(640, "yolox_s.onnx")
    cap, resultat = cv2.VideoCapture(str(VIDEO)), []
    while True:
        ok, image = cap.read()
        if not ok:
            break
        d = [v for v in tout(image) if not (X < v[0] + v[2] / 2 < X + L and Y < v[1] + v[3] / 2 < Y + H)]
        # plus large que 85 px dans le zoom : deux voitures confondues
        d += [(v[0] + X, v[1] + Y, *v[2:]) for v in file(image[Y:Y + H, X:X + L]) if 28 < v[2] < 85]
        resultat.append([[*(round(v, 1) for v in b[:4]), b[4], round(b[5], 3)] for b in d])
    DETECTIONS.write_text(json.dumps(resultat, separators=(",", ":")))
