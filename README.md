# Mesurer l'attente au feu rouge

Un programme de vision par ordinateur qui regarde une vidéo de circulation au Maroc, suit chaque voiture et mesure **combien de temps elle attend au feu rouge**. Il repère aussi le « rouge inutile » : des voitures attendent alors que personne ne passe.

![Carrefour marocain : chaque voiture arrêtée a son chrono](images/carrefour.jpg)

Vidéo du résultat : [resultats/carrefour_annote.mp4](resultats/carrefour_annote.mp4)

## Installer et lancer (Windows)

Il faut [Python 3](https://www.python.org/downloads/) et internet pour l'installation.

1. Sur cette page : bouton vert **Code**, puis **Download ZIP**. Décompresser le dossier.
2. Double-cliquer sur `installation/installer.bat` (une seule fois).
3. Double-cliquer sur une démo :

| Démo | Ce qu'elle montre | Résultat attendu |
|---|---|---|
| `DEMO_1_carrefour.bat` | un vrai carrefour marocain, 87 s | feu rouge 65 s, dont 5 s inutiles |
| `DEMO_2_feu_intelligent.bat` | une **simulation** de feu intelligent, 60 s | attente moyenne : 34 s (feu fixe) contre 9 s (feu intelligent) |
| `autres_demos/rond_point.bat` | comptage sur un rond-point | 140 véhicules comptés, dont 21 petits taxis |
| `autres_demos/passage_pieton.bat` | attente devant un passage piéton | 16 voitures ont attendu |

Touches : Espace = pause, R = recommencer, Q = quitter.

<details>
<summary>Sous Linux ou macOS</summary>

```bash
python3 -m venv venv
venv/bin/pip install -r installation/requirements.txt
venv/bin/python programme/demo_1_carrefour.py
venv/bin/python programme/demo_2_feu_intelligent.py
```
</details>

## Comment ça marche

Une étape par fichier, dans le dossier `programme/` :

| Étape | Fichier | Méthode |
|---|---|---|
| 1. Détecter les véhicules | `etape1_detecter.py` | réseau YOLOX, déjà entraîné |
| 2. Suivre chaque véhicule | `etape2_suivre.py` | filtre de Kalman et algorithme hongrois |
| 3. Compter | `etape3_compter.py` | franchissement d'une ligne virtuelle |
| 4. Chronométrer l'attente | `etape4_chronometrer.py` | la voiture est-elle arrêtée ? |
| 5. Déduire la couleur du feu | `etape5_lire_le_feu.py` | mouvement des voitures |
| Simuler un feu intelligent | `feu_intelligent.py` | le vert dure tant qu'il reste une file |

Pour rester fluides, les démos utilisent des détections YOLOX calculées à l'avance. `autres_demos/rond_point_yolox_en_direct.bat` lance YOLOX en direct.

Le dossier `autoroute_mog2/` contient la version classique : soustraction de fond (MOG2 ou KNN), contours, centres et ligne virtuelle. Ses vidéos ne sont pas fournies : voir [comment les télécharger](autoroute_mog2/VIDEOS_A_TELECHARGER.md).

## Résultats

Comparés aux annotations publiées par les auteurs des vidéos (programmes dans `verification/`) :

| Vidéo | Résultat |
|---|---|
| Carrefour | 15 attentes retrouvées sur 16, 4 en trop, écart médian 0,7 s |
| Passage piéton | 14 attentes retrouvées sur 14, 2 en trop, écart médian 0,5 s |
| Rond-point | 133 véhicules bien comptés sur 139, 7 en trop |
| Autoroute (MOG2) | 52 comptés pour 52 relevés à la main |

![Simulation : feu fixe à gauche, feu intelligent à droite](images/feu_intelligent.jpg)

## Limites

- La caméra voit le feu de dos : sa couleur est **déduite** du mouvement des voitures.
- Une voiture longtemps cachée derrière une autre peut perdre son chrono.
- Les réglages du carrefour ont été choisis sur cette même vidéo.
- Le feu intelligent est une simulation, sans piétons, ni bus, ni motos, ni tournants. Les 34 s contre 9 s sont un cas favorable.

## Sources et licences

- **Vidéos et annotations marocaines** (`donnees/`, et images et vidéos qui en sont tirées) : Derrouz, H., Ait Abdelali, H., Haouari, R., Mhada, F. Z., Bourja, O., Zennayi, Y., Ghogho, M., Oulad Haj Thami, R., Kassou, I., Belkouch, S., Hamzaoui, A., Sbihi, N., Bourzeix, F. (2021), *The Moroccan Video Intelligent Transport System dataset for vehicle detection*, Mendeley Data, V3, [doi 10.17632/5jcg5vfx58.3](https://doi.org/10.17632/5jcg5vfx58.3), licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Modifications : vidéos réduites, celle du carrefour éclaircie et recadrée, puis annotées par le programme dans `resultats/`.
- **Réseau YOLOX-tiny** (`donnees/yolox_tiny.onnx`) : [Megvii](https://github.com/Megvii-BaseDetection/YOLOX), [licence Apache 2.0](licences/YOLOX_Apache-2.0.txt), fichier non modifié.
