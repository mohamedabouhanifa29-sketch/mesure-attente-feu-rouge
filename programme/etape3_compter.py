"""ÉTAPE 3 : COMPTER. Ajouter 1 quand la trajectoire d'une voiture coupe la ligne virtuelle."""


def cote(point, ligne):
    """De quel côté de la ligne est le point ? Le SIGNE du résultat répond (produit vectoriel)."""
    (x1, y1), (x2, y2) = ligne
    return (x2 - x1) * (point[1] - y1) - (y2 - y1) * (point[0] - x1)


def coupe(a, b, ligne):
    """Vrai si le trajet de a vers b traverse la ligne."""
    change_de_cote = (cote(a, ligne) < 0) != (cote(b, ligne) < 0)
    # et il passe entre les deux bouts de la ligne, pas à côté
    entre_les_bouts = (cote(ligne[0], (a, b)) < 0) != (cote(ligne[1], (a, b)) < 0)
    return change_de_cote and entre_les_bouts


def compter(piste, lignes, image, passages):
    """Note le passage de la voiture, une seule fois par ligne."""
    points = list(piste.trace)
    for nom, ligne in lignes.items():
        if nom not in piste.lignes and any(coupe(a, b, ligne) for a, b in zip(points, points[1:])):
            piste.lignes.add(nom)               # déjà comptée : on ne la recompte pas
            passages.append((image, nom, piste))
