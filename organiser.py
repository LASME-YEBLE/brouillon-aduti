#!/usr/bin/env python3
"""Range les datasets du Bureau dans allo-planteur/vision/dataset/raw (images seulement).

Usage (depuis le Bureau) :
    python organiser.py --dry-run     # montre ce qui serait fait, ne copie rien
    python organiser.py               # copie
    python organiser.py --symlink     # liens symboliques au lieu de copies (gain de place)
Les originaux ne sont JAMAIS déplacés ni supprimés. Relancer le script ne recopie pas
les fichiers déjà présents. Seules les images sont prises (aucun code).
"""
import argparse, os, random, re, shutil
from collections import Counter
from pathlib import Path

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ---- Chemins sources, relatifs au Bureau (modifiables ici) ----
SOURCES = {
    "swolset":  "cacao/brut/cacao_swolset/Leaves",
    "cabosse":  "cacao/brut/cabosse",
    "photos":   "cacao/brut/mes_photos_cacao",
    "fusionne": "KokowaDoc/dataset_fusionne",
    "ccmt":     "Dataset for Crop Pest and Disease Detection/Raw Data/CCMT Dataset",  # PAS l'« Augmented »
    "objets":   "cacao/brut/objets",            # Caltech-256
    "mangue":   "cacao/brut/mangue/MangoLeafBD Dataset",
    "plantdoc": "cacao/brut/plantdoc/train",
    "plantvillage": "cacao/brut/plantvillage/raw/color",
}
# Catégories Caltech exclues de « autre » (des plantes qui ressemblent à nos cultures)
PLANTES = {"fern", "palm-tree", "sunflower", "hibiscus", "iris", "bonsai", "cactus",
           "mushroom", "grapes", "tomato", "watermelon"}
# Nombre d'images prises par sous-dossier pour la classe « autre »
N_AUTRE = {"objets": 3, "mangue": 15, "plantdoc": 5, "plantvillage": 3, "ccmt": 15}


def norm(s):
    """Nom comparable : minuscules, sans espaces/_/-."""
    return re.sub(r"[\s_\-]+", "", s.lower())


def trouver(base, rel):
    """Résout rel sous base sans tenir compte de la casse ni des espaces/_/-."""
    p = base
    for part in Path(rel).parts:
        if (p / part).is_dir():
            p = p / part
            continue
        cand = [d for d in p.iterdir() if d.is_dir() and norm(d.name) == norm(part)] if p.is_dir() else []
        if not cand:
            return None
        p = cand[0]
    return p


def images(d):
    return sorted(f for f in d.rglob("*") if f.is_file() and f.suffix.lower() in EXTS)


def sous_dossiers(d):
    return sorted(x for x in d.iterdir() if x.is_dir())


class Rangeur:
    def __init__(self, a):
        self.a, self.rng = a, random.Random(42)
        self.stats, self.deja, self.manquants = Counter(), Counter(), []
        self.ecrits = set()  # cibles écrites pendant ce lancement

    def ajouter(self, fichiers, dest, prefixe="", n=0):
        """Copie (ou lie) des images vers dest ; n>0 = échantillon aléatoire de n."""
        if n and len(fichiers) > n:
            fichiers = self.rng.sample(fichiers, n)
        cle = str(dest.relative_to(self.a.raw))
        for f in fichiers:
            cible, k = dest / (prefixe + f.name), 1
            while cible in self.ecrits:  # même nom venant d'un autre sous-dossier
                cible, k = dest / f"{prefixe}{f.stem}_{k}{f.suffix}", k + 1
            self.ecrits.add(cible)
            if cible.exists() or cible.is_symlink():
                self.deja[cle] += 1
                continue
            self.stats[cle] += 1
            if self.a.dry_run:
                continue
            dest.mkdir(parents=True, exist_ok=True)
            if self.a.symlink:
                os.symlink(f.resolve(), cible)
            else:
                shutil.copy2(f, cible)

    def source(self, cle):
        p = trouver(self.a.bureau, SOURCES[cle])
        if p is None:
            self.manquants.append(SOURCES[cle])
        return p

    def lancer(self):
        raw, M = self.a.raw, self.a.max

        # 1) Feuilles CocoaSwolSet : Adults/Young × Healthy/Diseased (ou « Diseaded »)
        if (s := self.source("swolset")):
            for age in sous_dossiers(s):
                for etat in sous_dossiers(age):
                    n = norm(etat.name)
                    cls = "healthy" if n.startswith("health") else "diseased" if n.startswith("dise") else None
                    if cls:
                        self.ajouter(images(etat), raw / "cacao_swolset" / cls, f"{norm(age.name)}_", M)

        # 2) Vos photos de cabosses et vos photos de cacao (à trier vous-même)
        if (s := self.source("cabosse")):
            self.ajouter(images(s), raw / "cabosse")
        if (s := self.source("photos")):
            self.ajouter(images(s), raw / "mes_photos_cacao")

        # 3) Dataset fusionné (5 classes cacao), images uniquement
        if (s := self.source("fusionne")):
            for c in sous_dossiers(s):
                self.ajouter(images(c), raw / "cacao_fusionne" / c.name, "", M)

        # 4) CCMT brut : Cashew + Cassava complets (plafonnés à --max), Maize/Tomato -> autre
        if (s := self.source("ccmt")):
            for culture in sous_dossiers(s):
                for c in sous_dossiers(culture):
                    if norm(culture.name) in ("cashew", "cassava"):
                        self.ajouter(images(c), raw / "ccmt" / culture.name / c.name, "", M)
                    else:
                        self.ajouter(images(c), raw / "autre" / f"ccmt_{norm(culture.name)}",
                                     f"{norm(c.name)}_", N_AUTRE["ccmt"])

        # 5) Classe « autre » : échantillons variés, sans les plantes de Caltech
        if (s := self.source("objets")):
            for c in sous_dossiers(s):
                nom = re.sub(r"^\d+\.", "", c.name.lower()).replace("-101", "")
                if nom not in PLANTES:
                    self.ajouter(images(c), raw / "autre" / "objets", f"{nom}_", N_AUTRE["objets"])
        for cle in ("mangue", "plantdoc", "plantvillage"):
            if (s := self.source(cle)):
                for c in sous_dossiers(s):
                    self.ajouter(images(c), raw / "autre" / cle, f"{norm(c.name)[:30]}_", N_AUTRE[cle])

    def fichiers_projet(self):
        """models/, .gitignore et SOURCES.md à la racine du projet (sans écraser l'existant)."""
        if self.a.dry_run:
            return
        projet = self.a.projet
        (projet / "vision" / "models").mkdir(parents=True, exist_ok=True)
        gi = projet / ".gitignore"
        lignes = gi.read_text().splitlines() if gi.exists() else []
        manque = [l for l in ("vision/dataset/", "vision/models/", "__pycache__/", ".venv/") if l not in lignes]
        if manque:
            gi.write_text("\n".join(lignes + manque) + "\n")
        src = projet / "SOURCES.md"
        if not src.exists():
            src.write_text(SOURCES_MD)

    def rapport(self):
        print(("SIMULATION (--dry-run) : rien n'a été copié\n" if self.a.dry_run else "") +
              f"Destination : {self.a.raw}\n")
        for k in sorted(set(self.stats) | set(self.deja)):
            extra = f"  (+{self.deja[k]} déjà présentes)" if self.deja[k] else ""
            print(f"  {k:<40} {self.stats[k]:>6}{extra}")
        print(f"  {'TOTAL':<40} {sum(self.stats.values()):>6}")
        if self.manquants:
            print("\nDossiers sources introuvables (corrigez SOURCES en haut du script) :")
            for m in self.manquants:
                print("  -", m)


SOURCES_MD = """# Sources des données

Les images ne sont pas dans le dépôt (voir .gitignore). Origine de chaque dossier de `vision/dataset/raw/` :

| Dossier | Dataset | Lien | Licence |
|---|---|---|---|
| cacao_swolset | CocoaSwolSet (Côte d'Ivoire) | https://data.mendeley.com/datasets/hvwth9dsfd | CC BY 4.0 |
| ccmt, autre/ccmt_* | CCMT, Raw Data (Ghana) | https://data.mendeley.com/datasets/bwh3zbpkpv/1 | CC BY 4.0 |
| cacao_fusionne | Images rassemblées avant le sprint (préciser les sources d'origine) | À COMPLÉTER | À COMPLÉTER |
| cabosse, mes_photos_cacao | Photos de l'équipe | - | Équipe |
| autre/objets | Caltech-256 | https://data.caltech.edu/records/nyy15-4j048 | À COMPLÉTER |
| autre/mangue | MangoLeafBD | À COMPLÉTER | À COMPLÉTER |
| autre/plantdoc | PlantDoc | https://github.com/pratikkayal/PlantDoc-Dataset | À COMPLÉTER |
| autre/plantvillage | PlantVillage | https://github.com/spMohanty/PlantVillage-Dataset | Non précisée |

Rangement : `python organiser.py` (copie, ne modifie pas les originaux).
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bureau", type=Path, default=Path.cwd(), help="dossier qui contient les datasets (défaut : dossier courant)")
    ap.add_argument("--projet", type=Path, help="défaut : <bureau>/allo-planteur")
    ap.add_argument("--max", type=int, default=600, help="images max par classe copiée (0 = tout) ; prepare.py n'en garde que 300")
    ap.add_argument("--dry-run", action="store_true", help="n'écrit rien, affiche seulement le rapport")
    ap.add_argument("--symlink", action="store_true", help="liens symboliques au lieu de copies")
    a = ap.parse_args()
    a.bureau = a.bureau.expanduser().resolve()
    a.projet = (a.projet or a.bureau / "allo-planteur").expanduser().resolve()
    a.raw = a.projet / "vision" / "dataset" / "raw"
    r = Rangeur(a)
    r.lancer()
    r.fichiers_projet()
    r.rapport()


if __name__ == "__main__":
    main()
