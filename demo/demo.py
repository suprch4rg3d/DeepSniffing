"""A two-way, CPU-only demo of the committed DeepSniffing checkpoints.

    python demo/demo.py write fruity --count 3
    python demo/demo.py read "COc1cc(C=O)ccc1O"
    python demo/demo.py card
    python demo/demo.py list

The demo is deliberately separate from the training package. It reads the committed weights in
``output/odor/``, uses the committed vocabulary and dataset, and writes images to ``demo/out/``.
It never trains, never reaches the network, and never claims that a molecule smells of anything.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import selfies as sf
import torch
from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Draw, rdMolDescriptors

from scripts.core import training
from scripts.core.classifier import make_head, read
from scripts.core.evaluate import write_molecules
from scripts.core.vocabulary import Vocabulary

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "demo" / "out"
STAGE1 = ROOT / "output" / "odor" / "stage1" / "best.pt"
STAGE2 = ROOT / "output" / "odor" / "stage2" / "best.pt"
STAGE3 = ROOT / "output" / "odor" / "stage3" / "best.pt"
DATASET = ROOT / "data" / "processed" / "odor" / "odor_dataset.csv"

PAPER = (247, 244, 238)
INK = (20, 20, 20)
PURPLE = (91, 15, 158)
LAVENDER = (217, 199, 234)
PALE = (241, 235, 244)
GRAY = (140, 132, 122)
BEIGE = (239, 235, 228)
WHITE = (255, 255, 255)

RDLogger.DisableLog("rdApp.*")

_LABELS: dict[str, set[str]] | None = None
_TRAIN_SMILES: set[str] | None = None
_FONT_CACHE: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}
_SERIF_CACHE: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}
_DECODERS: dict[Path, tuple[Vocabulary, torch.nn.Module]] = {}
_HEAD_CACHE: tuple[torch.nn.Module, np.ndarray, np.ndarray] | None = None


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Avenir Next from macOS, then a portable fallback, then Pillow's built-in font."""
    key = (size, bold)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    candidates = [
        (Path("/System/Library/Fonts/Avenir Next.ttc"), 0 if bold else 7),
        (Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"), 0),
        (Path("C:/Windows/Fonts/arialbd.ttf"), 0),
        (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"), 0),
        (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"), 0),
    ]
    for path, index in candidates:
        if not path.is_file():
            continue
        try:
            found = ImageFont.truetype(str(path), size, index=index)
        except OSError:
            continue
        _FONT_CACHE[key] = found
        return found
    fallback = ImageFont.load_default(size=size)
    _FONT_CACHE[key] = fallback
    return fallback


def serif(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Charter for slide-like titles, then Georgia, then a portable serif."""
    key = (size, bold)
    if key in _SERIF_CACHE:
        return _SERIF_CACHE[key]
    candidates = [
        (Path("/System/Library/Fonts/Charter.ttc"), 3 if bold else 0),
        (Path("/System/Library/Fonts/Supplemental/Charter.ttc"), 3 if bold else 0),
        (Path("/System/Library/Fonts/Supplemental/Georgia Bold.ttf"), 0),
        (Path("/System/Library/Fonts/Supplemental/Georgia.ttf"), 0),
        (Path("C:/Windows/Fonts/georgiab.ttf"), 0),
        (Path("C:/Windows/Fonts/georgia.ttf"), 0),
        (Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"), 0),
        (Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"), 0),
    ]
    for path, index in candidates:
        if not path.is_file():
            continue
        try:
            found = ImageFont.truetype(str(path), size, index=index)
        except OSError:
            continue
        _SERIF_CACHE[key] = found
        return found
    fallback = ImageFont.load_default(size=size)
    _SERIF_CACHE[key] = fallback
    return fallback


def highlight_title(draw: ImageDraw.ImageDraw, text: str, x: int, y: int, size: int = 32) -> None:
    """Charter title on the warm beige strip used by the slides."""
    title = serif(size, True)
    _, _, right, bottom = draw.textbbox((0, 0), text, font=title)
    draw.rectangle((x - 8, y - 2, x + right + 8, y + bottom + 4), fill=BEIGE)
    draw.text((x, y), text, font=title, fill=INK)


def canonical(smiles: str) -> tuple[str | None, Chem.Mol | None]:
    """The canonical SMILES and RDKit molecule, or (None, None)."""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms() == 0:
        return None, None
    return Chem.MolToSmiles(molecule), molecule


def labelled() -> dict[str, set[str]]:
    """Canonical SMILES to the odor tokens the dataset gives it."""
    global _LABELS
    if _LABELS is not None:
        return _LABELS
    labels: dict[str, set[str]] = {}
    if DATASET.is_file():
        with DATASET.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                found, _ = canonical(row.get("smiles", ""))
                if found is not None and row.get("odor_tokens"):
                    labels[found] = set(row["odor_tokens"].split(";"))
    _LABELS = labels
    return labels


def training_smiles() -> set[str]:
    """The fine-tuning training strings, for the exact-copy warning."""
    global _TRAIN_SMILES
    if _TRAIN_SMILES is not None:
        return _TRAIN_SMILES
    known: set[str] = set()
    if DATASET.is_file():
        with DATASET.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("split") == "train":
                    found, _ = canonical(row.get("smiles", ""))
                    if found is not None:
                        known.add(found)
    _TRAIN_SMILES = known
    return known


def decoder(path: Path) -> tuple[Vocabulary, torch.nn.Module]:
    if path in _DECODERS:
        return _DECODERS[path]
    vocabulary = Vocabulary.load()
    if not path.is_file():
        raise SystemExit(f"{path} is missing. Run the training steps first.")
    model = training.load_model(vocabulary, path).to("cpu").eval()
    _DECODERS[path] = (vocabulary, model)
    return vocabulary, model


def classifier_head(vocabulary: Vocabulary) -> tuple[torch.nn.Module, np.ndarray, np.ndarray]:
    if not STAGE3.is_file():
        raise SystemExit(f"{STAGE3} is missing. Run the classifier first.")
    saved = torch.load(STAGE3, weights_only=False, map_location="cpu")
    if saved["tokens"] != vocabulary.tokens:
        raise SystemExit("the classifier was trained with another vocabulary")
    head = make_head(saved["kind"], len(saved["mean"]), len(vocabulary) - vocabulary.first_odor)
    head.load_state_dict(saved["head"])
    return head.eval(), saved["mean"], saved["spread"]


def parse_odors(values: list[str]) -> list[str]:
    """Split comma-separated requests and drop duplicates, preserving their order."""
    seen: set[str] = set()
    found: list[str] = []
    for value in values:
        for part in value.split(","):
            token = part.strip()
            if token and token not in seen:
                seen.add(token)
                found.append(token)
    return found


def check_odors(vocabulary: Vocabulary, odors: list[str]) -> None:
    if not odors:
        raise SystemExit("Give at least one odor token, for example: write fruity")
    unknown = [odor for odor in odors if odor not in vocabulary.index]
    if unknown:
        available = ", ".join(vocabulary.odor_tokens[:30])
        raise SystemExit(
            f"Unknown odor token(s): {', '.join(unknown)}\n"
            f"Examples from the vocabulary: {available}"
        )


def stats(smiles: str) -> dict | None:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    return {
        "smiles": smiles,
        "molecule": molecule,
        "formula": rdMolDescriptors.CalcMolFormula(molecule),
        "weight": float(Descriptors.MolWt(molecule)),
        "copy": smiles in training_smiles(),
    }


def write_request(
    odors: list[str], count: int, seed: int, temperature: float, guidance: float
) -> list[dict]:
    vocabulary, model = decoder(STAGE2)
    check_odors(vocabulary, odors)
    torch.manual_seed(seed)
    written = write_molecules(
        model, vocabulary, tuple(odors), count=count, temperature=temperature, guidance=guidance
    )
    rows = [row for smiles in written if smiles and (row := stats(smiles))]
    if not rows:
        raise SystemExit("the model wrote no finished molecule. Try another seed")
    return rows


def save_write_card(odors: list[str], rows: list[dict], path: Path, header: bool = True) -> Path:
    """A white RDKit grid under a paper-coloured header."""
    legends = [
        f"{index + 1}  {row['formula']}  {row['weight']:.0f} Da" for index, row in enumerate(rows)
    ]
    grid = Draw.MolsToGridImage(
        [row["molecule"] for row in rows],
        molsPerRow=min(3, len(rows)),
        subImgSize=(460, 330),
        legends=legends,
        useSVG=False,
    )
    if not isinstance(grid, Image.Image):
        raise SystemExit("RDKit returned an unexpected image")
    margin = 36
    top = 132 if header else 16
    bottom = 78 if header else 16
    width = max(grid.width + 2 * margin, 1040)
    card = Image.new("RGB", (width, top + grid.height + bottom), PAPER)
    draw = ImageDraw.Draw(card)
    if header:
        draw.text((margin, 18), "02 / The generator", font=font(10, True), fill=PURPLE)
        highlight_title(draw, "Write a molecule for an odor", margin, 38, 31)
        draw.text((margin, 90), "Request: " + " + ".join(odors), font=font(16), fill=PURPLE)
    draw.rectangle(
        (margin - 1, top - 1, margin + grid.width, top + grid.height),
        outline=LAVENDER,
        width=1,
    )
    card.paste(grid, (margin, top))
    if header:
        draw.text(
            (margin, card.height - 48),
            "[MAI642] Deep Learning Group Project - DeepSniffing",
            font=font(12),
            fill=GRAY,
        )
        draw.text(
            (margin, card.height - 28),
            "Model sample. SELFIES decoded to SMILES. 2D by RDKit. No smell test.",
            font=font(12),
            fill=GRAY,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    card.save(path)
    return path


def command_write(arguments: argparse.Namespace) -> int:
    odors = parse_odors(arguments.odors)
    rows = write_request(
        odors, arguments.count, arguments.seed, arguments.temperature, arguments.guidance
    )
    print(f"request: {' + '.join(odors)}")
    for index, row in enumerate(rows, 1):
        copy = "  exact training copy" if row["copy"] else ""
        print(f"{index:2d}  {row['smiles']}")
        print(f"     {row['formula']}, {row['weight']:.1f} Da{copy}")
    output = (
        Path(arguments.out)
        if arguments.out
        else OUT / ("write-" + "-".join(odors).replace(" ", "_") + ".png")
    )
    save_write_card(odors, rows, output)
    print(f"\nimage: {output}")
    return 0


def read_request(smiles: str, top: int) -> tuple[str, Chem.Mol, list[dict], set[str]]:
    vocabulary, model = decoder(STAGE1)
    head, mean, spread = classifier_head(vocabulary)
    found, molecule = canonical(smiles)
    if found is None or molecule is None:
        raise SystemExit(f"RDKit cannot read this SMILES: {smiles}")
    encoded = sf.encoder(found)
    features, _ = read(model, vocabulary, [(encoded, [vocabulary.odor_tokens[0]])])
    with torch.no_grad():
        scores = torch.sigmoid(head(torch.tensor((features - mean) / spread))).numpy()[0]
    known = labelled().get(found, set())
    order = np.argsort(-scores)[:top]
    rows = [
        {
            "odor": vocabulary.odor_tokens[index],
            "score": float(scores[index]),
            "known": vocabulary.odor_tokens[index] in known,
        }
        for index in order
    ]
    return found, molecule, rows, known


def save_read_card(
    smiles: str,
    molecule: Chem.Mol,
    rows: list[dict],
    known: set[str],
    path: Path,
    header: bool = True,
) -> Path:
    """Molecule on the left, top odor words as bars on the right."""
    width, height = 1540, 900 if header else 720
    card = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(card)
    if header:
        draw.text((54, 24), "03 / The classifier", font=font(10, True), fill=PURPLE)
        highlight_title(draw, "Name the odor words", 54, 44, 31)
        draw.text((54, 94), "Top predictions, highest first", font=font(15), fill=GRAY)
    molecule_y = 145 if header else 24
    molecule_image = Draw.MolToImage(molecule, size=(540, 430))
    draw.rectangle((53, molecule_y - 2, 54 + 540, molecule_y - 1 + 430), outline=LAVENDER, width=1)
    card.paste(molecule_image, (54, molecule_y))
    draw.text((54, molecule_y + 451), smiles, font=font(14), fill=PURPLE)
    if known:
        shown = sorted(known)[:4]
        known_text = "known labels: " + ", ".join(shown)
        if len(known) > len(shown):
            known_text += f", +{len(known) - len(shown)} more"
        draw.text((54, molecule_y + 487), known_text, font=font(12), fill=GRAY)
    else:
        draw.text((54, molecule_y + 487), "not in the labelled set", font=font(12), fill=GRAY)

    label_x, bar_x, bar_width = 700, 1080, 330
    for index, row in enumerate(rows):
        y = (155 if header else 28) + index * 78
        colour = PURPLE if row["known"] else LAVENDER
        draw.text((label_x, y), row["odor"], font=font(17), fill=INK)
        draw.rounded_rectangle(
            (bar_x, y + 4, bar_x + bar_width, y + 26), radius=4, fill=(231, 225, 217)
        )
        filled = max(2, int(bar_width * min(1.0, max(0.0, row["score"]))))
        draw.rounded_rectangle((bar_x, y + 4, bar_x + filled, y + 26), radius=4, fill=colour)
        draw.text(
            (bar_x + bar_width + 18, y),
            f"{row['score']:.2f}",
            font=font(15),
            fill=GRAY,
        )
        if row["known"]:
            draw.text((bar_x - 24, y + 2), "•", font=font(16), fill=PURPLE)

    if header:
        draw.text(
            (54, height - 42),
            "[MAI642] Deep Learning Group Project - DeepSniffing",
            font=font(12),
            fill=GRAY,
        )
        draw.text(
            (54, height - 24),
            "Model scores. Known labels from the dataset. No smell test.",
            font=font(12),
            fill=GRAY,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    card.save(path)
    return path


def command_read(arguments: argparse.Namespace) -> int:
    smiles, molecule, rows, known = read_request(arguments.smiles, arguments.top)
    print(f"SMILES: {smiles}")
    print("known labels: " + (", ".join(sorted(known)) if known else "(none in the dataset)"))
    print("\ntop predictions:")
    for row in rows:
        mark = "  known" if row["known"] else ""
        print(f"  {row['score']:.2f}  {row['odor']}{mark}")
    slug = "".join(character if character.isalnum() else "_" for character in smiles)[:40]
    output = Path(arguments.out) if arguments.out else OUT / f"read-{slug}.png"
    save_read_card(smiles, molecule, rows, known, output)
    print(f"\nimage: {output}")
    return 0


def command_card(arguments: argparse.Namespace) -> int:
    """Generate the fixed examples used as a fallback during the talk."""
    for odors, count in [(("fruity",), 3), (("minty",), 3), (("woody",), 3)]:
        rows = write_request(list(odors), count, 7, 1.0, 1.0)
        path = OUT / ("write-" + "-".join(odors) + ".png")
        save_write_card(list(odors), rows, path)
        print(path)
    for name, smiles in (
        ("vanillin", "COc1cc(C=O)ccc1O"),
        ("menthol", "CC(C)C1CCC(C)CC1O"),
        ("isoamyl-acetate", "CC(C)CCOC(C)=O"),
    ):
        found, molecule, rows, known = read_request(smiles, arguments.top)
        path = OUT / f"read-{name}.png"
        save_read_card(found, molecule, rows, known, path)
        print(path)
    return 0


def command_list(_: argparse.Namespace) -> int:
    vocabulary = Vocabulary.load()
    print(f"{len(vocabulary.odor_tokens)} odor tokens:")
    for begin in range(0, len(vocabulary.odor_tokens), 8):
        print("  " + ", ".join(vocabulary.odor_tokens[begin : begin + 8]))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    write = subparsers.add_parser("write", help="write molecules for odor words")
    write.add_argument("odors", nargs="+", help="odor words, for example fruity or 'fruity,minty'")
    write.add_argument("--count", type=int, default=3, help="molecules to write (default 3)")
    write.add_argument("--seed", type=int, default=7, help="random seed (default 7)")
    write.add_argument("--temperature", type=float, default=1.0)
    write.add_argument("--guidance", type=float, default=1.0)
    write.add_argument("--out", type=Path, default=None)
    write.set_defaults(run=command_write)

    read_parser = subparsers.add_parser("read", help="name the odor words of a molecule")
    read_parser.add_argument("smiles", help="a SMILES string, for example vanillin")
    read_parser.add_argument("--top", type=int, default=8)
    read_parser.add_argument("--out", type=Path, default=None)
    read_parser.set_defaults(run=command_read)

    card = subparsers.add_parser("card", help="generate the fallback examples")
    card.add_argument("--top", type=int, default=8)
    card.set_defaults(run=command_card)

    available = subparsers.add_parser("list", help="list the odor tokens")
    available.set_defaults(run=command_list)

    arguments = parser.parse_args(argv)
    return arguments.run(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
