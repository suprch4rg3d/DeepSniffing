<p align="center">
  <img src="assets/title.png" alt="DeepSniffing" width="520">
</p>

# DeepSniffing demo

The demo exposes the committed generator and classifier through a local browser page and a command line
interface. It runs on CPU, uses no network and trains nothing.

## The two directions

The generator writes a molecule for a set of odor words. The classifier names the odor words of a molecule.
Both use the checkpoints in `output/odor/`.

The browser page has one card for each direction. A request is sent to the local model, the result is drawn,
and the card is replaced without reloading the page.

## Running the browser page

```bash
poetry install
poetry run ds-demo-server --open
```

The page is served at `http://[IP_ADDRESS]:7860`. A different port can be requested with:

```bash
poetry run ds-demo-server --port 7861 --open
```

## Example requests

The page includes shortcut chips for these inputs.

| direction | input | meaning |
|---|---|---|
| write | `fruity` | one odor word |
| write | `minty` | one odor word |
| write | `woody` | one odor word |
| write | `fruity,minty` | two odor words |
| read | `COc1cc(C=O)ccc1O` | vanillin |
| read | `CC(C)C1CCC(C)CC1O` | menthol |
| read | `C=C(C)C1CC=C(C)CC1` | limonene |
| read | `CC(C)CCOC(C)=O` | isoamyl acetate |

## Command line

The command line writes the same cards as PNG files in `demo/out/`.

| command | result |
|---|---|
| `poetry run ds-demo write fruity --count 3` | three molecules for `fruity` |
| `poetry run ds-demo read "COc1cc(C=O)ccc1O"` | the top odor words for vanillin |
| `poetry run ds-demo card` | a set of saved example cards |
| `poetry run ds-demo list` | the 890 odor tokens |

Useful options include `--seed`, `--count` and `--top`. A two-word request is written as
`poetry run ds-demo write "fruity,minty"`.

## How it works

The generator is a 6.32M parameter decoder-only transformer. It samples SELFIES tokens one at a time from
the model's next-token distribution. SELFIES is decoded to SMILES, and RDKit draws the structure.

The reader is the same frozen decoder with a small trained head. It reads the molecule once and scores each
of the 890 odor tokens. The bars show independent sigmoid scores. Marked words are labels that the dataset
gives that molecule.

The demo runs the real checkpoints. There are no hand-written molecules and no hand-written odor scores.

- `write` calls `write_molecules` in `scripts/core/evaluate.py`.
- `read` calls `read` in `scripts/core/classifier.py`.
- `card` runs the same functions and saves a stable set of examples.
- The fixed inputs are only the example requests and example molecules.

## Limitations

The demo is not a smell test.

- A valid SELFIES structure does not mean that the molecule smells of the requested word.
- The reader is strongest on molecules similar to its training data. Arbitrary molecules can produce weak
  or odd rankings.
- The sampler is stochastic. The same request can produce different molecules.
- Exact training copies are marked in the command line output. They are real model behavior, not curated
  examples.
- Nobody has smelled the output.

## Requirements

The project needs Python 3.13, PyTorch, RDKit, SELFIES and Pillow. `poetry install` provides them.

No GPU is required. The demo runs on CPU.

The raw scripts remain available as `python demo/demo.py` and `python demo/server.py` if the Poetry commands
are not used.
