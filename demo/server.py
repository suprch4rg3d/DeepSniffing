"""A local browser page whose two cards update after every request.

    ./.venv/bin/python demo/server.py --open

The page is intentionally dependency free: only the Python standard library and the demo's existing
PyTorch/RDKit stack. The model is loaded once and each request updates a card in the browser.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse
from uuid import uuid4

from rdkit.Chem import Draw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from demo.demo import (  # noqa: E402
    OUT,
    parse_odors,
    read_request,
    save_write_card,
    write_request,
)

LIVE = OUT / "live"
ASSETS = ROOT / "demo" / "assets"
LOCK = threading.Lock()

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DeepSniffing / Live demo</title>
<style>
:root {
  --paper: #f7f4ee;
  --ink: #141414;
  --purple: #5b0f9e;
  --lavender: #d9c7ea;
  --pale: #f1ebf4;
  --beige: #efebe4;
  --warm: #e7e1d9;
  --gray: #8c847a;
}
* { box-sizing: border-box; }
html, body { margin: 0; }
body {
  background: var(--paper);
  color: var(--ink);
  font-family: "Avenir Next", "Helvetica Neue", sans-serif;
}
.shell { max-width: 1420px; margin: 0 auto; padding: 0 36px; }
header {
  padding: 40px 0 10px;
}
.logo {
  display: block;
  width: min(340px, 72vw);
  height: auto;
  margin-bottom: 16px;
}
header p {
  max-width: 860px;
  margin: 0;
  color: var(--gray);
  font-size: 15px;
  line-height: 1.5;
}
.section {
  margin-top: 46px;
  color: var(--purple);
  font-size: 11px;
  font-weight: 700;
}
main {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 24px;
  margin-top: 38px;
}
.card {
  background: var(--pale);
  border: 1px solid var(--lavender);
  border-radius: 10px;
  padding: 26px;
}
.card .section { margin: 0 0 12px; font-size: 10px; }
h2 {
  font-family: "Charter", Georgia, serif;
  font-size: 29px;
  line-height: 1.08;
  letter-spacing: -.015em;
  margin: 0 0 8px;
}
.card .dek {
  margin: 0 0 18px;
  font-family: "Charter", Georgia, serif;
  font-size: 15px;
  line-height: 1.35;
  color: #4a443d;
}
form { display: flex; gap: 10px; flex-wrap: wrap; align-items: end; }
.field { flex: 1 1 250px; }
.field.small { flex: 0 0 100px; }
label {
  display: block;
  margin-bottom: 6px;
  color: var(--purple);
  font-size: 10px;
  font-weight: 700;
  letter-spacing: .11em;
  text-transform: uppercase;
}
input, select, button {
  font: inherit;
  border-radius: 5px;
}
input, select {
  width: 100%;
  border: 1px solid #c9bfaf;
  background: var(--paper);
  color: var(--ink);
  padding: 10px 11px;
  font-size: 14px;
}
input:focus, select:focus {
  outline: 2px solid var(--lavender);
  outline-offset: 1px;
  border-color: var(--purple);
}
button {
  border: 0;
  background: var(--purple);
  color: #fff;
  padding: 11px 20px;
  cursor: pointer;
  font-size: 10px;
  font-weight: 700;
  letter-spacing: .12em;
  text-transform: uppercase;
}
button:hover { background: #4a0b81; }
button:disabled { opacity: .55; cursor: wait; }
.status {
  min-height: 20px;
  margin: 12px 0 0;
  color: var(--gray);
  font-size: 11px;
}
.examples {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
  margin: 6px 0 2px;
  font-size: 10px;
  color: var(--gray);
}
.examples span { margin-right: 2px; }
.chip {
  border: 1px solid var(--lavender);
  background: transparent;
  color: var(--purple);
  padding: 4px 8px;
  font-size: 10px;
  font-weight: 700;
  letter-spacing: .02em;
  text-transform: none;
  cursor: pointer;
}
.chip:hover { background: var(--beige); }
.result { margin-top: 14px; }
.result img {
  display: block;
  width: 100%;
  border: 1px solid var(--lavender);
  border-radius: 4px;
  background: var(--paper);
  cursor: zoom-in;
}
table {
  width: 100%;
  border-collapse: collapse;
  margin-top: 12px;
  font-size: 12px;
}
th, td {
  padding: 7px 4px;
  border-bottom: 1px solid var(--warm);
  text-align: left;
  vertical-align: top;
}
th {
  color: var(--purple);
  font-size: 9px;
  font-weight: 700;
  letter-spacing: .10em;
  text-transform: uppercase;
}
td.smiles {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  word-break: break-all;
}
.known { color: var(--purple); font-weight: 700; }
.copy { color: var(--gray); font-style: italic; }
.read-layout {
  display: grid;
  grid-template-columns: .9fr 1.1fr;
  gap: 18px;
  align-items: start;
}
.read-layout img { margin-bottom: 8px; }
.smi {
  color: var(--purple);
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 10px;
  line-height: 1.35;
  word-break: break-all;
}
.bars { display: grid; gap: 9px; align-content: start; }
.bar-row {
  display: grid;
  grid-template-columns: minmax(84px, 1fr) 1.35fr 34px;
  gap: 8px;
  align-items: center;
  font-size: 12px;
}
.bar-label {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.bar-track {
  height: 9px;
  overflow: hidden;
  border-radius: 2px;
  background: var(--warm);
}
.bar-track span {
  display: block;
  height: 100%;
  border-radius: 2px;
  background: var(--lavender);
}
.bar-row.is-known .bar-track span { background: var(--purple); }
.bar-row.is-known .bar-label { font-weight: 700; }
.bar-score {
  color: var(--gray);
  font-size: 10px;
  text-align: right;
}
footer {
  margin-top: 38px;
  padding: 18px 0 38px;
  border-top: 1px solid var(--warm);
  color: var(--gray);
  font-size: 9.5px;
  line-height: 1.6;
}
@media (max-width: 980px) {
  .shell { padding: 0 22px; }
  main { grid-template-columns: 1fr; }
  header { padding-top: 28px; }
}
</style>
</head>
<body>
<div class="shell">
  <header>
    <img class="logo" src="/assets/title.png" alt="DeepSniffing">
    <p>Two directions, one small model. Give it odor words and it writes a molecule. Give it a molecule and it names odor words. Every card below is a live call to the committed checkpoint on CPU.</p>
  </header>

  <main>
    <section class="card">
      <div class="section">02 / The generator</div>
      <h2>Write a molecule for an odor</h2>
      <p class="dek">The model samples SELFIES token by token. RDKit draws the decoded structure.</p>
      <form id="write-form">
        <div class="field">
          <label for="odors">Odor words</label>
          <input id="odors" type="text" value="fruity" placeholder="fruity or fruity,minty">
        </div>
        <div class="field small">
          <label for="count">Molecules</label>
          <select id="count"><option>1</option><option>2</option><option selected>3</option><option>4</option><option>5</option><option>6</option></select>
        </div>
        <button id="write-button" type="submit">Write</button>
      </form>
      <p class="status" id="write-status" aria-live="polite">Ready.</p>
      <div class="examples">
        <span>Try</span>
        <button class="chip" type="button" data-target="odors" data-value="fruity">fruity</button>
        <button class="chip" type="button" data-target="odors" data-value="minty">minty</button>
        <button class="chip" type="button" data-target="odors" data-value="woody">woody</button>
        <button class="chip" type="button" data-target="odors" data-value="fruity,minty">fruity + minty</button>
      </div>
      <div class="result">
        <img id="write-image" alt="Generated molecules" hidden>
        <table id="write-table" hidden><thead><tr><th>#</th><th>SMILES</th><th>Formula</th><th>Mass</th></tr></thead><tbody></tbody></table>
      </div>
    </section>

    <section class="card">
      <div class="section">03 / The classifier</div>
      <h2>Name the odor words</h2>
      <p class="dek">The frozen decoder reads a molecule, and the trained head scores 890 odor words.</p>
      <form id="read-form">
        <div class="field">
          <label for="smiles">SMILES</label>
          <input id="smiles" type="text" value="COc1cc(C=O)ccc1O" placeholder="vanillin">
        </div>
        <div class="field small">
          <label for="top">Words</label>
          <select id="top"><option>5</option><option>6</option><option>7</option><option selected>8</option><option>9</option><option>10</option></select>
        </div>
        <button id="read-button" type="submit">Read</button>
      </form>
      <p class="status" id="read-status" aria-live="polite">Ready.</p>
      <div class="examples">
        <span>Try</span>
        <button class="chip" type="button" data-target="smiles" data-value="COc1cc(C=O)ccc1O">vanillin</button>
        <button class="chip" type="button" data-target="smiles" data-value="CC(C)C1CCC(C)CC1O">menthol</button>
        <button class="chip" type="button" data-target="smiles" data-value="C=C(C)C1CC=C(C)CC1">limonene</button>
        <button class="chip" type="button" data-target="smiles" data-value="CC(C)CCOC(C)=O">isoamyl acetate</button>
      </div>
      <div class="result">
        <div class="read-layout">
          <div>
            <img id="read-molecule" alt="The molecule" hidden>
            <div class="smi" id="read-smiles"></div>
          </div>
          <div class="bars" id="read-bars"></div>
        </div>
      </div>
    </section>
  </main>

  <footer>
    <div>[MAI642] Deep Learning Group Project - DeepSniffing</div>
    <div>Actual checkpoints. CPU inference. Scores are not a smell test. Known labels come from the dataset.</div>
  </footer>
</div>
<script>
const writeForm = document.getElementById("write-form");
const readForm = document.getElementById("read-form");

function setBusy(which, busy) {
  const button = document.getElementById(which + "-button");
  const status = document.getElementById(which + "-status");
  button.disabled = busy;
  if (busy) status.textContent = which === "write" ? "Writing..." : "Reading...";
}

async function getJson(url) {
  const response = await fetch(url);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "request failed");
  return data;
}

writeForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  setBusy("write", true);
  try {
    const params = new URLSearchParams({
      odors: document.getElementById("odors").value,
      count: document.getElementById("count").value,
      seed: String(Date.now() % 100000),
    });
    const data = await getJson("/api/write?" + params.toString());
    const image = document.getElementById("write-image");
    image.src = data.image;
    image.hidden = false;
    image.title = "Open full size";
    image.onclick = () => window.open(image.src, "_blank");
    const table = document.getElementById("write-table");
    table.hidden = false;
    table.querySelector("tbody").innerHTML = data.rows.map((row) => `
      <tr><td>${row.index}</td><td class="smiles">${row.smiles}${row.copy ? ' <span class="copy">copy</span>' : ""}</td><td>${row.formula}</td><td>${row.weight.toFixed(1)} Da</td></tr>
    `).join("");
    document.getElementById("write-status").textContent = "Request: " + data.request.join(" + ");
  } catch (error) {
    document.getElementById("write-status").textContent = error.message;
  } finally {
    setBusy("write", false);
  }
});

readForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  setBusy("read", true);
  try {
    const params = new URLSearchParams({
      smiles: document.getElementById("smiles").value,
      top: document.getElementById("top").value,
    });
    const data = await getJson("/api/read?" + params.toString());
    const image = document.getElementById("read-molecule");
    image.src = data.image;
    image.hidden = false;
    image.title = "Open full size";
    image.onclick = () => window.open(image.src, "_blank");
    document.getElementById("read-smiles").textContent = data.smiles;
    document.getElementById("read-bars").innerHTML = data.rows.map((row) => `
      <div class="bar-row ${row.known ? "is-known" : ""}">
        <div class="bar-label">${row.odor}</div>
        <div class="bar-track"><span style="width:${Math.max(2, row.score * 100).toFixed(1)}%"></span></div>
        <div class="bar-score">${row.score.toFixed(2)}</div>
      </div>
    `).join("");
    document.getElementById("read-status").textContent = data.known.length ? "Known labels: " + data.known.slice(0, 5).join(", ") : "Not in the labelled set";
  } catch (error) {
    document.getElementById("read-status").textContent = error.message;
  } finally {
    setBusy("read", false);
  }
});

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    const input = document.getElementById(chip.dataset.target);
    input.value = chip.dataset.value;
    input.focus();
  });
});

writeForm.requestSubmit();
readForm.requestSubmit();
</script>
</body>
</html>"""


def json_bytes(payload: dict) -> bytes:
    return json.dumps(payload).encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    server_version = "DeepSniffingDemo/1.0"

    def send_json(self, payload: dict, status: int = 200) -> None:
        body = json_bytes(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_page(self) -> None:
        body = PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_image(self, name: str) -> None:
        name = Path(unquote(name)).name
        path = LIVE / name
        if path.suffix.lower() != ".png" or not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_asset(self, name: str) -> None:
        name = Path(unquote(name)).name
        path = ASSETS / name
        if path.suffix.lower() != ".png" or not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "max-age=3600")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.send_page()
            return
        if parsed.path.startswith("/generated/"):
            self.send_image(parsed.path.removeprefix("/generated/"))
            return
        if parsed.path.startswith("/assets/"):
            self.send_asset(parsed.path.removeprefix("/assets/"))
            return
        if parsed.path == "/health":
            self.send_json({"ok": True})
            return
        if parsed.path == "/api/write":
            self.write_api(parse_qs(parsed.query))
            return
        if parsed.path == "/api/read":
            self.read_api(parse_qs(parsed.query))
            return
        self.send_error(404)

    def write_api(self, query: dict) -> None:
        try:
            odors = parse_odors(query.get("odors", ["fruity"]))
            count = max(1, min(6, int(query.get("count", ["3"])[0])))
            seed = int(query.get("seed", ["7"])[0])
            with LOCK:
                rows = write_request(odors, count, seed, 1.0, 1.0)
            path = LIVE / f"write-{uuid4().hex}.png"
            save_write_card(odors, rows, path, header=False)
            self.send_json(
                {
                    "request": odors,
                    "image": f"/generated/{path.name}",
                    "rows": [
                        {
                            "index": index + 1,
                            "smiles": row["smiles"],
                            "formula": row["formula"],
                            "weight": round(row["weight"], 1),
                            "copy": row["copy"],
                        }
                        for index, row in enumerate(rows)
                    ],
                }
            )
        except (SystemExit, Exception) as error:
            self.send_json({"error": str(error)}, 400)

    def read_api(self, query: dict) -> None:
        try:
            smiles = query.get("smiles", [""])[0].strip()
            if not smiles:
                raise ValueError("Give a SMILES string.")
            top = max(1, min(12, int(query.get("top", ["8"])[0])))
            with LOCK:
                found, molecule, rows, known = read_request(smiles, top)
            path = LIVE / f"molecule-{uuid4().hex}.png"
            Draw.MolToImage(molecule, size=(540, 430)).save(path)
            self.send_json(
                {
                    "smiles": found,
                    "known": sorted(known),
                    "image": f"/generated/{path.name}",
                    "rows": [
                        {
                            "odor": row["odor"],
                            "score": round(row["score"], 4),
                            "known": row["known"],
                        }
                        for row in rows
                    ],
                }
            )
        except (SystemExit, Exception) as error:
            self.send_json({"error": str(error)}, 400)

    def log_message(self, format: str, *args) -> None:
        print(f"{self.address_string()} - {format % args}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the live DeepSniffing demo.")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--open", action="store_true", help="open the page in the browser")
    arguments = parser.parse_args()
    LIVE.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(LIVE)
    LIVE.mkdir(parents=True)
    server = ThreadingHTTPServer((arguments.host, arguments.port), Handler)
    address = f"http://{arguments.host}:{arguments.port}"
    print(f"DeepSniffing demo: {address}")
    if arguments.open:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
