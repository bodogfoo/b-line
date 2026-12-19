import argparse, hashlib, json, subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("data", type=Path)
parser.add_argument("variant", choices=["native", "reference", "adapter", "draft"])
parser.add_argument("--download", action="store_true")
args = parser.parse_args()
repo = {
    "draft": "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant",
    "native": "meta-models/Muse-Glimmer-1.5-30B-INT4",
    "reference": "meta-models/Muse-Glimmer-1.5-30B-GGUF",
    "adapter": "mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF",
}[args.variant]
entry = json.loads((root / "model-lock.json").read_text())[repo]
folder = args.data / ("int4" if args.variant == "native" else "draft" if args.variant=="draft" else "weights")
files = [
    n
    for n in entry["files"]
    if args.variant != "adapter" or n == "abliteration-lora.gguf"
]
if args.download:
    subprocess.run(
        [
            "hf",
            "download",
            repo,
            *([] if args.variant in ("native","draft") else files),
            "--revision",
            entry["revision"],
            "--local-dir",
            str(folder),
        ],
        check=True,
    )
for name in files:
    path = folder / name
    meta = entry["files"][name]
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if path.stat().st_size != meta["bytes"] or digest != meta["sha256"]:
        raise SystemExit("Invalid " + name)
    print(digest, name, flush=True)
