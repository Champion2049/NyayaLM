"""Put the released NyayaLM weights where the demo expects them, checking SHA-256 checksums.

  python src/install_weights.py                 # download the release with the GitHub CLI (gh), then install
  python src/install_weights.py <folder>        # install files you already downloaded into <folder>

Files and where they go:
  nyayalm-110m-2k.pt  -> runs/export/nyayalm-110m-2k.pt   base model after context extension (Draft/Ask/Look inside)
  nyayalm-rr.pt       -> runs/ft/rr/model.pt              rhetorical roles
  nyayalm-lner.pt     -> runs/ft/lner/model.pt            legal entities
  nyayalm-lsi.pt      -> runs/ft/lsi/model.pt             IPC sections
  nyayalm-summ.pt     -> runs/ft/summ/model.pt            headnotes
"""
import hashlib
import os
import shutil
import subprocess
import sys

REPO, TAG = "Champion2049/NyayaLM", "v1.0"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PLACES = {
    "nyayalm-110m-2k.pt": "runs/export/nyayalm-110m-2k.pt",
    "nyayalm-rr.pt": "runs/ft/rr/model.pt",
    "nyayalm-lner.pt": "runs/ft/lner/model.pt",
    "nyayalm-lsi.pt": "runs/ft/lsi/model.pt",
    "nyayalm-summ.pt": "runs/ft/summ/model.pt",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "runs", "release")
    if len(sys.argv) == 1:
        os.makedirs(src, exist_ok=True)
        print(f"downloading release {TAG} of {REPO} into {src} (needs the GitHub CLI, signed in with access)")
        subprocess.run(["gh", "release", "download", TAG, "-R", REPO, "-D", src, "--skip-existing"], check=True)
    sums = {}
    sums_file = os.path.join(src, "SHA256SUMS.txt")
    if os.path.exists(sums_file):
        for line in open(sums_file, encoding="utf-8"):
            if line.strip():
                digest, name = line.split()
                sums[name.lstrip("*")] = digest
    for name, rel in PLACES.items():
        f = os.path.join(src, name)
        if not os.path.exists(f):
            raise SystemExit(f"missing {f}")
        if name in sums and sha256(f) != sums[name]:
            raise SystemExit(f"checksum mismatch for {name}: download it again")
        dst = os.path.join(ROOT, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        # skip when dst is already this file (same path or a hard link): copying onto itself would truncate it
        if not (os.path.exists(dst) and os.path.samefile(f, dst)):
            shutil.copyfile(f, dst)
        print(f"ok  {name} -> {rel}" + ("" if name in sums else "  (no checksum file; not verified)"))
    print("done: run  python demo/app.py")


if __name__ == "__main__":
    main()
