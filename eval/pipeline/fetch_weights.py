"""Put every Tier 1 model file where the configs in ml/configs/ expect it, checked by md5.

* DMCount ``finetune_e4.pth`` and Model C ``model_c_best.pt``: private Kaggle files of the
  account ``ahmar004``, downloaded with the kaggle CLI (``pip install kaggle``, then an API token
  in ``~/.kaggle/kaggle.json`` or ``KAGGLE_USERNAME`` / ``KAGGLE_KEY``). The token's account must
  own them or be a collaborator on them. Without the CLI or a token, the script prints the two
  pages to download from in a browser, and where to put each file.
* Model B: the authors' code (``up-count/uav-dot`` at ``UAV_DOT_COMMIT``) cloned into
  ``ml/third_party/uav-dot`` and their checkpoint from Google Drive (``pip install gdown``).
  Its MiT b2 encoder (94 MB) is downloaded by torch on the first build of the points module.
* D (flow), E (tracks) and geometry have no weights.

    python eval/pipeline/fetch_weights.py            # fetch what is missing
    python eval/pipeline/fetch_weights.py --check    # only report what is there

A file that is present with the right md5 is left alone, so running it again is safe.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# (kind, Kaggle ref, file inside it, path in the repo, md5). The GitHub release "tier1-models"
# named in older docs was never created; Kaggle holds the only copies.
KAGGLE = [
    ("dataset", "ahmar004/sentinel-dmcount-ckpt", "best.pth",
     "data/weights/dmcount/finetune_e4.pth", "725694bafc292950a0c62ac43d855d22"),
    ("kernel", "ahmar004/sentinel-infra-train", "run/weights/best.pt",
     "data/weights/yolo26/model_c_best.pt", "12213bdea884c2f7413ea53456be259d"),
]
PAGES = {"dataset": "https://www.kaggle.com/datasets/{ref}",
         "kernel": "https://www.kaggle.com/code/{ref}/output"}
UAV_DOT_URL = "https://github.com/up-count/uav-dot"
UAV_DOT_COMMIT = "a6d3664"
UAV_DOT_DIR = "ml/third_party/uav-dot"
B_CKPT = ("ml/third_party/uav-dot/checkpoints/dot_pd_dronecrowd_51.00.ckpt",
          "1wYa01jGYfrAun3SfxuWzcKAni3hzBOMV", "fcf6762ad393717741ffc7e6c467f021")


def md5(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def ok(path: Path, want: str) -> bool:
    return path.is_file() and md5(path) == want


def run(*cmd: str) -> None:
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True)


def browser_help(missing: list[tuple]) -> str:
    lines = ["Download these in a browser signed in to Kaggle as the owner or a collaborator,",
             "put each file at the path shown, then run this script with --check:"]
    for kind, ref, inner, dest, want in missing:
        lines.append(f"  {PAGES[kind].format(ref=ref)}  file {inner}  ->  {dest}  (md5 {want})")
    lines.append("(Chrome may save a .pt or .pth as .zip: a torch file is a zip archive; just "
                 "rename it.)")
    return "\n".join(lines)


def _pick(folder: Path, inner: str) -> Path | None:
    """The downloaded file: as is, or unpacked from the zip the CLI may wrap it in."""
    name = Path(inner).name
    for hit in (folder / inner, folder / name):
        if hit.is_file():
            return hit
    for z in folder.glob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            names = zf.namelist()
            match = [n for n in names if n == inner or n.endswith("/" + inner) or n == name]
            if match:
                zf.extract(match[0], folder)
                return folder / match[0]
            if any(n.endswith("/data.pkl") for n in names):  # the torch file itself, renamed
                return z
    return None


def fetch_kaggle(kind: str, ref: str, inner: str, dest: Path, want: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        if kind == "dataset":
            run("kaggle", "datasets", "download", ref, "-f", inner, "-p", tmp)
        else:  # notebook output: the CLI downloads all of it
            run("kaggle", "kernels", "output", ref, "-p", tmp)
        got = _pick(Path(tmp), inner)
        if got is None:
            sys.exit(f"{ref}: {inner} not found in the download")
        if md5(got) != want:
            sys.exit(f"{ref}/{inner}: md5 {md5(got)} is not {want}; Kaggle holds another version")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(got, dest)


def fetch_uav_dot() -> None:
    code = REPO / UAV_DOT_DIR
    if not (code / ".git").is_dir() and not code.is_dir():
        run("git", "clone", UAV_DOT_URL, str(code))
    if (code / ".git").is_dir():
        run("git", "-C", str(code), "checkout", "--quiet", UAV_DOT_COMMIT)
    path, drive_id, want = B_CKPT
    dest = REPO / path
    if ok(dest, want):
        return
    try:
        import gdown
    except ImportError:
        sys.exit("pip install gdown (downloads Model B's checkpoint from Google Drive)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    gdown.download(id=drive_id, output=str(dest), quiet=False)
    if not ok(dest, want):
        sys.exit(f"{dest}: md5 does not match {want}; delete it and try again")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="only report, download nothing")
    a = ap.parse_args()

    files = [(REPO / dest, want) for *_, dest, want in KAGGLE]
    files.append((REPO / B_CKPT[0], B_CKPT[2]))
    if a.check:
        missing = 0
        for path, want in files:
            state = "ok" if ok(path, want) else ("wrong md5" if path.is_file() else "missing")
            missing += state != "ok"
            print(f"{state:9} {path.relative_to(REPO).as_posix()}")
        sys.exit(1 if missing else 0)

    fetch_uav_dot()  # public: fetched even when the Kaggle files below cannot be
    missing = [k for k in KAGGLE if not ok(REPO / k[3], k[4])]
    if missing and shutil.which("kaggle") is None:
        sys.exit("the kaggle CLI is not installed (pip install kaggle).\n" + browser_help(missing))
    for kind, ref, inner, dest, want in missing:
        try:
            fetch_kaggle(kind, ref, inner, REPO / dest, want)
        except subprocess.CalledProcessError:
            sys.exit(f"kaggle could not download {ref} (no API token, or this account has no "
                     f"access).\n" + browser_help(missing))
    print("all Tier 1 weights are in place")


if __name__ == "__main__":
    main()
