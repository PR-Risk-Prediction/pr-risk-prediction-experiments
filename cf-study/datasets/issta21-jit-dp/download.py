"""Download the official ISSTA'21 preprocessed artifact and extract DeepJIT RQ1 data."""
import argparse
import shutil
import tarfile
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
DRIVE_ID = "1XvrxRjWAYo3qQY4x75nbT4PoYqlTISLJ"
PROJECTS = ("qt", "openstack")


def required_files():
    return {
        Path(project, f"cv{fold}", "deepjit", f"{project}_{name}.pkl")
        for project in PROJECTS for fold in range(5)
        for name in ("train", "test", "train_raw", "test_raw", "dict")
    }


def extract(archive, destination):
    required = required_files()
    found = set()
    destination.mkdir(parents=True, exist_ok=True)
    # Stream the large archive: copy only exact known DeepJIT file names. Never
    # extract arbitrary paths, symbolic links, raw repositories or other models.
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            parts = PurePosixPath(member.name).parts
            if not member.isfile() or len(parts) < 4:
                continue
            relative = Path(*parts[-4:])
            if relative not in required:
                continue
            if relative in found:
                raise ValueError(f"Duplicate archive member: {member.name}")
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".pkl.part")
            with tar.extractfile(member) as source, temporary.open("wb") as out:
                shutil.copyfileobj(source, out)
            if temporary.stat().st_size != member.size:
                raise OSError(f"Incomplete extraction: {member.name}")
            temporary.replace(target)
            found.add(relative)
    if required != found:
        raise RuntimeError("Archive missing expected RQ1 files:\n" + "\n".join(map(str, sorted(required - found))))
    print(f"Extracted {len(found)} official files into {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, default=Path.home() / "HDD_G2/cf-study/datasets/issta21-jit-dp/datasets.tar.gz"
    )
    parser.add_argument("--data-dir", type=Path, default=HERE / "data")
    args = parser.parse_args()
    archive = args.archive.expanduser().resolve()
    if not archive.exists():
        if (
            archive == (Path.home() / "HDD_G2/cf-study/datasets/issta21-jit-dp/datasets.tar.gz").resolve()
            and not (Path.home() / "HDD_G2").is_dir()
        ):
            parser.error("~/HDD_G2 does not exist; specify --archive on this machine")
        import gdown
        archive.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading official artifact to {archive}", flush=True)
        result = gdown.download(id=DRIVE_ID, output=str(archive), quiet=False, resume=True)
        if not result or not archive.is_file():
            raise RuntimeError("Download failed. Get datasets.tar.gz from the link in README.md and pass --archive.")
    extract(archive, args.data_dir.expanduser().resolve())


if __name__ == "__main__":
    main()
