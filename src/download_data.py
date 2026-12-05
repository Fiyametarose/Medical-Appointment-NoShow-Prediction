import argparse
from pathlib import Path

import kagglehub


def download(output_dir: Path) -> Path:
    downloaded = Path(kagglehub.dataset_download("joniarroba/noshowappointments"))
    source = downloaded / "KaggleV2-May-2016.csv"
    if not source.exists():
        raise FileNotFoundError(source)
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "KaggleV2-May-2016.csv"
    destination.write_bytes(source.read_bytes())
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw"),
    )
    args = parser.parse_args()
    print(download(args.output))
