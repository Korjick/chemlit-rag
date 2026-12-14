"""Загрузка ChemLit-QA (MIT, LIAC EPFL) с GitHub."""
import ast

import httpx
import pandas as pd

from chemlit import config


def download():
    config.RAW.mkdir(parents=True, exist_ok=True)
    for split, name in config.SPLITS.items():
        path = config.RAW / f"{split}.csv"
        if path.exists():
            continue
        response = httpx.get(config.DATASET_URL.format(name=name), follow_redirects=True, timeout=120)
        response.raise_for_status()
        path.write_bytes(response.content)
        print(f"{split}: {len(response.content) / 1e6:.1f} MB -> {path}")


def load(split: str) -> pd.DataFrame:
    frame = pd.read_csv(config.RAW / f"{split}.csv")
    frame["similar_chunks"] = frame["similar_chunks"].map(ast.literal_eval)
    return frame


def main():
    download()
    for split in config.SPLITS:
        frame = load(split)
        print(f"{split}: {len(frame)} rows, {frame['chunk'].nunique()} unique chunks")


if __name__ == "__main__":
    main()
