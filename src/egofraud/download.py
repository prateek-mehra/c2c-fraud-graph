"""Fetch the two SNAP signed networks into data/raw/ (about 0.5 MB in total)."""
import urllib.request

from egofraud.data import DATASETS, RAW, URL


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for fname in DATASETS.values():
        dest = RAW / fname
        if dest.exists():
            print(f"have {dest.name}")
            continue
        print(f"downloading {fname}")
        urllib.request.urlretrieve(URL.format(fname), dest)


if __name__ == "__main__":
    main()
