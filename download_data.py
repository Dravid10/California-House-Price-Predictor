"""Downloads the California housing dataset (1990 census) into data/housing.csv.

This is the version with the `ocean_proximity` column and missing values in
`total_bedrooms`, from Aurélien Géron's Hands-On ML repo. The sklearn version
(`fetch_california_housing`) is already cleaned, and I wanted to do the cleaning myself.
"""

import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"
OUT = Path(__file__).parent / "data" / "housing.csv"

if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    if OUT.exists():
        print("already downloaded")
    else:
        urllib.request.urlretrieve(URL, OUT)
        print(f"saved {OUT}")
