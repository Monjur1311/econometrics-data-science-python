from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "dataJC.csv"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = ROOT / "figures"

COVARIATES = ['assignment', 'female', 'age', 'white', 'black', 'hispanic', 'educ', 'educmis', 'geddegree', 'hsdegree', 'english', 'cohabmarried', 'haschild', 'everwkd', 'mwearn', 'hhsize', 'hhsizemis', 'educmum', 'educmummis', 'educdad', 'educdadmis', 'welfarechild', 'welfarechildmis', 'health', 'healthmis', 'smoke', 'smokemis', 'alcohol', 'alcoholmis']

def load_job_corps():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing {DATA_PATH}. Put dataJC.csv in the data/ folder."
        )
    return pd.read_csv(DATA_PATH, na_values=".")
