from findsent.config import RAW_DIR, SEED, PROCESSED_DIR
from urllib import request
import zipfile
import pandas as pd
from sklearn.model_selection import train_test_split

DATASET = "https://huggingface.co/datasets/takala/financial_phrasebank/resolve/main/data/FinancialPhraseBank-v1.0.zip"
FINANCIAL_FILE = "FinancialPhraseBank-v1.0"


def download_raw():
    folder = RAW_DIR / FINANCIAL_FILE

    if any(folder.glob("*.txt")):
        return

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    zip_path = RAW_DIR / f"{FINANCIAL_FILE}.zip"
    request.urlretrieve(DATASET, zip_path)

    with zipfile.ZipFile(zip_path) as zip:
        zip.extractall(RAW_DIR)


def load_phrase(percent: str) -> pd.DataFrame:
    # 1. download file raw nếu chưa có
    download_raw()
    path = RAW_DIR / FINANCIAL_FILE / f"Sentences_{percent}Agree.txt"
    lines = path.read_text(encoding="latin-1").splitlines()
    rows = [line.rsplit("@", 1) for line in lines]
    df = pd.DataFrame(rows, columns=["text", "label"])
    return df


def split_save(df: pd.DataFrame):
    dataframe = df.drop_duplicates()
    dataframe = dataframe.drop_duplicates(subset="text", keep=False)

    train, rest = train_test_split(
        dataframe, test_size=0.2, stratify=dataframe["label"], random_state=SEED
    )
    val, test = train_test_split(
        rest, test_size=0.5, stratify=rest["label"], random_state=SEED
    )
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    val.to_csv(PROCESSED_DIR / "val.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test.csv", index=False)
