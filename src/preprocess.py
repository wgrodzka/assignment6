from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

  
OUT = Path("data/processed")

if __name__ == "__main__":
    df = pd.read_csv("data/raw/data.csv")
    train, test = train_test_split(df, test_size=0.3, random_state=42, stratify=df["target"])
    cols = df.columns.drop("target")
    mu, sd = train[cols].mean(), train[cols].std()     
    OUT.mkdir(parents=True, exist_ok=True)
    for name, part in {"train": train, "test": test}.items():
        part = part.copy()
        part[cols] = (part[cols] - mu) / sd
        part.to_csv(OUT / f"{name}.csv", index=False, float_format="%.8f")
    print(f"train {train.shape}, test {test.shape}")
