from sklearn.datasets import load_iris

if __name__ == "__main__":
    df = load_iris(as_frame=True).frame
    df = df.drop(columns=["petal length (cm)", "petal width (cm)"])
    df.to_csv("data/raw/data.csv", index=False)
    print(f"v2 saved: {df.shape}")
