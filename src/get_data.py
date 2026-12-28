from sklearn.datasets import load_iris

if __name__ == "__main__":
    df = load_iris(as_frame=True).frame                
    df.to_csv("data/raw/data.csv", index=False)
    print(f"v1 saved: {df.shape}")
