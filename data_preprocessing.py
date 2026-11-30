import pandas as pd
from sklearn.preprocessing import LabelEncoder

def get_cleaned_data():
    df = pd.read_csv("student-mat.csv", sep=";")
    df = df.drop_duplicates().dropna()
    
    df["Pass"] = (df["G3"] >= 10).astype(int)
    df["Parent_Edu"] = df["Medu"] + df["Fedu"]
    df["Total_Alcohol"] = df["Dalc"] + df["Walc"]
    
    df_encoded = df.copy()
    for col in df_encoded.select_dtypes(include=["object"]).columns:
        df_encoded[col] = LabelEncoder().fit_transform(df_encoded[col])
        
    return df, df_encoded

if __name__ == "__main__":
    raw_df, clean_df = get_cleaned_data()
    print("Data cleaned successfully!")
    print(f"Rows: {raw_df.shape}, Columns: {raw_df.shape}")
    print(raw_df[["G1", "G2", "G3", "Pass", "Parent_Edu"]].head())
