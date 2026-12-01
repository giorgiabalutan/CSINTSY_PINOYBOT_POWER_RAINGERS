from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import numpy as np
import pandas as pd

# 1. Read and assign features and target from featured_dataset csv
df = pd.read_csv("featured_dataset.csv")

# features and label dataframes
X_df = df[["adjacent_consonants","is_one_char","is_cap","vc_ratio","panlapi_hit_count","a","b","c","d","e","f","g","h","i","j","k"
           ,"l","m","n","o","p","q","r","s","t","u","v","w","x","y","z"]]
y_df = df["label"]

X = X_df.to_numpy()
y = y_df.to_numpy()

