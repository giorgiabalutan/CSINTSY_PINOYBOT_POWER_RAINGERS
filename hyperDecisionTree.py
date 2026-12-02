import numpy as np
import pandas as pd
from scipy.stats import randint, loguniform
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.model_selection import RandomizedSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from enum import Enum

import feature_generator

# 1. Read and assign features and target from featured_dataset csv
feature_generator.processFinalDataset()

df = pd.read_csv("featured_dataset.csv")
# print(df.shape)
# print(df["label"].value_counts())

class CharSet(Enum):
    ALL = ["a","b","c","d","e","f","g","h","i","j","k","l","m","n","o","p","q","r","s","t","u","v","w","x","y","z"]
    REDUCED1 = ["c","f","k","p","q","s","t","x","z"]
    NONE = []
class ContextSet(Enum):
    ALL = ["prev_eng","prev_fil","prev_oth"]
    NO_OTH = ["prev_eng","prev_fil"]
    NONE = []


# features and label dataframes
# Select which features to feed into the ai
chosenCharSet = CharSet.ALL
chosenContextSet = ContextSet.NONE

features = ["adjacent_consonants","is_one_char","is_cap","vc_ratio","unlapi_cnt","gitlapi_cnt","hulapi_cnt"] # These features don't have other sets to choose from
features.extend(chosenCharSet.value)
features.extend(chosenContextSet.value)

X_df = df[features]
y_df = df["label"]

X = X_df.to_numpy()
y = y_df.to_numpy()

# Separate Test Data
X_temp, X_test, y_temp, y_test = train_test_split(X,y,random_state=67,test_size=0.15, stratify=y)
#Use Stratified Shuffle Split to get multiple sets of 70-15 train-validation data, from the remaining 85 slice.
sss = StratifiedShuffleSplit(n_splits = 5, test_size = (0.15/0.85), random_state=67)

criterionOptions = ["gini","entropy"]
class_weightOptions = [None, "balanced"]

#calculate the ccp range for ccp_alpha
lowerBounds, upperBounds = [], []
for crit in criterionOptions:
    for cw in class_weightOptions:
        for train_index, _ in sss.split(X_temp, y_temp):
            X_train, y_train = X_temp[train_index], y_temp[train_index]
            path = DecisionTreeClassifier(criterion=crit, class_weight=cw, random_state=67).cost_complexity_pruning_path(X_train, y_train)
            ccp_alphas = path.ccp_alphas
            #Drops the root only alpha
            ccp_alphas = ccp_alphas[:-1]
            #Drops 0 alphas
            ccp_alphas = ccp_alphas[ccp_alphas > 0]

            lowerBounds.append(ccp_alphas.min())
            upperBounds.append(ccp_alphas.max())

lowerBound = min(lowerBounds)
upperBound = max(upperBounds)

param_dist = {
    "criterion": ["gini", "entropy"],
    "min_samples_leaf": randint(1, 20),
    "ccp_alpha": loguniform(lowerBound, upperBound),
    "class_weight": [None, "balanced"]
}

#Use Randomized Search CV as cpp_alpha is a continues bound
search = RandomizedSearchCV(
    DecisionTreeClassifier(random_state=67),
    param_distributions=param_dist,
    cv=sss,
    scoring="f1_macro",
    refit=False,
    return_train_score=True,
    n_jobs=-1,
    random_state=67,
    verbose=1
)
search.fit(X_temp, y_temp)

print(search.best_params_)
print(search.best_score_)
print(search.best_index_)

results = pd.DataFrame(search.cv_results_)
params_df = pd.json_normalize(results["params"])
cols = ["params", "mean_train_score", "mean_test_score", "std_test_score", "rank_test_score"]

view = pd.concat([params_df, results[cols]],axis=1)
view["gap"] = view["mean_train_score"] - view["mean_test_score"]
view = view.sort_values("rank_test_score").head(20)


pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)

view["ccp_alpha"] = view["ccp_alpha"].map("{:.2e}".format)
print(view.to_string(index=False))

