import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_auc_score
import os 

#config the settings 
TOP_FEATURES = 27
SEED = 42
N_JOBS = min(6, os.cpu_count() or 1)

print("Available logical CPUs:", os.cpu_count())
print("Parallel workers:", N_JOBS)

#   model seletion 
models = {
     "Logistic Regression": LogisticRegression( max_iter=5000, class_weight="balanced" ),
     "SVM": SVC(class_weight="balanced"),
     "Random Forest": RandomForestClassifier( n_estimators=300,  class_weight="balanced", random_state=SEED, n_jobs=1),
     "Gradient Boosting": GradientBoostingClassifier( random_state=SEED),
     "KNN": KNeighborsClassifier()}


# testing values for each model
parameters = {
    "Logistic Regression": {"model__C": [0.01, 0.1, 1]},
    "SVM": {"model__C": [0.1, 1, 10]},
    "Random Forest": {"model__min_samples_leaf": [1, 5, 20]},
    "Gradient Boosting": {"model__max_depth": [1, 2, 3]},
    "KNN": {"model__n_neighbors": [5, 15, 31]}}

#loading features from the csv file 

df = pd.read_csv("all_features.csv")
df = df.replace([np.inf, -np.inf], np.nan)
feature_names = [c for c in df.columns if c not in ["machine_id", "label", "file", "channel"]]


#indavigual channel data 

wide = df.pivot(index=["machine_id", "label", "file"],  columns="channel",  values=feature_names)

tables = {}

# Individual microphones
for ch in sorted(df["channel"].unique()): tables[f"channel_{ch}"] = wide.xs(ch, axis=1, level="channel")

# Average microphone features
grouped = df.groupby(["machine_id", "label", "file"])[feature_names]

mean_features = grouped.mean().loc[wide.index]
spread_features = grouped.std().loc[wide.index]

tables["mean"] = mean_features

tables["mean+spread"] = mean_features.join( spread_features,rsuffix="_spread")

# All microphones together
all_channels = wide.copy()

all_channels.columns = [ f"channel_{ch}_{feature}" for feature, ch in wide.columns]
tables["all"] = all_channels


#labels and machine id 

information = wide.index.to_frame(index=False)
y = information["label"].to_numpy()
machine_ids = information["machine_id"].to_numpy()


#cross validation (inner (out of 3 , 2 are trained 1 is tested) and outer ( 1 id is left out while inner cv occurs and is used as test)


outer_cv = LeaveOneGroupOut()
inner_cv = LeaveOneGroupOut()

all_results = []
best_results = []
selected_features = []

#training and testing 

for fold_no, (train, test) in enumerate(outer_cv.split(y, y, machine_ids), start=1):

    test_machine = machine_ids[test][0]

    print("\nTesting machine:", test_machine)

    best_score = -1
    best_result = None
    best_features = []

    # Trying every channel option
    for channel_name, X in tables.items():

        # Trying every ML algorithm
        for model_name, model in models.items():

            # Preparing the ML pipeline
            pipeline = Pipeline([
                ("imputer", SimpleImputer()),
                ("scaler", StandardScaler()),
                ("feature_selection", 
                    SelectFromModel(
                    RandomForestClassifier( n_estimators=100,random_state=SEED, n_jobs=1),
                    threshold=-np.inf,
                    max_features=min(TOP_FEATURES, X.shape[1]))),

                ("model", model)])

            # Finding the best model settings using training machines
            search = GridSearchCV(
                pipeline,
                parameters[model_name],
                cv=inner_cv,
                scoring="roc_auc",
                n_jobs=N_JOBS,
                pre_dispatch=N_JOBS,
                verbose=1)

            search.fit(
                X.iloc[train],
                y[train],
                groups=machine_ids[train])

            # Testing on the unseen machine
            trained_model = search.best_estimator_

            if hasattr(trained_model, "predict_proba"):
                predictions = trained_model.predict_proba(
                    X.iloc[test])[:, 1]
            else:
                predictions = trained_model.decision_function(
                    X.iloc[test])

            test_score = roc_auc_score(
                y[test], predictions)

            cv_score = search.best_score_

            # Saving the experiment
            current_features = X.columns[trained_model.named_steps["feature_selection" ].get_support()].tolist()

           
            result = {
                "fold": fold_no,
                "machine_id": test_machine,
                "channels": channel_name,
                "model": model_name,
                "cv_auc": cv_score,
                "test_auc": test_score,
                "best_params": str(search.best_params_),
                "selected_features": str(current_features)}
            all_results.append(result)

            # saving the best combination for this machine
            if cv_score > best_score:
                best_score = cv_score
                best_result = result
                best_features = current_features

    best_results.append(best_result)
    selected_features.extend(best_features)

    print("Best model:", best_result)

#saving everything into a csv 

results_df = pd.DataFrame(all_results)
best_df = pd.DataFrame(best_results)

results_df.to_csv("results.csv", index=False)
best_df.to_csv("chosen_results.csv", index=False)


#showing the results

print("\nAVERAGE RESULTS")
print(results_df.groupby(["channels", "model"])[["cv_auc", "test_auc"]].mean().round(3))

print("\nBEST MODEL FOR EACH MACHINE")
print(best_df.to_string(index=False))

print("\nOVERALL AUC:")
print(best_df["test_auc"].mean().round(3))

#most important/high weightage features 

print("\nTOP 15 FEATURES")
print(pd.Series(selected_features).value_counts().head(15))
