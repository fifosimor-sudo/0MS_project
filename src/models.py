from read_data import data, project_dir
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, recall_score, precision_score, balanced_accuracy_score, f1_score
from time import perf_counter
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import pandas as pd
from statistics import median

file_results = open(project_dir / "model_results.txt", "w", encoding = "utf-8")

# every training and prediction is repeated 10 times and the median time is used
repeats = 10

# this function runs 10 times, returns its result and  the median time in milliseconds
def measure_time(function):
    times = []
    for idx in range(repeats):
        start = perf_counter()
        result = function()
        times.append(perf_counter() - start)
    return result, median(times) * 1000

train = data[data["year"] < 2005]
test = data[data["year"] >= 2005]

features = ["year", "overall_pick", "team", "nationality", "position", "league"]

X_train = train[features]
y_train = train["target"]

X_test = test[features]
y_test = test["target"]

category_columns = ["team", "nationality", "position", "league"]

preprocessor = ColumnTransformer(
    [("categories", OneHotEncoder(handle_unknown="ignore"), category_columns)],
    remainder="passthrough"
)

X_train_ready = preprocessor.fit_transform(X_train)
X_test_ready = preprocessor.transform(X_test)

file_results.write("DATA FOR MODELS\n")
file_results.write(f"Train (drafts before 2005): {len(train)} players\n")
file_results.write(f"Test (drafts from 2005 to 2014): {len(test)} players\n")
file_results.write(f"Players in test who played at least 100 games: {y_test.sum()}\n")
file_results.write(f"Accuracy of model that always predicts 0: {1 - y_test.mean():.2%}\n")
file_results.write(f"Train after one-hot encoding: {X_train_ready.shape}\n")
file_results.write(f"Test after one-hot encoding: {X_test_ready.shape}\n\n")

#################
# DECISION TREE #
#################

tree = DecisionTreeClassifier(max_depth=4, random_state=42, class_weight="balanced")
idx, training_time = measure_time(lambda: tree.fit(X_train_ready, y_train))

y_pred, prediction_time = measure_time(lambda: tree.predict(X_test_ready))
correct = (y_pred == y_test).sum()
tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

recall = recall_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
balanced_accuracy = balanced_accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

file_results.write("DECISION TREE\n")
file_results.write(f"Correct predictions: {correct} of {len(y_test)}\n")
file_results.write(f"Accuracy: {correct / len(y_test):.2%}\n")
file_results.write(f"Recall score: {recall:.2%}\n")
file_results.write(f"Precision score: {precision:.2%}\n")
file_results.write(f"Balanced accuracy score: {balanced_accuracy:.2%}\n")
file_results.write(f"F1 score: {f1:.3f}\n")
file_results.write(f"TN = {tn}, FP = {fp}, FN = {fn}, TP = {tp}\n")
file_results.write(f"Training time: {training_time:.3f} ms\n")
file_results.write(f"Prediction time: {prediction_time:.3f} ms\n\n")

tree_row = ["Decision tree", correct / len(y_test), recall, precision, balanced_accuracy, f1, tn, fp, fn, tp, training_time, prediction_time]

#################
# RANDOM FOREST #
#################

forest = RandomForestClassifier(
    n_estimators=100,
    min_samples_leaf=5,
    max_features= "sqrt",
    class_weight="balanced",
    random_state=42
)

idx, forest_training_time = measure_time(lambda: forest.fit(X_train_ready, y_train))

forest_pred, forest_prediction_time = measure_time(lambda: forest.predict(X_test_ready))
forest_correct = (forest_pred == y_test).sum()
tn, fp, fn, tp = confusion_matrix(y_test, forest_pred, labels=[0, 1]).ravel()

forest_recall = recall_score(y_test, forest_pred)
forest_precision = precision_score(y_test, forest_pred)
forest_balanced_accuracy = balanced_accuracy_score(y_test, forest_pred)
forest_f1 = f1_score(y_test, forest_pred)

file_results.write("RANDOM FOREST\n")
file_results.write(f"Number of trees: {len(forest.estimators_)}\n")
file_results.write(f"Correct predictions: {forest_correct} of {len(y_test)}\n")
file_results.write(f"Accuracy: {forest_correct / len(y_test):.2%}\n")
file_results.write(f"Recall score: {forest_recall:.2%}\n")
file_results.write(f"Precision score: {forest_precision:.2%}\n")
file_results.write(f"Balanced accuracy score: {forest_balanced_accuracy:.2%}\n")
file_results.write(f"F1 score: {forest_f1:.3f}\n")
file_results.write(f"TN = {tn}, FP = {fp}, FN = {fn}, TP = {tp}\n")
file_results.write(f"Training time: {forest_training_time:.3f} ms\n")
file_results.write(f"Prediction time: {forest_prediction_time:.3f} ms\n")
file_results.write(f"Players where tree and forest disagree: {(y_pred != forest_pred).sum()}\n\n")

forest_row = ["Random forest", forest_correct / len(y_test), forest_recall, forest_precision, forest_balanced_accuracy, forest_f1, tn, fp, fn, tp, forest_training_time, forest_prediction_time]

#######################
# LOGISTIC REGRESSION #
#######################

regression_preprocessor = ColumnTransformer([
    ("numbers", StandardScaler(), ["overall_pick"]),
    ("categories", OneHotEncoder(handle_unknown="ignore"), category_columns),
])

X_train_reg = regression_preprocessor.fit_transform(X_train)
X_test_reg = regression_preprocessor.transform(X_test)

regression = LogisticRegression(max_iter=1000, class_weight="balanced")

idx, regression_training_time = measure_time(lambda: regression.fit(X_train_reg, y_train))

regression_pred, regression_prediction_time = measure_time(lambda: regression.predict(X_test_reg))

regression_correct = (regression_pred == y_test).sum()
tn, fp, fn, tp = confusion_matrix(y_test, regression_pred, labels=[0, 1]).ravel()

regression_recall = recall_score(y_test, regression_pred)
regression_precision = precision_score(y_test, regression_pred)
regression_balanced_accuracy = balanced_accuracy_score(y_test, regression_pred)
regression_f1 = f1_score(y_test, regression_pred)

file_results.write("LOGISTIC REGRESSION\n")
file_results.write(f"Number of iterations: {regression.n_iter_[0]}\n")
file_results.write(f"Correct predictions: {regression_correct} of {len(y_test)}\n")
file_results.write(f"Accuracy: {regression_correct / len(y_test):.2%}\n")
file_results.write(f"Recall score: {regression_recall:.2%}\n")
file_results.write(f"Precision score: {regression_precision:.2%}\n")
file_results.write(f"Balanced accuracy score: {regression_balanced_accuracy:.2%}\n")
file_results.write(f"F1 score: {regression_f1:.3f}\n")
file_results.write(f"TN = {tn}, FP = {fp}, FN = {fn}, TP = {tp}\n")
file_results.write(f"Training time: {regression_training_time:.3f} ms\n")
file_results.write(f"Prediction time: {regression_prediction_time:.3f} ms\n\n")

regression_row = ["Logistic regression", regression_correct / len(y_test), regression_recall, regression_precision, regression_balanced_accuracy, regression_f1, tn, fp, fn, tp, regression_training_time, regression_prediction_time]

# example of one player - probability from logistic regression
first_player = X_test_reg[0:1]
probabilities = regression.predict_proba(first_player)

file_results.write("EXAMPLE - FIRST PLAYER IN TEST (logistic regression)\n")
file_results.write(f"Overall pick: {X_test['overall_pick'].iloc[0]}\n")
file_results.write(f"Chance to play less than 100 games: {probabilities[0, 0]:.1%}\n")
file_results.write(f"Chance to play at least 100 games: {probabilities[0, 1]:.1%}\n")
file_results.write(f"Prediction: {regression.predict(first_player)[0]}, real result: {y_test.iloc[0]}\n\n")

###########
# SUMMARY #
###########

# for comparison we added model that always predicts 0
baseline_row = ["Always 0", 1 - y_test.mean(), 0.0, 0.0, 0.5, 0.0, len(y_test) - y_test.sum(), 0, y_test.sum(), 0, 0.0, 0.0]

summary = pd.DataFrame(
    [tree_row, forest_row, regression_row, baseline_row],
    columns=["model", "accuracy", "recall", "precision", "balanced accuracy", "F1", "TN", "FP", "FN", "TP", "train [ms]", "predict [ms]"]
)
file_results.write("SUMMARY\n")
file_results.write(summary.round(3).to_string(index=False) + "\n\n")

file_results.write("DECISION TREE RULES\n")
file_results.write(export_text(tree, feature_names=list(preprocessor.get_feature_names_out())))

file_results.close()

print("Models were trained and tested (decision tree, random forest, logistic regression).")
print(f"  - results and comparison of models: {project_dir / 'model_results.txt'}")
