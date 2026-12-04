from read_data import data
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from time import perf_counter
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

train = data[data["year"] < 2010]
test = data[data["year"] >= 2010]

print("Počet hráčov na tréning:", len(train))
print("Počet hráčov na test:", len(test))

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

print("Tréning po prevode:", X_train_ready.shape)
print("Test po prevode:", X_test_ready.shape)

tree = DecisionTreeClassifier(max_depth=4, random_state=42)
start = perf_counter()
tree.fit(X_train_ready, y_train)
training_time = perf_counter() - start

#testing
feature_names = list(preprocessor.get_feature_names_out())
print(export_text(tree, feature_names=feature_names))

start = perf_counter()
y_pred = tree.predict(X_test_ready)
prediction_time = perf_counter() - start
correct = (y_pred == y_test).sum()

print(f"Správne predikcie: {correct} z {len(y_test)}")
print(f"Accuracy: {correct / len(y_test):.2%}")

matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])
tn, fp, fn, tp = matrix.ravel()
print(f"TN = {tn}, FP = {fp}, FN = {fn}, TP = {tp}")

print(f"Čas tréningu stromu: {training_time:.6f} s")
print(f"Čas predikcie pre {len(y_test)} hráčov: {prediction_time:.6f} s")

############################################################################
############################################################################
#                          Forest neurone module                           #
############################################################################
############################################################################

forest = RandomForestClassifier(
    n_estimators=100,
    max_depth=4,
    max_features= None,
    random_state=42
)

start = perf_counter()
forest.fit(X_train_ready, y_train)
forest_training_time = perf_counter() - start

print(f"Počet natrénovaných stromov: {len(forest.estimators_)}")
print(f"Čas tréningu lesa: {forest_training_time:.6f} s")

#testing
start = perf_counter()
forest_pred = forest.predict(X_test_ready)
forest_prediction_time = perf_counter() - start

forest_correct = (forest_pred == y_test).sum()
tn, fp, fn, tp = confusion_matrix(y_test, forest_pred, labels=[0, 1]).ravel()

print(f"Správne predikcie lesa: {forest_correct} z {len(y_test)}")
print(f"Accuracy lesa: {forest_correct / len(y_test):.2%}")
print(f"TN = {tn}, FP = {fp}, FN = {fn}, TP = {tp}")
print(f"Čas predikcie lesa: {forest_prediction_time:.6f} s")

different_predictions = (y_pred != forest_pred).sum()
print(f"Počet hráčov, pri ktorých sa strom a les nezhodli: {different_predictions}")

#############################################################################
#############################################################################
#                          Logistic regression module                       #
#############################################################################
#############################################################################

regression_preprocessor = ColumnTransformer([
    ("numbers", StandardScaler(), ["year", "overall_pick"]),
    ("categories", OneHotEncoder(handle_unknown="ignore"), category_columns),
])

X_train_reg = regression_preprocessor.fit_transform(X_train)
X_test_reg = regression_preprocessor.transform(X_test)

print("Tréning pre regresiu:", X_train_reg.shape)
print("Test pre regresiu:", X_test_reg.shape)

regression = LogisticRegression(max_iter=1000)

start = perf_counter()
regression.fit(X_train_reg, y_train)
regression_training_time = perf_counter() - start

print(f"Čas tréningu regresie: {regression_training_time:.6f} s")
print(f"Počet iterácií: {regression.n_iter_[0]}")

first_player = X_test_reg[0:1]
probabilities = regression.predict_proba(first_player)

print("Poradie draftu:", X_test["overall_pick"].iloc[0])
print(f"Šanca na menej ako 100 zápasov: {probabilities[0, 0]:.1%}")
print(f"Šanca na aspoň 100 zápasov: {probabilities[0, 1]:.1%}")
print("Predikcia modelu:", regression.predict(first_player)[0])
print("Skutočný výsledok:", y_test.iloc[0])

start = perf_counter()
regression_pred = regression.predict(X_test_reg)
regression_prediction_time = perf_counter() - start

regression_correct = (regression_pred == y_test).sum()
matrix = confusion_matrix(y_test, regression_pred, labels=[0, 1])
tn, fp, fn, tp = matrix.ravel()

print(f"Správne predikcie regresie: {regression_correct} z {len(y_test)}")
print(f"Accuracy regresie: {regression_correct / len(y_test):.2%}")
print(f"TN = {tn}, FP = {fp}, FN = {fn}, TP = {tp}")
print(f"Čas predikcie regresie: {regression_prediction_time:.6f} s")