import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, r2_score
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def train_models(df, problem_type):

    df = df.dropna()

    if "text" in df.columns and "category" in df.columns:

        X = df["text"].astype(str)
        y = df["category"].astype(str)

        vectorizer = TfidfVectorizer(stop_words="english")
        X = vectorizer.fit_transform(X)

        encoder = LabelEncoder()
        y = encoder.fit_transform(y)

    else:

        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]

        X = pd.get_dummies(X)

        if y.dtype == "object":
            encoder = LabelEncoder()
            y = encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    results = {}

    if problem_type == "Classification":

        models = {
            "Logistic Regression": LogisticRegression(max_iter=2000),
            "Random Forest": RandomForestClassifier(),
            "SVM": SVC(),
            "KNN": KNeighborsClassifier(),
            "Naive Bayes": MultinomialNB(),
            "Decision Tree": DecisionTreeClassifier(),
            "Gradient Boosting": GradientBoostingClassifier()
        }

        for name, model in models.items():

            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            score = accuracy_score(y_test, preds)

            results[name] = score

    elif problem_type == "Regression":

        models = {
            "Linear Regression": LinearRegression(),
            "Ridge Regression": Ridge(),
            "Random Forest Regressor": RandomForestRegressor(),
            "SVR": SVR(),
            "KNN Regressor": KNeighborsRegressor(),
            "Decision Tree Regressor": DecisionTreeRegressor(),
            "Gradient Boosting Regressor": GradientBoostingRegressor()
        }

        for name, model in models.items():

            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            score = r2_score(y_test, preds)

            results[name] = score

    best_model_name = max(results, key=results.get)

    best_model = models[best_model_name]

    best_model.fit(X_train, y_train)

    return results, best_model, best_model_name, X_test, y_test, X