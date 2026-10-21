from sklearn.neural_network import MLPClassifier
import joblib
from data import load_data, split_data

def fit_model(X_train, y_train):
    MLP = MLPClassifier(random_state = 1, max_iter=1000).fit(X_train, y_train)
    joblib.dump(MLP, "../model/wine_model.pkl")

if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    fit_model(X_train, y_train)