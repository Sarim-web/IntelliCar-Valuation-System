from sklearn.ensemble import RandomForestRegressor
import joblib


def train_model(X, y):
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model


def save_model(model, path):
    joblib.dump(model, path)
