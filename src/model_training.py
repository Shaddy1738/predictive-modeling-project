from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import pandas as pd

def load_data(file_path):
    return pd.read_csv(file_path)

def split_data(data, target_column):
    X = data.drop(columns=[target_column])
    y = data[target_column]
    return train_test_split(X, y, test_size=0.2, random_state=42)

def train_model(X_train, y_train):
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    return classification_report(y_test, y_pred)

def main(file_path, target_column):
    data = load_data(file_path)
    X_train, X_test, y_train, y_test = split_data(data, target_column)
    model = train_model(X_train, y_train)
    report = evaluate_model(model, X_test, y_test)
    print(report)

# Example usage:
# main('data/processed/debt_data.csv', 'repayment_status')