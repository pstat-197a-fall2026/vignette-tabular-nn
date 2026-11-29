# Shared scoring functions, so every model is scored the same way.

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss, roc_auc_score


def load_split(name):
    """Load 'train', 'val' or 'test' and apply the preprocessor."""
    pre = joblib.load('data/processed/preprocessor.joblib')
    df = pd.read_csv(f'data/processed/{name}.csv')
    X = pre.transform(df.drop(columns='y')).astype(np.float32)
    y = df['y'].to_numpy()
    return X, y


def evaluate(y_true, y_prob):
    """Score predicted probabilities of class 1."""
    y_pred = (y_prob > 0.5).astype(int)
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'roc_auc': roc_auc_score(y_true, y_prob),
        'log_loss': log_loss(y_true, y_prob),
    }


def print_confusion(y_true, y_prob):
    y_pred = (y_prob > 0.5).astype(int)
    table = confusion_matrix(y_true, y_pred)
    print(pd.DataFrame(table, index=['actual 0', 'actual 1'],
                       columns=['predicted 0', 'predicted 1']))


if __name__ == '__main__':
    # quick check: always guessing 0.5 on the validation set
    X_val, y_val = load_split('val')
    guess = np.full(len(y_val), 0.5)
    print(evaluate(y_val, guess))
    print_confusion(y_val, guess)
