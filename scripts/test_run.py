# Final test-set run for the network picked by tune.py. Run this once.
# Run from the project root: python scripts/test_run.py

import numpy as np
import pandas as pd
import torch

from evaluation import evaluate, load_split, print_confusion
from model import build_model, train_model

SEED = 1969

X_train, y_train = load_split('train')
X_val, y_val = load_split('val')
X_test, y_test = load_split('test')

X_train_t = torch.tensor(X_train)
y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
X_val_t = torch.tensor(X_val)
y_val_t = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)

# best settings from tuning_results.csv
torch.manual_seed(SEED)
model = build_model(X_train.shape[1], hidden_units=(32, 16), dropout_rate=0.0)
train_model(model, X_train_t, y_train_t, X_val_t, y_val_t,
            early_stopping=True, lr=0.001, weight_decay=0.001, verbose=False)

model.eval()
with torch.no_grad():
    probs = torch.sigmoid(model(torch.tensor(X_test))).squeeze().numpy()

guess = np.full(len(y_test), 0.5)
results = pd.DataFrame([evaluate(y_test, probs), evaluate(y_test, guess)],
                       index=['neural network', 'always guess 0.5'])
print(results)
print_confusion(y_test, probs)
results.to_csv('data/results/test_results.csv')
