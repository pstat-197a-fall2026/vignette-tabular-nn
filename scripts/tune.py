# Tuning: try every combination of settings and compare them on validation.
# Run from the project root: python scripts/tune.py

from itertools import product

import pandas as pd
import torch

from evaluation import evaluate, load_split
from model import build_model, train_model

SEED = 1969

X_train, y_train = load_split('train')
X_val, y_val = load_split('val')

X_train_t = torch.tensor(X_train)
y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
X_val_t = torch.tensor(X_val)
y_val_t = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)

hidden_options = [(16,), (64,), (32, 16)]
dropout_options = [0.0, 0.3]
lr_options = [0.001, 0.01]
l2_options = [0.0, 0.001]

results = []
for hidden, dropout, lr, l2 in product(hidden_options, dropout_options, lr_options, l2_options):
    torch.manual_seed(SEED)  # same seed for every run
    model = build_model(X_train.shape[1], hidden_units=hidden, dropout_rate=dropout)
    _, best_epoch = train_model(model, X_train_t, y_train_t, X_val_t, y_val_t,
                                early_stopping=True, lr=lr, weight_decay=l2, verbose=False)

    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(X_val_t)).squeeze().numpy()

    row = {'hidden': hidden, 'dropout': dropout, 'lr': lr, 'l2': l2, 'best_epoch': best_epoch}
    row.update(evaluate(y_val, probs))
    results.append(row)
    print(row)

results = pd.DataFrame(results).sort_values('log_loss')
results.to_csv('data/results/tuning_results.csv', index=False)
print(results.head().to_string(index=False))
print(results[['accuracy', 'roc_auc', 'log_loss']].describe())
