# Part B: the reusable network-building and training functions.
#
# This file is meant to be imported (e.g. `from scripts.model import
# build_model, train_model`), not run directly -- it defines functions only
# and does not load data or train anything on its own.

import torch
import torch.nn as nn


def build_model(input_dim, hidden_units=(16,), dropout_rate=0.0):
    """Build a feedforward network: input_dim -> hidden_units[0] -> ...
    -> hidden_units[-1] -> 1 output (raw logit, no sigmoid -- see
    train_model/accuracy_from_logits for why).

    hidden_units is a tuple/list so any number of hidden layers is
    supported, e.g. hidden_units=(16,) for one layer (our original
    design) or hidden_units=(32, 16) for two.
    """
    layers = []
    prev = input_dim
    for width in hidden_units:
        layers += [nn.Linear(prev, width), nn.ReLU()]
        if dropout_rate > 0:
            layers.append(nn.Dropout(dropout_rate))
        prev = width
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


def accuracy_from_logits(logits, y_true):
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).float()
    return (preds == y_true).float().mean().item()


def train_model(model, X_train_t, y_train_t, X_val_t, y_val_t,
                 early_stopping=False, patience=3,
                 lr=0.001, weight_decay=0.0, batch_size=64, n_epochs=20,
                 verbose=True):
    """Train `model` for up to n_epochs, tracking train/val loss and
    accuracy every epoch.

    lr, weight_decay, batch_size, n_epochs are all tunable settings
    (weight_decay > 0 adds L2 regularization via the optimizer).

    If early_stopping=True, training halts once validation loss hasn't
    improved for `patience` epochs in a row. The model is always rolled
    back to its best checkpoint before returning, whether stopping was
    triggered early or training simply ran the full n_epochs without
    ever triggering it.

    Returns: (history dict, epoch actually kept -- best_epoch if
    early_stopping, else n_epochs)
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    n_train = X_train_t.shape[0]

    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_val_loss = float('inf')
    best_epoch = 0
    epochs_without_improvement = 0
    best_state = None

    for epoch in range(n_epochs):
        model.train()  # dropout (if any) is ACTIVE in this mode
        permutation = torch.randperm(n_train)
        for i in range(0, n_train, batch_size):
            idx = permutation[i:i + batch_size]
            batch_x, batch_y = X_train_t[idx], y_train_t[idx]

            optimizer.zero_grad()
            logits = model(batch_x)
            loss = loss_fn(logits, batch_y)
            loss.backward()
            optimizer.step()

        model.eval()  # dropout (if any) is OFF in this mode, as in real use
        with torch.no_grad():
            train_logits = model(X_train_t)
            val_logits = model(X_val_t)
            train_loss = loss_fn(train_logits, y_train_t).item()
            val_loss = loss_fn(val_logits, y_val_t).item()
            train_acc = accuracy_from_logits(train_logits, y_train_t)
            val_acc = accuracy_from_logits(val_logits, y_val_t)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)

        if early_stopping:
            if val_loss < best_val_loss:
                best_val_loss, best_epoch = val_loss, epoch + 1
                epochs_without_improvement = 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                epochs_without_improvement += 1

        if verbose:
            flag = '  <-- best so far' if (early_stopping and epochs_without_improvement == 0) else ''
            print(f"Epoch {epoch+1:2d}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                  f"train_acc={train_acc:.4f} val_acc={val_acc:.4f}{flag}")

        if early_stopping and epochs_without_improvement >= patience:
            if verbose:
                print(f"\nStopping early at epoch {epoch+1} "
                      f"(no improvement for {patience} epochs in a row).")
            break

    # Always restore the best checkpoint when early stopping is on -- this
    # covers BOTH cases: stopping triggered mid-training (the break above),
    # and training running the full n_epochs without ever triggering it.
    if early_stopping and best_state is not None:
        model.load_state_dict(best_state)
        return history, best_epoch
    return history, n_epochs
