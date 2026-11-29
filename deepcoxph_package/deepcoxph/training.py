import copy
import time
import torch
from .model import DeepCoxPH, cox_partial_llk_loss

def train_dcph(
    X_train, T_train, D_train,
    X_val, T_val, D_val,
    hidden_layers=(100,),
    dropout=0.1,
    lr=1e-3,
    weight_decay=1e-4,
    max_epochs=150,
    patience=20,
    seed=2026,
    verbose=True
):
    torch.manual_seed(seed)

    # Initialize model
    model = DeepCoxPH(
        in_features=X_train.shape[1],
        hidden_layers=list(hidden_layers),
        dropout=dropout
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )

    train_losses = []
    val_losses = []

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0

    start_time = time.perf_counter()

    for epoch in range(max_epochs):

        # Training
        model.train()
        optimizer.zero_grad()

        train_loss = cox_partial_llk_loss(
            model(X_train), T_train, D_train
        )

        train_loss.backward()
        optimizer.step()

        train_losses.append(train_loss.item())

        # Validation
        model.eval()

        with torch.no_grad():
            val_loss = cox_partial_llk_loss(
                model(X_val), T_val, D_val
            )

        current_val_loss = val_loss.item()
        val_losses.append(current_val_loss)

        # Save best model
        if current_val_loss < best_val_loss:
            best_val_loss = current_val_loss
            best_epoch = epoch + 1

            best_state = copy.deepcopy(
                model.state_dict()
            )

            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if verbose and (
            (epoch + 1) % 10 == 0 or epoch == 0
        ):
            print(
                f"Epoch [{epoch + 1}/{max_epochs}] | "
                f"Train: {train_loss.item():.4f} | "
                f"Val: {current_val_loss:.4f}"
            )

        # Early stopping
        if epochs_without_improvement >= patience:
            if verbose:
                print(f"Early stopping at epoch {epoch + 1}")
            break

    # Restore best model
    model.load_state_dict(best_state)
    model.eval()

    elapsed = time.perf_counter() - start_time

    history = {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "epochs_trained": len(train_losses),
        "training_time": elapsed
    }

    if verbose:
        print(f"\nBest epoch: {best_epoch}")
        print(f"Best validation loss: {best_val_loss:.6f}")
        print(f"Training time: {elapsed:.2f} seconds")

    return model, history
