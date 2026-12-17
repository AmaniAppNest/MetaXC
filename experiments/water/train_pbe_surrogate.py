"""Train an MLP surrogate for the analytical PBE exchange enhancement."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from metaxc.functionals.pbe import pbe_exchange_enhancement
from metaxc.models.enhancement import (
    initialize_parameters,
    predict_enhancement,
)


OUTPUT_PATH = Path("data/processed/pbe_surrogate.npz")
LEARNING_RATE = 1.0e-3
EPOCHS = 3000
HIDDEN_DIM = 32


def loss_function(params, s, targets):
    predictions = predict_enhancement(params, s)
    return jnp.mean((predictions - targets) ** 2)


def main():
    # Generate reference data from the analytical PBE expression.
    s = jnp.linspace(0.0, 10.0, 1000)
    targets = pbe_exchange_enhancement(s)

    # Hold out every fifth point for testing.
    train_mask = np.arange(len(s)) % 5 != 0
    test_mask = ~train_mask

    s_train = s[train_mask]
    y_train = targets[train_mask]
    s_test = s[test_mask]
    y_test = targets[test_mask]

    # Initialize model and optimizer.
    key = jax.random.PRNGKey(42)
    params = initialize_parameters(key, hidden_dim=HIDDEN_DIM)

    optimizer = optax.adam(LEARNING_RATE)
    opt_state = optimizer.init(params)

    @jax.jit
    def train_step(params, opt_state, s_batch, y_batch):
        loss, grads = jax.value_and_grad(loss_function)(
            params, s_batch, y_batch
        )
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    # Training loop.
    for epoch in range(EPOCHS):
        params, opt_state, loss = train_step(
            params, opt_state, s_train, y_train
        )

        if (epoch + 1) % 500 == 0:
            print(
                f"Epoch {epoch + 1:4d}/{EPOCHS} "
                f"Training MSE: {float(loss):.8e}"
            )

    # Evaluate on held-out points.
    predictions = predict_enhancement(params, s_test)

    test_mse = jnp.mean((predictions - y_test) ** 2)
    test_mae = jnp.mean(jnp.abs(predictions - y_test))
    max_error = jnp.max(jnp.abs(predictions - y_test))

    print("\nTest results")
    print(f"MSE:       {float(test_mse):.8e}")
    print(f"MAE:       {float(test_mae):.8e}")
    print(f"Maximum error: {float(max_error):.8e}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    np.savez(
        OUTPUT_PATH,
        s=np.asarray(s),
        reference=np.asarray(targets),
        predictions=np.asarray(predict_enhancement(params, s)),
        test_mask=test_mask,
        test_mse=float(test_mse),
        test_mae=float(test_mae),
        max_error=float(max_error),
    )

    print(f"\nPredictions saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
