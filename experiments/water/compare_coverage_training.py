"""Compare the effect of training-data coverage on PBE surrogate accuracy."""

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


OUTPUT_PATH = Path("data/processed/coverage_training_comparison.npz")
LEARNING_RATE = 1.0e-3
EPOCHS = 3000
HIDDEN_DIM = 32
KAPPA = 0.804


def loss_function(params, s, targets):
    predictions = predict_enhancement(params, s, kappa=KAPPA)
    return jnp.mean((predictions - targets) ** 2)


def train_model(s_train, y_train, seed=42):
    key = jax.random.PRNGKey(seed)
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

    for _ in range(EPOCHS):
        params, opt_state, _ = train_step(
            params, opt_state, s_train, y_train
        )

    return params


def main():
    s_test = jnp.linspace(0.0, 10.0, 1000)
    y_test = pbe_exchange_enhancement(s_test)

    training_sets = {
        "uniform": jnp.linspace(0.0, 10.0, 200),
        "low_gradient": jnp.linspace(0.0, 2.0, 200),
        "restricted": jnp.linspace(0.0, 5.0, 200),
    }

    results = {}

    for name, s_train in training_sets.items():
        y_train = pbe_exchange_enhancement(s_train)

        params = train_model(s_train, y_train)
        predictions = predict_enhancement(params, s_test, kappa=KAPPA)

        errors = np.abs(np.asarray(predictions - y_test))

        mse = float(np.mean(errors**2))
        mae = float(np.mean(errors))
        max_error = float(np.max(errors))

        results[name] = np.asarray(predictions)

        print(f"\n{name.replace('_', ' ').title()} coverage")
        print(f"Training range: 0 to {float(jnp.max(s_train)):.1f}")
        print(f"Training points: {len(s_train)}")
        print(f"Full-range MSE: {mse:.8e}")
        print(f"Full-range MAE: {mae:.8e}")
        print(f"Maximum error: {max_error:.8e}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    np.savez(
        OUTPUT_PATH,
        s=np.asarray(s_test),
        reference=np.asarray(y_test),
        uniform=results["uniform"],
        low_gradient=results["low_gradient"],
        restricted=results["restricted"],
    )

    print(f"\nComparison saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
