"""
DATA 543 - Assignment 2 (TEMPLATE)
MNIST: Softmax Logistic Regression + SGD
and One-vs-All Logistic Regression + SGD 

You may use numpy for array operations and matplotlib. Do not use other libraries.
Do not change the MNIST loading code provided by the instructor.

Complete the functions marked with TODO.
"""

# -----------------------------
# IMPORTANT NOTES (READ ME)
# -----------------------------
# 1) Labels:
#    - y_train and y_test are integer labels in {0,...,9}.
#    - For softmax training you will typically convert them to one-hot with one_hot(...).
#
# 2) Averaging convention:
#    - Unless stated otherwise, losses should be AVERAGED over the examples in the set/minibatch.
#    - For one-vs-all (OVA) BCE we will average over BOTH examples and classes (i.e., over the N×K entries).
#
# 3) Numerical stability:
#    - Implement softmax stably (subtract max before exponentiating) to avoid overflow/NaNs.
#
# 4) One-vs-all (OVA) is NOT softmax:
#    - OVA uses independent sigmoids for each class. Do NOT normalize across classes.
#
# 5) SGD:
#    - Shuffle the training data each epoch.
#    - Update parameters once per minibatch.


import numpy as np


# -----------------------------
# Data loading (DO NOT MODIFY)
# -----------------------------
def load_mnist():
    """
    Load MNIST data.

    The instructor-provided version of this function should return:
      X_train : np.ndarray, shape (N_train, 784), dtype float32/float64
      y_train : np.ndarray, shape (N_train,), integer labels in {0,...,9}
      X_test  : np.ndarray, shape (N_test, 784)
      y_test  : np.ndarray, shape (N_test,)

    IMPORTANT:
      - Do not modify this function in your submission.
      - In the public template here, we include a minimal fallback that expects a local
        'mnist.npz' file (so the file runs). Your course template may differ.
    """
    try:
        data = np.load("mnist.npz")
        X_train = data["X_train"]
        y_train = data["y_train"]
        X_test = data["X_test"]
        y_test = data["y_test"]
        return X_train, y_train, X_test, y_test
    except Exception as e:
        raise RuntimeError(
            "MNIST data not found. Use the instructor-provided template/loader on D2L."
        ) from e


def one_hot(y, num_classes=10):
    """Convert integer labels to one-hot encoding."""
    y = np.asarray(y, dtype=np.int64)
    Y = np.zeros((y.shape[0], num_classes), dtype=np.float64)
    Y[np.arange(y.shape[0]), y] = 1.0
    return Y


# -----------------------------
# Helpers
# -----------------------------
def accuracy_from_scores(scores, y_true):
    """
    scores: np.ndarray, shape (N, K) (logits or probabilities)
    y_true: np.ndarray, shape (N,) integer labels
    """
    preds = np.argmax(scores, axis=1)
    return float(np.mean(preds == y_true))


# -----------------------------
# Part 1: Softmax model
# -----------------------------
def softmax(Z):
    """
    Stable softmax over the last axis.

    IMPORTANT:
      Implement softmax in a numerically stable way (e.g., subtract the max before exponentiating).

    Z: np.ndarray, shape (N, K) or (K,)

    Returns:
      P: same shape as Z, probabilities that sum to 1 along last axis
    """
    # TODO: implement stable softmax
    raise NotImplementedError


def compute_loss_softmax(X, Y, Omega, beta):
    """
    Compute average cross-entropy loss for softmax regression.

    Model:
      Z = X @ Omega.T + beta    where Omega shape (K, D), beta shape (K,)
      P = softmax(Z)

    Inputs:
      X     : (N, D)
      Y     : (N, K) one-hot
      Omega : (K, D)
      beta  : (K,)

    Returns:
      float: mean cross-entropy loss
    """
    # TODO: implement this function
    raise NotImplementedError


def compute_gradients_softmax_batch(Xb, Yb, Omega, beta):
    """
    Compute gradients of the average softmax cross-entropy loss on one minibatch.

    NOTE:
      The gradients should correspond to the AVERAGE loss over the minibatch (i.e., include division by batch_size).

    Returns:
      grad_Omega: (K, D)
      grad_beta : (K,)
    """
    # TODO: implement this function
    raise NotImplementedError


def sgd_train_softmax(X_train, y_train, X_test, y_test,
                      lr=0.1, batch_size=1, epochs=1, seed=0, print_every=2000):
    """
    Train softmax regression using SGD.

    NOTE:
      Shuffle the training data at the start of each epoch.

    Returns:
      Omega, beta, history
      where history is a dict with lists: 'loss', 'train_acc', 'test_acc'
    """
    # TODO: implement this function
    raise NotImplementedError


# -----------------------------
# Part 2: One-vs-all logistic regression
# -----------------------------
def sigmoid(z):
    """Numerically stable sigmoid."""
    z = np.asarray(z)
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    expz = np.exp(z[~pos])
    out[~pos] = expz / (1.0 + expz)
    return out


def compute_loss_ova(X, T, W, b):
    """
    Compute average one-vs-all binary cross-entropy (BCE) loss.

    NOTE:
      - OVA uses independent sigmoids for each class. Do NOT apply softmax.
      - The loss should be averaged over BOTH examples and classes (i.e., over the N×K entries).

    Model (for all K classes at once):
      Z = X @ W.T + b      where W shape (K, D), b shape (K,)
      P = sigmoid(Z)
    Targets:
      T: (N, K) with entries in {0,1} (one-vs-all targets)

    Return:
      float: mean BCE over examples and classes
    """
    # TODO: implement this function
    raise NotImplementedError


def compute_gradients_ova_batch(Xb, Tb, W, b):
    """
    Gradients of the average one-vs-all BCE loss on one minibatch.

    NOTE:
      The gradients should correspond to the AVERAGE BCE over the minibatch AND classes.

    Returns:
      grad_W: (K, D)
      grad_b: (K,)
    """
    # TODO: implement this function
    raise NotImplementedError


def sgd_train_ova(X_train, y_train, X_test, y_test,
                  lr=0.1, batch_size=1, epochs=1, seed=0, print_every=2000):
    """
    Train one-vs-all logistic regression using SGD.

    NOTE:
      Shuffle the training data at the start of each epoch.

    Returns:
      W, b, history
    """
    # TODO: implement this function
    raise NotImplementedError


# -----------------------------
# Main (example usage)
# -----------------------------
if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_mnist()

    # Optional: small subset for quick debugging
    # X_train, y_train = X_train[:5000], y_train[:5000]
    # X_test, y_test = X_test[:1000], y_test[:1000]

    print("Loaded MNIST:", X_train.shape, y_train.shape, X_test.shape, y_test.shape)

    # --- Softmax SGD ---
    # Omega, beta, hist = sgd_train_softmax(X_train, y_train, X_test, y_test,
    #                                      lr=0.1, batch_size=1, epochs=1, seed=0)

    # --- One-vs-all SGD ---
    # W, b, hist2 = sgd_train_ova(X_train, y_train, X_test, y_test,
    #                            lr=0.1, batch_size=1, epochs=1, seed=0)
