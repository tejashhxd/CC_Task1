# Neural Network From Scratch (NumPy) vs PyTorch

A small neural network implemented twice: first in plain **NumPy with hand-written backpropagation (no autograd)**, then as the identical network in **PyTorch**. The two are compared on outputs, gradients, loss curves and speed.

**Task:** binary classification on the Breast Cancer Wisconsin dataset (569 samples, 30 features).

## What is in this repo

| File | Purpose |
|---|---|
| `Neural_Network_From_Scratch.ipynb` | Everything: the NumPy network, checks, training, PyTorch comparison, timing |
| `MATH.md` | The backward pass derived for one layer, with shape checks and how it was verified |
| `requirements.txt` | Pinned environment |
| `colab_gpu.png` | Screenshot of the version/GPU cell run on a Colab GPU runtime (GPU evidence) |
| `learning_curve_numpy.png`, `numpy_vs_pytorch_curves.png` | Plots produced by the notebook |

## Network

```
input (30) → Linear(16) → ReLU → Linear(8) → ReLU → Linear(1) → Sigmoid
```

* Loss: binary cross-entropy
* Optimiser: plain full-batch gradient descent, lr = 0.01, 1000 epochs
* Initialisation: He initialisation, seed 42
* Preprocessing: stratified 80/20 split; `StandardScaler` fitted on the training set only

## How to run

```bash
conda create -n nn-scratch python=3.12 -y
conda activate nn-scratch
pip install -r requirements.txt
jupyter notebook Neural_Network_From_Scratch.ipynb
```

Then **Kernel → Restart & Run All**. Everything is seeded, so the accuracy and gradient-check numbers below are reproducible. Timings depend on your machine.

## Results

### 1. Forward pass vs hand calculation
Worked on paper for a tiny 2→2→2→1 network on 2 inputs (one in which ReLU switches a unit off in both samples). `forward()` matches the hand values (0.4546 and 0.4935) to 4 decimals.

### 2. Gradient check (finite differences, every parameter)
Central differences with ε = 1e-5 on a batch of 32 samples, compared against the manual backprop:

| Parameter | # values | Relative error | Max abs difference |
|---|---|---|---|
| W1 | 480 | 8.45e-11 | 1.23e-11 |
| b1 | 16 | 8.42e-11 | 8.68e-12 |
| W2 | 128 | 4.93e-11 | 7.68e-12 |
| b2 | 8 | 5.50e-11 | 7.93e-12 |
| W3 | 8 | 2.00e-11 | 1.72e-11 |
| b3 | 1 | 1.58e-11 | 5.21e-12 |

All are far below the ~1e-6 pass threshold. The notebook asserts this.

### 3. Training on the real dataset
Loss falls from 0.70 to about 0.07 over 1000 epochs (see `learning_curve_numpy.png`).

| | Accuracy |
|---|---|
| Train | 98.46% |
| Test (114 samples) | **96.49%** |

Test confusion matrix (rows = true, columns = predicted):

| | pred malignant | pred benign |
|---|---|---|
| **true malignant** | 41 | 1 |
| **true benign** | 3 | 69 |

### 4. PyTorch equivalence
Same architecture, **same initial weights** (copied from the NumPy model, transposed), same loss, same plain SGD, float64. Compared at three levels:

| Check | Max difference | Result |
|---|---|---|
| Outputs at initialisation | 1.7e-16 | match |
| Gradients after one backward pass (manual vs autograd, all 6 parameter groups) | 6.9e-17 | match |
| Loss curves over 1000 epochs | 3.3e-16 | match |
| Test outputs after training | 2.2e-16 | match (tolerance 1e-8) |

Both reach the same test accuracy (96.49%).

### 5. Timing comparison
Same data, same initial weights, 1000 epochs, lr 0.01, CPU. Median of 5 full training runs.

| NumPy (s) | PyTorch (s) | NumPy / PyTorch |
|---|---|---|
| **TODO: paste from notebook** | **TODO: paste from notebook** | **TODO** |

> The notebook's timing cell prints a ready-made table row. Paste it here, then delete this note.

**Explanation of the gap.** Both implementations do the same arithmetic, and on a problem this small the arithmetic takes microseconds per epoch. What is left is overhead. PyTorch pays a fixed cost per operation (dispatcher, autograd graph recording, graph traversal in `backward()`, optimiser bookkeeping), while the NumPy version is a fixed sequence of about a dozen array operations with a backward pass written specifically for this architecture. So on 455×30 data the hand-written version can be as fast or faster. PyTorch's advantage appears when the work per operation grows: large batches, wide layers, multi-threaded kernels and especially GPUs, which NumPy cannot use. The timing gap here mostly measures overhead and says little about how the two compare at scale. (Full discussion in the notebook.)

## Environment

* Developed with Anaconda / Jupyter on a CPU-only machine (PyTorch `+cpu`, `CUDA available: False`).
* The notebook's first cell prints Python, NumPy, PyTorch versions and CUDA availability. GPU access was confirmed separately by running that cell on a Colab GPU runtime (`colab_gpu.png`).
* Exact package versions are pinned in `requirements.txt`.

## Limitations

* The network is trained with full-batch gradient descent, with no mini-batches, momentum or regularisation. This keeps the comparison with PyTorch exact, but it is not how one would train a production model.
* The test set is also the only held-out set, with no separate validation split, because no hyperparameters were tuned.
* Timings are from a single machine and vary with CPU, BLAS library and thread count.
