# MATH.md: The backward pass, derived for one layer

This derives the gradients used in `NeuralNetwork.backward()`. The notation matches the code.

## Notation

Samples are **rows**. A batch has `m` samples.

| Symbol | Meaning | Shape |
|---|---|---|
| $A^{l-1}$ | input to layer $l$ (for $l=1$, $A^0 = X$) | $m \times n_{l-1}$ |
| $W^l$ | weights of layer $l$ | $n_{l-1} \times n_l$ |
| $b^l$ | bias of layer $l$ | $1 \times n_l$ |
| $Z^l$ | pre-activation | $m \times n_l$ |
| $A^l$ | activation, $A^l = g_l(Z^l)$ | $m \times n_l$ |
| $L$ | scalar loss | |

Forward pass for layer $l$ (broadcasting adds $b^l$ to every row):

$$Z^l = A^{l-1} W^l + b^l, \qquad A^l = g_l(Z^l)$$

In this network: $g_1 = g_2 = \text{ReLU}$ and $g_3 = \sigma$ (sigmoid). With $a$ the network output $A^3$ and $y \in \{0,1\}$ the label, the loss is binary cross-entropy averaged over the batch:

$$L = -\frac{1}{m}\sum_{i=1}^{m}\Big[y_i \ln a_i + (1-y_i)\ln(1-a_i)\Big]$$

**Notation for gradients:** $dX$ means $\dfrac{\partial L}{\partial X}$, with the same shape as $X$.

---

## Step 1: Output layer, sigmoid + BCE (the shortcut)

For one sample, differentiate the loss with respect to its output $a_i$:

$$\frac{\partial L}{\partial a_i} = -\frac{1}{m}\left(\frac{y_i}{a_i} - \frac{1-y_i}{1-a_i}\right) = \frac{1}{m}\cdot\frac{a_i - y_i}{a_i(1-a_i)}$$

The sigmoid derivative is $\sigma'(z) = \sigma(z)\big(1-\sigma(z)\big) = a(1-a)$. By the chain rule:

$$dZ^3_i = \frac{\partial L}{\partial a_i}\cdot a_i(1-a_i) = \frac{a_i - y_i}{m}$$

The $a(1-a)$ factors cancel, so in matrix form

$$\boxed{dZ^3 = \frac{A^3 - y}{m}}$$

This is `dZ3 = (self.A3 - y) / m` in the code. The $1/m$ appears here **once**, because $L$ contains the mean. Every gradient further back inherits it through $dZ^3$, so no other layer divides by $m$.

---

## Step 2: The generic layer: given $dZ^l$, find $dW^l$, $db^l$, $dA^{l-1}$

Write the forward pass in components. For sample $i$ and output unit $k$:

$$Z^l_{ik} = \sum_{j} A^{l-1}_{ij}\, W^l_{jk} + b^l_k$$

**Weights.** $W_{jk}$ affects $Z_{ik}$ for every sample $i$, and $\partial Z_{ik}/\partial W_{jk} = A_{ij}$. Summing the contributions over samples:

$$dW^l_{jk} = \sum_i dZ^l_{ik}\, A^{l-1}_{ij} \quad\Longrightarrow\quad \boxed{dW^l = (A^{l-1})^{\top}\, dZ^l}$$

Shape check: $(n_{l-1}\times m)(m\times n_l) = n_{l-1}\times n_l$, the shape of $W^l$. ✔

**Bias.** $\partial Z_{ik}/\partial b_k = 1$ for every sample, so

$$db^l_k = \sum_i dZ^l_{ik} \quad\Longrightarrow\quad \boxed{db^l = \sum_{\text{rows}} dZ^l}$$

(`np.sum(dZ, axis=0, keepdims=True)`; shape $1\times n_l$ ✔)

**Input to the layer (what we pass backwards).** $A_{ij}$ affects $Z_{ik}$ for every output unit $k$, and $\partial Z_{ik}/\partial A_{ij} = W_{jk}$:

$$dA^{l-1}_{ij} = \sum_k dZ^l_{ik}\, W^l_{jk} \quad\Longrightarrow\quad \boxed{dA^{l-1} = dZ^l\, (W^l)^{\top}}$$

Shape check: $(m\times n_l)(n_l\times n_{l-1}) = m\times n_{l-1}$ ✔

---

## Step 3: Through the activation (ReLU)

Activations act element-wise, so $dZ^{l-1} = dA^{l-1} \odot g'(Z^{l-1})$, with $\odot$ the element-wise product. For ReLU:

$$\text{ReLU}'(z) = \begin{cases}1 & z > 0\\ 0 & z \le 0\end{cases}
\quad\Longrightarrow\quad \boxed{dZ^{l-1} = dA^{l-1} \odot \mathbf{1}[Z^{l-1} > 0]}$$

In the code: `dZ2 = dA2 * (self.Z2 > 0)`. At exactly $z=0$ ReLU is not differentiable; the code uses 0 there, which is the usual convention and is harmless in practice. Units that were switched off (negative $Z$) pass **no** gradient back, so their incoming weights get no update from that sample.

---

## Step 4: Putting it together for this network

| Step | Math | Code |
|---|---|---|
| output | $dZ^3 = (A^3 - y)/m$ | `dZ3 = (self.A3 - y) / m` |
| | $dW^3 = (A^2)^\top dZ^3$, $\;db^3 = \sum dZ^3$ | `dW3 = np.dot(self.A2.T, dZ3)` |
| back to layer 2 | $dA^2 = dZ^3 (W^3)^\top$ | `dA2 = np.dot(dZ3, self.W3.T)` |
| | $dZ^2 = dA^2 \odot \mathbf{1}[Z^2>0]$ | `dZ2 = dA2 * (self.Z2 > 0)` |
| | $dW^2 = (A^1)^\top dZ^2$, $\;db^2 = \sum dZ^2$ | `dW2 = np.dot(self.A1.T, dZ2)` |
| back to layer 1 | $dA^1 = dZ^2 (W^2)^\top$ | `dA1 = np.dot(dZ2, self.W2.T)` |
| | $dZ^1 = dA^1 \odot \mathbf{1}[Z^1>0]$ | `dZ1 = dA1 * (self.Z1 > 0)` |
| | $dW^1 = X^\top dZ^1$, $\;db^1 = \sum dZ^1$ | `dW1 = np.dot(X.T, dZ1)` |

The pattern repeats: take $dZ^l$, produce $dW^l$ and $db^l$ (parameters), then $dA^{l-1}$, then multiply by the activation derivative to get $dZ^{l-1}$. This is the chain rule applied layer by layer, which is why it is called back-**propagation**: each $dZ$ is built from the one after it.

## Step 5: Parameter update (gradient descent)

With learning rate $\eta$:

$$W^l \leftarrow W^l - \eta\, dW^l, \qquad b^l \leftarrow b^l - \eta\, db^l$$

---

## How the derivation was checked

**1. Finite differences.** For any parameter $p$ (one entry of any $W$ or $b$):

$$\frac{\partial L}{\partial p} \approx \frac{L(p+\varepsilon) - L(p-\varepsilon)}{2\varepsilon}, \qquad \varepsilon = 10^{-5}$$

This is the central difference, with error $O(\varepsilon^2)$. The notebook compares it with every entry of $dW^l, db^l$ using the relative error

$$\frac{\lVert g_{\text{num}} - g_{\text{ana}}\rVert}{\lVert g_{\text{num}}\rVert + \lVert g_{\text{ana}}\rVert}$$

A value below about $10^{-6}$ means the analytic gradient is right. The notebook gets about $10^{-10}$ for all six parameter groups.

**2. Autograd.** At initialisation, the gradients from `backward()` equal PyTorch's `.grad` values to about $10^{-17}$. Note PyTorch stores weights as $(n_{out}, n_{in})$, which is $W^\top$ in this notation, so the comparison transposes.

## Where the derivation could go wrong (and what to look for)

* **Missing or doubled $1/m$:** the gradient is off by a constant factor. The finite-difference check catches this immediately.
* **Wrong transpose:** shapes will not line up, or will line up only by accident for square matrices. Always shape-check.
* **Forgetting the activation derivative:** gradients flow through dead ReLU units that should block them.
