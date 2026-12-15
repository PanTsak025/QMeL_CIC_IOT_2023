---
title: "Lesson 1 — Quantum states, fidelity and Quantum Metric Learning"
subtitle: "QMeL for network intrusion detection: the basics, step by step"
---

# What this lesson covers

We want to answer one question: **can learning how network traffic is placed inside a quantum computer improve intrusion detection?**

To answer it, we need six ideas, in this order:

1. How one network record becomes a quantum state (the **encoding**).
2. How we measure whether two records "look alike" inside the quantum computer (**fidelity**).
3. Why the usual trained circuit (the **VQC**) cannot change that similarity.
4. What changes when the **encoding itself is trained**.
5. How **QMeL** decides what a "good" encoding is (the **class average states** ρ and σ, and the **Hilbert–Schmidt distance**).
6. How to classify with similarities only (the **fidelity classifier**), and why we also tried a **normalised** QMeL cost.

Every formula below comes with a small example you can recompute by hand.

# Step 1 — From a network record to a quantum state

A network record (one flow, or one window of packets) is a list of numbers, for example 4 features:

$$x = (x_1, x_2, x_3, x_4).$$

We first rescale each feature to an angle between $0$ and $\pi$ (using the 1st and 99th percentiles of the **training** rows, so the test set is never used).

A **qubit** starts in the state $|0\rangle$. Rotating it by an angle $x$ around the X axis gives

$$R_X(x)\,|0\rangle = \cos\!\left(\tfrac{x}{2}\right)|0\rangle \;-\; i\,\sin\!\left(\tfrac{x}{2}\right)|1\rangle .$$

So the feature value decides **how much** of the qubit is in $|0\rangle$ and how much in $|1\rangle$:

| Angle $x$ | State | In words |
|---|---|---|
| $0$ | $|0\rangle$ | fully "0" |
| $\pi/2$ | equal mix of $|0\rangle$ and $|1\rangle$ | halfway |
| $\pi$ | $|1\rangle$ (up to a phase) | fully "1" |

With 4 features we use 4 qubits, one feature each. The whole record becomes one state of the 4 qubits:

$$|\psi(x)\rangle = U(x)\,|0000\rangle .$$

$U(x)$ is the **encoding** (also called **feature map**). With 4 qubits the state lives in a space of $2^4 = 16$ dimensions.

> **Plain words:** the encoding is the rule that turns a traffic record into a quantum state. Nothing is learned yet.

# Step 2 — Fidelity: how similar are two records inside the quantum computer?

For two records $x$ and $x'$ we compare their quantum states with the **fidelity**:

$$\boxed{\,F(x, x') = \big|\langle \psi(x) \,|\, \psi(x') \rangle\big|^2\,}$$

- $F = 1$: the two states are identical (the quantum computer cannot tell the records apart).
- $F = 0$: the two states are orthogonal (perfectly distinguishable).
- In between: partly similar.

**One qubit.** For the rotation encoding above, the fidelity has a simple closed form:

$$F(x, x') = \cos^2\!\left(\frac{x - x'}{2}\right).$$

Example: $x = 0.2$ and $x' = 1.2$ give $\cos^2(0.5) = 0.770$, so the two records are 77% "alike".

**Several qubits, one feature per qubit, no interaction between qubits.** The fidelity is the product over the qubits:

$$F(x, x') = \prod_{i=1}^{n} \cos^2\!\left(\frac{x_i - x'_i}{2}\right).$$

This is exactly the "fidelity kernel" used in our EuroS&P paper.

> **Why fidelity matters for intrusion detection:** a good encoding should make two **attacks** look alike (fidelity near 1), two **benign** records look alike, and an attack and a benign record look **different** (fidelity near 0). The whole study is about whether we can *learn* an encoding with this property.

# Step 3 — The key fact: a trained circuit after the encoding cannot change fidelity

A standard **variational quantum classifier (VQC)** adds a trainable circuit $V_\theta$ after the encoding and measures one qubit:

$$f_\theta(x) = \langle \psi(x)|\, V_\theta^{\dagger}\, Z_0\, V_\theta \,|\psi(x)\rangle + b,$$

and predicts "attack" if $f_\theta(x) > 0$. The parameters $\theta$ and the bias $b$ are trained on the labels. This trained part is the **readout**.

Now apply the same $V_\theta$ to two records:

$$\big|\langle \psi(x)|\,V_\theta^{\dagger} V_\theta\,|\psi(x')\rangle\big|^2 = \big|\langle \psi(x)|\psi(x')\rangle\big|^2 = F(x, x'),$$

because $V_\theta^{\dagger}V_\theta = I$ (a quantum circuit is reversible; it only rotates the space).

$$\boxed{\text{A trained circuit applied after the encoding never changes how similar two records are.}}$$

> **Plain words:** the VQC can only learn **how to look at** the states (which direction to measure). It cannot move an attack away from a benign record that the encoding placed close to it. **If the encoding puts attacks and benign traffic on top of each other, no readout can fix it.**

This one line is the reason the whole study exists.

# Step 4 — Making the encoding trainable

We give the encoding its own parameters $\eta$:

$$|\psi_\eta(x)\rangle = U_\eta(x)\,|0\cdots0\rangle .$$

**Smallest possible example: one trainable scale.** Replace $R_X(x)$ by $R_X(\alpha x)$. Then

$$F_\alpha(x, x') = \cos^2\!\left(\frac{\alpha\,(x - x')}{2}\right).$$

Same two records as before ($x = 0.2$, $x' = 1.2$):

| Scale $\alpha$ | Fidelity | Meaning |
|---|---|---|
| 0.5 | 0.939 | almost identical |
| 1.0 | 0.770 | fairly similar |
| 2.0 | 0.292 | quite different |
| 3.0 | 0.005 | almost orthogonal |

**The same two records can be made "the same" or "completely different" just by changing $\alpha$.** Training the encoding means choosing such parameters so that the *whole* dataset is well arranged (improving one pair can hurt another, so training has to find a compromise).

**The encoding used in our study** is richer than one scale. With $L$ layers it alternates data and trainable blocks:

$$U_\eta(x) = D_L(x)\, W_{L-1}\, D_{L-1}(x) \cdots W_0\, D_0(x),$$

where

- $D_l(x) = \bigotimes_i R_X(s_{l,i}\, x_i)$ uploads the data with a **trainable scale per feature and per upload**;
- $W_l$ = trainable two-qubit $ZZ$ interactions between neighbouring qubits, then a trainable $R_Y$ on each qubit.

Uploading the data **several times** with trainable gates in between is what lets training change fidelities (Step 3 shows that one upload followed by a trained circuit could not). With 4 qubits and $L = 2$: 12 scales + 14 gate angles = **26 trainable encoding parameters**.

# Step 5 — QMeL: what makes an encoding "good"?

We need a number that says how well the classes are separated, so that training can improve it. QMeL (Lloyd et al., 2020) uses the **average state of each class**.

## 5a. The class average states

Let $a_1, \dots, a_m$ be the training attacks and $b_1, \dots, b_n$ the training benign records.

$$\rho = \frac{1}{m}\sum_{i=1}^{m} |\psi(a_i)\rangle\langle\psi(a_i)|, \qquad \sigma = \frac{1}{n}\sum_{j=1}^{n} |\psi(b_j)\rangle\langle\psi(b_j)|.$$

$\rho$ is "the average attack" and $\sigma$ is "the average benign record", as quantum objects (density matrices).

## 5b. Three numbers that describe the two classes

We never need to build the matrices: three averages of fidelities are enough.

| Quantity | Formula with fidelities | Meaning | Good value |
|---|---|---|---|
| Attack **purity** $\mathrm{Tr}(\rho^2)$ | average $F$ over all attack–attack pairs | how tight the attack class is | high |
| Benign **purity** $\mathrm{Tr}(\sigma^2)$ | average $F$ over all benign–benign pairs | how tight the benign class is | high |
| **Cross overlap** $\mathrm{Tr}(\rho\sigma)$ | average $F$ over all attack–benign pairs | how much the classes overlap | low |

In formulas:

$$\mathrm{Tr}(\rho^2) = \frac{1}{m^2}\sum_{i,i'} F(a_i, a_{i'}),\qquad
\mathrm{Tr}(\sigma^2) = \frac{1}{n^2}\sum_{j,j'} F(b_j, b_{j'}),\qquad
\mathrm{Tr}(\rho\sigma) = \frac{1}{mn}\sum_{i,j} F(a_i, b_j).$$

(This is exactly what the function `hs_terms()` in the code computes.)

## 5c. The Hilbert–Schmidt distance and the QMeL cost

The distance between the two class averages is

$$\boxed{\,D_{\mathrm{HS}} = \mathrm{Tr}\big[(\rho - \sigma)^2\big] = \mathrm{Tr}(\rho^2) + \mathrm{Tr}(\sigma^2) - 2\,\mathrm{Tr}(\rho\sigma)\,}$$

It can be between 0 (classes look the same on average) and 2 (every attack orthogonal to every benign record, and each class perfectly tight).

QMeL trains the encoding parameters $\eta$ to **minimise**

$$\boxed{\,C_{\mathrm{HS}}(\eta) = 1 - \tfrac{1}{2}\, D_{\mathrm{HS}}(\rho_\eta, \sigma_\eta)\,}$$

i.e. to push the average attack and the average benign record as far apart as possible. **No classifier is involved: QMeL only shapes the geometry.**

## 5d. Worked example (one qubit, 2 attacks, 2 benign records)

Angles after rescaling: attacks $a = (2.4,\ 2.8)$, benign $b = (0.3,\ 0.7)$. Encoding $R_X(\alpha x)$, so every fidelity is $\cos^2(\alpha \Delta / 2)$ with $\Delta$ the difference of the two angles.

| $\alpha$ | $\mathrm{Tr}\rho^2$ | $\mathrm{Tr}\sigma^2$ | $\mathrm{Tr}\rho\sigma$ | $D_{\mathrm{HS}}$ | QMeL cost |
|---|---|---|---|---|---|
| 0.5 | 0.995 | 0.995 | 0.746 | 0.497 | 0.751 |
| 1.0 | 0.980 | 0.980 | 0.258 | 1.445 | 0.277 |
| **1.5** | 0.956 | 0.956 | **0.044** | **1.825** | **0.087** |
| 2.0 | 0.924 | 0.924 | 0.292 | 1.264 | 0.368 |

What QMeL would do here: move $\alpha$ towards about 1.5, where attacks and benign records are almost orthogonal (cross overlap 0.04) while each class stays tight. Going further ($\alpha = 2$) **overshoots**: the classes start to wrap around and overlap again. This is the compromise training has to find.

(Check: building the 2×2 matrices $\rho$ and $\sigma$ explicitly for $\alpha = 1$ gives the same values: 0.980, 0.980, 0.258 and $D_{\mathrm{HS}} = 1.445$.)

# Step 6 — Classifying with similarities only: the fidelity classifier

Once the encoding is trained, we can classify a new record $x$ without any extra circuit:

$$\boxed{\,f(x) = \langle\psi(x)|\,(\rho - \sigma)\,|\psi(x)\rangle = \underbrace{\frac{1}{m}\sum_i F(x, a_i)}_{\text{average similarity to attacks}} \;-\; \underbrace{\frac{1}{n}\sum_j F(x, b_j)}_{\text{average similarity to benign}}\,}$$

Predict "attack" if $f(x) > 0$.

**Example** (same toy data, new record $x = 2.0$, closer to the attacks):

| $\alpha$ | $f(2.0)$ |
|---|---|
| 0.5 | +0.111 |
| 1.0 | +0.370 |
| 1.5 | +0.597 |

All say "attack", but with the QMeL-trained scale the decision is much clearer (larger margin).

**Why this pairs naturally with QMeL:** Lloyd et al. show that the Hilbert–Schmidt cost is directly linked to the error of this fidelity classifier (under a linear loss). So "QMeL + fidelity classifier" is the method as the theory intends it. In practice we store a limited number of training records per class as references (200 in our runs), which approximates $\rho$ and $\sigma$.

# Step 7 — Why we also tried a normalised QMeL cost

Look again at the formula of $D_{\mathrm{HS}}$: it grows when the purities grow **or** when the cross overlap falls. So the Hilbert–Schmidt cost can be lowered by making each class **tighter**, even if the classes do **not** move apart.

**Illustrative numbers** (not from our data):

| | $\mathrm{Tr}\rho^2$ | $\mathrm{Tr}\sigma^2$ | $\mathrm{Tr}\rho\sigma$ | $D_{\mathrm{HS}}$ | Normalised overlap |
|---|---|---|---|---|---|
| Before training | 0.50 | 0.50 | 0.40 | 0.20 | 0.80 |
| After training | 1.00 | 1.00 | 0.85 | 0.30 | 0.85 |

The HS distance improved (0.20 → 0.30), but the classes actually **overlap more** (0.80 → 0.85).

The **normalised cost** measures only the overlap relative to how tight the classes are:

$$\boxed{\,C_{\mathrm{norm}}(\eta) = \frac{\mathrm{Tr}(\rho\sigma)}{\sqrt{\mathrm{Tr}(\rho^2)\,\mathrm{Tr}(\sigma^2)}}\,}$$

It is the **cosine of the angle** between $\rho$ and $\sigma$: between 0 (classes completely apart) and 1 (same direction). It cannot be improved by tightening alone; the classes must actually separate.

In Study 1 this is exactly what happened: with the HS cost the normalised overlap **rose** during training (+0.15 to +0.26, the classes tightened), while with the normalised cost it **fell** (−0.12 to −0.21, the classes separated).

# Summary — the five equations to remember

| # | Equation | Meaning |
|---|---|---|
| 1 | $\lvert\psi_\eta(x)\rangle = U_\eta(x)\lvert 0\cdots0\rangle$ | the encoding turns a record into a state |
| 2 | $F(x,x') = \lvert\langle\psi(x)\vert\psi(x')\rangle\rvert^2$ | fidelity = similarity inside the quantum computer |
| 3 | $\lvert\langle\psi\vert V^\dagger V\vert\psi'\rangle\rvert^2 = F$ | a trained readout cannot change similarities |
| 4 | $C_{\mathrm{HS}} = 1 - \tfrac12\big[\mathrm{Tr}\rho^2 + \mathrm{Tr}\sigma^2 - 2\mathrm{Tr}\rho\sigma\big]$ | QMeL: push the class averages apart |
| 5 | $f(x) = \langle\psi(x)\vert(\rho-\sigma)\vert\psi(x)\rangle$ | fidelity classifier: closer to attacks or to benign? |

**One sentence to keep:** *a standard VQC learns how to measure the states; QMeL learns where to put the states; end-to-end training learns both at once, guided only by the classification errors.*

# Check yourself

1. Two records have fidelity 0.98 under the fixed encoding, and one is an attack, the other benign. Can a better-trained VQC readout separate them reliably? Why not?
2. In the worked example, why does $\alpha = 2$ give a **worse** QMeL cost than $\alpha = 1.5$?
3. Which of the three quantities ($\mathrm{Tr}\rho^2$, $\mathrm{Tr}\sigma^2$, $\mathrm{Tr}\rho\sigma$) does the normalised cost care about most, and why does that matter?

**Next lesson:** the experimental arms — every combination of *what trains the encoding* (nothing, QMeL, classification, both) and *what reads it out* (VQC or fidelity) — and what each comparison tells us.

# References

- S. Lloyd, M. Schuld, A. Ijaz, J. Izaac, N. Killoran, "Quantum embeddings for machine learning", arXiv:2001.03622 (2020).
- A. J. Parzygnat, T.-D. Bradley, A. Vlasic, A. Pham, "Toward structure-preserving quantum encodings", *Phys. Rev. Research* 7, 041001 (2025).
- A. Pérez-Salinas et al., "Data re-uploading for a universal quantum classifier", *Quantum* 4, 226 (2020).
