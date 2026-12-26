# Machine learning for this week

This week you need one idea from machine learning: **a network can answer with a probability distribution, and its
training is a maximum-likelihood fit**. This page starts with the words and ends with neural posterior estimation (NPE).

## A network is a function with many parameters

A network takes numbers and returns numbers. In between it alternates two simple steps: it adds up its inputs with
adjustable factors, and it bends each sum with a fixed curve. The adjustable numbers are called **weights**. The small
network of the first notebooks has about 29 000 of them.

With enough weights a network can follow almost any smooth function. You need no formula, only examples: pairs of an
input and the true answer. Ours come from a simulator, so the truth is always known.

## Training is a fit

The **loss** is one number that says how bad the answers are, averaged over the examples. The training changes the
weights until the loss is small.

There are too many weights for a fitter like Minuit. The training goes in small steps instead:

- take a small group of examples, a **batch**
- compute how the loss of this group changes with every weight
- move all weights a small step downhill. The **learning rate** sets the size of the step.

One pass through all examples is an **epoch**. A learning rate that is too large makes the loss jump, and one that is
too small wastes time. Our code starts with a moderate value and lowers it to zero during the training.

## Is the fit good, or only learned by heart?

A polynomial with ten parameters goes through ten points and predicts nothing. The same happens to a network with too
few examples. It is called **overfitting**.

So keep some examples apart and never train on them. The loss on them is the **validation loss**.

- Both losses fall together: the network learns something general.
- The training loss falls and the validation loss rises: the network learns its examples by heart.

<p align="center"><img src="img/machine_learning/overfitting.png" width="760" alt="Training and validation loss for 100 and for 50 000 examples. With 100 examples the validation loss stays far above the training loss."><br><em>The same network with few and with many examples. With 100 examples the training loss falls even below the loss of the exact answer, the dashed line. That is only possible by heart. With 50 000 examples both losses reach the exact answer.</em></p>

Two cures are enough for this week. Keep the weights with the lowest validation loss, which our code does for you. And
simulate more examples.

## The step that matters: answer with a distribution

A single number is a poor answer to "what is the energy of this flash?". You also want the uncertainty, and near the
edge of the detector even the shape. Let the network answer with a density $q(E \mid x)$, where $x$ is the light of the
flash.

The simplest case is a Gaussian. The network returns two numbers, a mean $\mu(x)$ and a width $\sigma(x)$. What is the
loss? Take the density at the true energy. A good answer has a high density there, so its negative logarithm is small:

```math
\mathrm{loss} = \text{mean of} \; -\log q(E_{\rm true} \mid x),
\qquad
-\log q = \frac{(E_{\rm true} - \mu)^2}{2 \sigma^2} + \log \sigma + \text{const}
```

You know both terms. The first one is a $\chi^2$. It punishes answers that are too narrow. The second one punishes
answers that are too wide. So the network finds the right width by itself.

**This loss is $-\ln L$ per event.** The training is a maximum-likelihood fit, and the weights are the fit parameters.

## Why the best answer is the posterior

Think of all simulated flashes that gave the same light $x$. Their true energies are not equal. They are spread, and
this spread is the posterior $p(E \mid x)$ by definition. Now fit a density to these energies with maximum likelihood.
With many examples the best density is the one that they were drawn from. So the loss is lowest for
$q(E \mid x) = p(E \mid x)$.

The network does this for all $x$ at the same time. This is **neural posterior estimation**, NPE. It needs no formula
for the likelihood, only simulated pairs.

<p align="center"><img src="img/machine_learning/learning.gif" width="760" alt="Animation: the loss falls while the density of the network changes from flat to the exact posterior."><br><em>One flash in the center of the detector. Before the training the network knows nothing, and its answer is almost flat. While the loss falls, the answer becomes the exact posterior, which is known from a formula in this simple case. The network has never seen the formula.</em></p>

The examples also carry the **prior**. Their energies are drawn from a spectrum that you choose, and the posterior holds
for this spectrum. We use a flat one. Block 3 replaces it by the spectrum of the neutrinos.

## Flows: answers of any shape

A posterior is not always a Gaussian. It can lean to one side or have two peaks. **Normalizing flows** can take such
shapes.

The idea is a change of variables. Start with a number $z$ that always follows the same Gaussian. Connect it to the
energy by a rising curve $z = f(E)$. The density of $E$ is then the Gaussian at $f(E)$ times the slope of the curve:

```math
q(E) = \mathcal{N}(f(E)) \, f'(E)
```

Where the curve is steep, the density is high. Where it is flat, the density is low. The network looks at the light $x$
and returns the curve. The loss stays the same.

<p align="center"><img src="img/machine_learning/flow.gif" width="760" alt="Animation: a straight line bends into a curve, and the Gaussian above it changes into a density with two peaks."><br><em>A flow. The Gaussian on the right never changes. The curve connects it to the energy. While the curve bends, the density at the top gets two peaks. The dashed lines follow five fixed values of z.</em></p>

To draw a sample, draw $z$ from the Gaussian and go back along the curve to $E$.

## Several parameters: a chain

A flash has an energy and a place. Any density of three numbers is a product of three simpler ones:

```math
q(E, x, y \mid \text{light}) = q(E \mid \text{light}) \; q(x \mid E, \text{light}) \; q(y \mid E, x, \text{light})
```

Every factor is made by flows in one dimension. They see the light and the parameters before, so the answer holds all
correlations. To draw a sample, draw $E$ first, then $x$ for this $E$, then $y$ for both.

The energy stands first for a reason. The factor $q(E \mid \text{light})$ is the posterior of the energy alone, after
all places are taken into account. Block 3 uses it.

## A small dictionary

| Machine learning | Physics |
|:---|:---|
| network | fit function with very many parameters |
| weights | fit parameters |
| loss $-\log q$ | $-\ln L$ per event |
| training | maximum-likelihood fit |
| learning rate | step size of the fit |
| epoch | one pass through all simulated events |
| training examples | simulated events with known truth |
| validation loss | $-\ln L$ on events that the fit has not used |
| overfitting | a polynomial of too high degree |
| prior | spectrum of the generated events |
| NPE | a fit that learns the answer for all possible events at once |

You try all of this in the notebook [One code, three worlds](../notebooks/0b_one_code_three_worlds.ipynb). Books and
papers for every topic are in the [reading list](reading.md).
