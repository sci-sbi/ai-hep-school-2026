# Machine learning for this project

This page introduces the concepts of machine learning that are needed for the project. It starts with neural networks and their
training and leads to neural posterior estimation (NPE). Its central point is that a network can predict a probability
distribution, and that the training is then equivalent to a maximum likelihood fit.

## Neural networks

A neural network is a function with a large number of adjustable parameters, the so-called **weights**. It consists of a
sequence of layers, each of which computes weighted sums of its inputs and applies a fixed nonlinear function to them. With a
sufficient number of weights, a network can approximate almost any smooth function. For example, the network of the notebook
[0b_npe.ipynb](../notebooks/0b_npe.ipynb) has about 29,000 weights.

We determine the weights from training examples, i.e., pairs of an input and the corresponding true output. In this project, the
training examples are simulated events, for which the true energy and vertex are known.

## Training

The agreement between the predictions of the network and the true values is quantified by the **loss**, which is averaged over
the training examples. The training minimizes the loss with respect to the weights. Since the number of weights is far too large
for a minimizer such as Minuit, the minimum is approached iteratively with stochastic gradient descent:

1. A small group of examples, a **batch**, is selected.
2. The gradient of the loss of this batch with respect to all weights is computed.
3. The weights are changed by a small step in the direction of decreasing loss, where the **learning rate** sets the step size.

One pass through all training examples is called an **epoch**. If the learning rate is too large, the loss fluctuates or
increases, while a value that is too small leads to a slow training. In our code, the learning rate starts at a moderate value
and decreases to zero during the training.

## Overfitting

A polynomial with ten parameters can pass exactly through ten data points without having any predictive power. Similarly, a
network that is trained with too few examples can memorize them instead of learning the underlying relation, which is called
**overfitting**.

To detect overfitting, we exclude a part of the examples from the training and monitor the loss on these examples, the
**validation loss**. If both losses decrease together, the network learns a relation that also holds for new examples. If the
training loss decreases while the validation loss increases, the network overfits.

<p align="center"><img src="img/machine_learning/overfitting.png" width="760" alt="Training and validation loss for 100 and for 50,000 examples. With 100 examples, the validation loss remains far above the training loss"><br><em>Training of the same network with 100 examples (left) and with 50,000 examples (right). With 100 examples, the training loss decreases below the loss of the exact posterior (dashed line), which is possible only because the network memorizes the examples. With 50,000 examples, both losses approach the loss of the exact posterior.</em></p>

In this project, we use two measures against overfitting. First, our code keeps the weights with the lowest validation loss.
Second, we can increase the number of training examples, since they are simulated.

## Predicting a probability distribution

For the energy of an event, a single predicted value is not sufficient, since a measurement also requires an uncertainty. Near
the edge of the detector, even the shape of the distribution can be important. Therefore, we train the network to predict a
probability density $\hat p(E \mid x)$, where $x$ denotes the charges and the first hit times of the PMTs.

The simplest example is a Gaussian density, for which the network predicts the mean $\mu(x)$ and the width $\sigma(x)$. The loss
is the negative logarithm of the predicted density at the true energy, averaged over the training examples:

```math
\mathrm{loss} = \left\langle -\log \hat p(E_{\rm true} \mid x) \right\rangle ,
\qquad
-\log \hat p = \frac{(E_{\rm true} - \mu)^2}{2 \sigma^2} + \log \sigma + \text{const} .
```

The first term corresponds to a $\chi^2$ and is large if the predicted width is too small. The second term is large if the
predicted width is too large. As a result, the network learns the correct width, although no true uncertainty is given.

This loss is equal to $-\ln \mathcal{L}$ per event. Thus, the training is a maximum likelihood fit, in which the weights are the
free parameters.

## Neural posterior estimation

The minimum of this loss has an important property. Consider all simulated events with the same data $x$. Their true energies
differ, and by definition, they are distributed according to the posterior $p(E \mid x)$. A maximum likelihood fit of a density
to these energies yields the distribution from which they are drawn, provided that the number of examples is large and the
density is sufficiently flexible. Therefore, the loss is minimal for $\hat p(E \mid x) = p(E \mid x)$.

The network performs this fit simultaneously for all possible data $x$. This method is called **neural posterior estimation
(NPE)**. It requires only simulated pairs of parameters and data, and the likelihood does not have to be known.

<p align="center"><img src="img/machine_learning/learning.gif" width="760" alt="Animation: the loss decreases while the predicted density changes from an almost flat distribution to the exact posterior"><br><em>Training of NPE for an event in the center of the detector. Before the training, the predicted density is almost flat. As the loss decreases, it approaches the exact posterior, which can be computed analytically in this simple case and is not used in the training.</em></p>

The posterior also depends on the **prior**, which is given by the distribution of the parameters in the training examples. We
use a uniform distribution of the energy. In the third block, we replace it by the energy spectrum of the antineutrinos.

## Normalizing flows

In general, a posterior is not Gaussian. For example, it can be asymmetric or have several maxima. **Normalizing flows**
describe such distributions by a change of variables. A variable $z$ with a standard normal distribution is related to the
energy by an increasing function $z = f(E)$, and the density of the energy is given by

```math
\hat p(E) = \mathcal{N}(f(E)) \, f'(E) ,
```

where $\mathcal{N}$ is the standard normal density. Except in the tails of the normal distribution, the density is high where
$f$ is steep and low where it is flat. In NPE, the network predicts the parameters of the function $f$ from the data $x$, and
the loss remains the same as before.

<p align="center"><img src="img/machine_learning/flow.gif" width="760" alt="Animation: a straight line is deformed into a curve, and the density of the energy changes from a Gaussian to a distribution with two maxima"><br><em>Normalizing flows in one dimension. The normal distribution of z (right) is fixed, and the function f relates it to the energy. When this function is deformed, the density of the energy (top) develops two maxima. The dashed lines indicate five fixed values of z.</em></p>

To draw a sample from the density, $z$ is drawn from the normal distribution and transformed with the inverse function
$E = f^{-1}(z)$.

## Several parameters

An event is described by its energy and its vertex. The joint density of the three parameters can always be written as a product
of three conditional densities:

```math
\hat p(E, x, y \mid \text{data}) = \hat p(E \mid \text{data}) \; \hat p(x \mid E, \text{data}) \; \hat p(y \mid E, x, \text{data}) .
```

Each factor is described by a one-dimensional flow, which depends on the data and on the preceding parameters. In this way, the
correlations between the parameters are included. Normalizing flows with this structure are called **autoregressive**. To draw a
sample, $E$ is drawn first, followed by $x$ for this value of $E$, and by $y$ for these values of $E$ and $x$.

We choose this order of the parameters for a practical reason. Since the energy is the first parameter, the factor
$\hat p(E \mid \text{data})$ is the posterior of the energy alone, marginalized over all vertices. We use this density in the third
block.

## Correspondence between machine learning and physics

| machine learning | data analysis in physics |
|:---|:---|
| network | fit function with a very large number of parameters |
| weights | fit parameters |
| loss $-\log \hat p$ | $-\ln \mathcal{L}$ per event |
| training | maximum likelihood fit |
| learning rate | step size of the minimization |
| epoch | one pass through all simulated events |
| training examples | simulated events with known true parameters |
| validation loss | $-\ln \mathcal{L}$ for events that are not used in the fit |
| overfitting | fit with too many parameters for the available data |
| prior | distribution of the generated parameters |
| NPE | fit of the posterior for all possible events simultaneously |

These concepts are applied in the notebook [0b_npe.ipynb](../notebooks/0b_npe.ipynb). Books and papers on each topic are given
in the [reading list](reading.md).
