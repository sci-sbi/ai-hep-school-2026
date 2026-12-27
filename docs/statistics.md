# Statistics on one page

Three ideas return in every block of the project: the likelihood, the unbinned likelihood and the coverage.

## Likelihood and posterior

The **likelihood** $L(\theta) = p(x \mid \theta)$ says how probable the observed data $x$ are for given parameters
$\theta$. The best fit is its maximum. A region with $-2 \Delta \ln L \lt 1$ around the best value of one parameter holds
the truth in about 68% of all experiments. For two parameters the limit is 2.3.

The **posterior** $p(\theta \mid x)$ says how probable the parameters are for given data. Bayes' theorem connects both:

```math
p(\theta \mid x) = \frac{p(x \mid \theta)\, \pi(\theta)}{p(x)}
```

The **prior** $\pi(\theta)$ is what you know before the measurement. In simulation-based inference it is also the
distribution from which you draw the parameters of the simulated events.

If the prior is flat, the posterior has the shape of the likelihood. This is the case for our training events. Their
energies are uniform between 0.8 and 9 MeV, and their vertices are uniform in the scintillator.

## From one event to many

An analysis has thousands of events. Every event $i$ is signal or background, and nobody knows which. With $N_s$ signal events
and $N_b$ background events the likelihood of all events is

```math
-2 \ln L = 2 (N_s + N_b) - 2 \sum_i \ln \left[ N_s\, p_s(x_i) + N_b\, p_b(x_i) \right]
```

Here $p_s$ and $p_b$ are the probability densities of a signal and of a background event. The first term comes from the Poisson fluctuation of
the total number. This is called the **extended unbinned likelihood**. A histogram does the same with counts in bins. A
histogram with very small bins and no cut gives the same result.

An unbinned analysis is not better by itself. It pays off when every event brings more than one number, for example its
energy and its radius. A histogram of the energy loses the radius. A histogram in energy and radius keeps it, but with every
further number the bins become more and the events in each of them fewer. An unbinned analysis needs no bins, only the
density of every event.

## The density of one event

What is $p_s(x_i)$ for the charges and times $x_i$ of one event? They do not tell the energy exactly, so all true energies
contribute:

```math
p_s(x_i) = \int p(x_i \mid E)\; p_s(E)\, dE \;\propto\; \int q_i(E)\, \frac{p_s(E)}{\pi(E)}\, dE
```

The second form uses Bayes' theorem. The posterior $q_i(E)$ of the event stands where the likelihood of the event was. The
constant in front is the same for signal and background, so it drops out of the fit.

This is the whole formula for the antineutrinos, because their vertices are uniform, as in the training. The background is
concentrated at the edge. Its density has one more factor in the integral: how much more likely a background event is at a
vertex than an antineutrino event, averaged over the posterior of the vertex.

<p align="center">
  <img src="img/statistics/one_event.gif" width="760" alt="Animation: the spectrum of the antineutrinos changes with the mass splitting, and the densities of two events with narrow posteriors follow it, one grows while the other one falls">
  <br>
  <em>Left: the spectrum for a changing mass splitting, and the posteriors of two events (their height is not to scale).
  Right: the density of both events, which is the spectrum averaged over their posteriors. Event A prefers a large mass
  splitting, event B a small one.</em>
</p>

This is the bridge from the reconstruction to the physics. A network gives the posterior of every event once. After that
you can ask any question about the spectrum $p_s(E)$, without a new training. Astronomers use the same step to learn
about all black holes from the posteriors of single gravitational waves
([PASA 36, e010](https://doi.org/10.1017/pasa.2019.2), [arXiv:1809.02293](https://arxiv.org/abs/1809.02293), Section 5).

## Coverage

<p align="center">
  <img src="img/statistics/coverage.gif" width="760" alt="Animation: the 68% intervals of the energy appear for one simulated event after another, blue if they hold the true energy and red if they miss it, and the fraction that holds it settles near 68%">
  <br>
  <em>Left: the 68% interval of the energy for one simulated event after another, minus the true energy. A blue interval
  holds the truth, a red one misses it. About one third must miss it. Right: the fraction of blue intervals so far.</em>
</p>

The 68% interval of a posterior is a **credible interval**, and 68% is its **credibility level**. It makes a claim: with 68%
probability the energy lies in this interval. For simulated events you know the truth, so you can count how often the claim
is right. This fraction is the **coverage**.

- Coverage equal to the credibility level: the posterior is **calibrated**.
- Coverage below it: the posterior is too narrow or shifted. It is **overconfident**.
- Coverage above it: the posterior is too wide. It is **conservative**: it wastes information, but it does not mislead.

<p align="center">
  <img src="img/statistics/widths.gif" width="760" alt="Animation: a posterior becomes narrower and wider than the correct one, and the curve of the coverage against the credibility level falls below the diagonal and rises above it">
  <br>
  <em>Left: a posterior that is too narrow, correct or too wide. Right: how often its intervals hold the truth, for every
  credibility level.</em>
</p>

With $N$ events the statistical uncertainty of the coverage is $\sqrt{p (1 - p) / N}$. For 68% and 1000 events this is 1.5%.

A good coverage on simulated events tells that the widths are correct on average. Two things it does not tell:

- **How much the network has learned.** An answer that is always the prior has a perfect coverage and says nothing about the
  event. The loss tells the difference.
- **Whether the simulation is right.** For this you need real events with a known truth, for example from a calibration
  source.

## Closure test

An analysis also makes claims, for example that $\sin^2 \theta_{12}$ is $0.31 \pm 0.01$. You test them in the same way. Simulate
many complete data sets with a known truth, analyze each one, and look at the results. Their mean must be the truth, and
their spread must be the claimed uncertainty. Do this before you look at the real data.
