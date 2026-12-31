# Statistical methods

This page summarizes the statistical methods of the project, i.e., the likelihood of a single event, the likelihood of many
events, and the tests of posteriors and of complete analyses.

## Likelihood and posterior

The **likelihood** $p(x \mid \theta)$ is the probability of the observed data $x$ as a function of the parameters $\theta$. For a
complete dataset, it is denoted by $\mathcal{L}(\theta)$. The best-fit parameters are given by its maximum. For a single
parameter, the region with $-2 \Delta \ln \mathcal{L} \lt 1$ around the best-fit value contains the true value in about 68% of all
experiments. For two parameters, the corresponding threshold is 2.3.

The **posterior** $p(\theta \mid x)$ is the probability density of the parameters for the observed data. It is related to the
likelihood by Bayes' theorem:

```math
p(\theta \mid x) = \frac{p(x \mid \theta)\, p(\theta)}{p(x)} ,
```

where the **prior** $p(\theta)$ describes the knowledge about the parameters before the measurement. In simulation-based
inference, the prior is also the distribution from which the parameters of the simulated events are drawn.

For a uniform prior, the posterior is proportional to the likelihood. This is the case for our training events, since their
energies are uniform between 0.8 and 9 MeV and their vertices are uniform in the scintillator.

## Extended unbinned likelihood

The data of the experiment consist of thousands of events, each of which is either signal or background. For $N_s$ expected
signal events and $N_b$ expected background events, the likelihood of all events is given by

```math
-2 \ln \mathcal{L} = 2 (N_s + N_b) - 2 \sum_i \ln \left[ N_s\, p_s(x_i) + N_b\, p_b(x_i) \right] ,
```

where $p_s$ and $p_b$ are the probability densities of the signal and of the background. The first term results from the Poisson
distribution of the total number of events. This expression is called the **extended unbinned likelihood**. If there are several
types of background, each of them contributes its own term to the sum in the brackets. The fit of a histogram is based on the
number of events in each bin instead, and it becomes equivalent for very small bins.

An unbinned analysis is advantageous if each event is described by more than one observable, e.g., by its energy and its radius.
A histogram of the energy does not contain the information about the radius. A two-dimensional histogram contains it, but the
number of bins grows rapidly with each additional observable, and the number of events per bin decreases accordingly. In
contrast, the unbinned likelihood requires only the density of each event.

## Density of a single event

The density $p_s(x_i)$ refers to the charges and the first hit times $x_i$ of an event. Since they do not determine the energy
exactly, all true energies contribute:

```math
p_s(x_i) = \int p(x_i \mid E)\; p_s(E)\, dE \;\propto\; \int p(E \mid x_i)\, \frac{p_s(E)}{p(E)}\, dE .
```

In the second expression, we use Bayes' theorem to replace the likelihood of the event by its posterior $p(E \mid x_i)$. The
constant of proportionality is the same for all types of events, and therefore it does not affect the fit.

This formula is sufficient for the antineutrinos and for the uniform background, because their vertices are uniform, as in the
training dataset. The accidental coincidences, however, are concentrated near the edge. Their density contains an additional
factor in the integral, namely the ratio of their vertex density to the uniform one, averaged over the posterior of the vertex.

<p align="center">
  <img src="img/statistics/one_event.gif" width="760" alt="Animation: the spectrum of the antineutrinos changes with the mass splitting. The densities of two events with narrow posteriors change accordingly, one of them increases while the other one decreases">
  <br>
  <em>Left: spectrum of the antineutrinos for a varying mass splitting, together with the posteriors of two events (not to scale).
  Right: density of both events, i.e., the spectrum averaged over their posteriors. Event A favors a large mass splitting, while
  event B favors a small one.</em>
</p>

This relation connects the event reconstruction with the physics analysis. The posterior of each event is computed only once and
can then be used for any spectrum $p_s(E)$ without a new training. The same approach is used in astronomy to infer the
properties of the population of black holes from the posteriors of single gravitational-wave events ([PASA 36,
e010](https://doi.org/10.1017/pasa.2019.2), [arXiv:1809.02293](https://arxiv.org/abs/1809.02293), Section 5).

## Coverage of the posteriors

<p align="center">
  <img src="img/statistics/coverage.gif" width="760" alt="Animation: 68% intervals of the energy for simulated events, blue if they contain the true energy and red otherwise. The fraction of intervals that contain it approaches 68%">
  <br>
  <em>Left: 68% intervals of the energy for simulated events, relative to the true energy. Intervals that contain the true energy
  are shown in blue, and the others in red. Right: fraction of intervals that contain the true energy as a function of the number
  of events.</em>
</p>

An interval that contains the parameter with a posterior probability of 68% is called a **credible interval** with a
**credibility level** of 68%. For simulated events, the true value is known. Thus, the fraction of events whose interval
contains the true value can be determined, which is called the **coverage**. Three cases can be distinguished:

- If the coverage is equal to the credibility level, the posterior is **calibrated**.
- If the coverage is lower, the posterior is too narrow or biased. It is then called **overconfident**.
- If the coverage is higher, the posterior is too wide. It is then called **underconfident**. The uncertainties are overestimated,
  but the results are not misleading.

<p align="center">
  <img src="img/statistics/widths.gif" width="760" alt="Animation: a posterior becomes narrower and wider than the correct one, and the curve of the coverage as a function of the credibility level lies below and above the diagonal, respectively">
  <br>
  <em>Left: posterior that is too narrow, correct, or too wide. Right: corresponding coverage as a function of the credibility
  level.</em>
</p>

For $N$ events, the statistical uncertainty of a coverage $p$ is $\sqrt{p (1 - p) / N}$. For example, it is 1.5% for a
credibility level of 68% and 1,000 events.

A correct coverage for simulated events shows that the widths of the posteriors are correct on average. However, it does not
quantify how much information the posteriors contain. For example, a network that always returns the prior has a perfect
coverage, although it extracts no information from the event. This case is identified by the loss.

In addition, the coverage for simulated events does not test the simulation itself. For this purpose, we need measured events
with known parameters, e.g., from a calibration source.

## Closure test

The result of an analysis, e.g., $\sin^2 \theta_{12} = 0.31 \pm 0.01$, can be tested in the same way. In a **closure test**, we
simulate and analyze many complete datasets with known oscillation parameters. The mean of the estimates should agree with the
true value, and their variability should agree with the estimated uncertainty. We perform this test before we apply the analysis to
the data of the experiment.
