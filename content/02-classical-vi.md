---
id: m2
title: Classical VI: ELBO, CAVI and stochastic VI
hours: 2.0
code: m2_cavi
examples: examples/m2_cavi_svi.py
---

Chapter 1 maximised the ELBO over *all* distributions, which only works when the posterior is tractable. Variational inference proper restricts $q$ to a tractable family $\mathcal{Q}$ and solves

$$
q^\star = \arg\max_{q\in\mathcal{Q}} \mathcal{L}(q) = \arg\min_{q\in\mathcal{Q}}\mathrm{KL}\big(q(z)\,\|\,p(z\mid x)\big).
$$

This chapter does it by hand on conjugate models, where every update is closed-form, then scales it to large data with stochastic natural gradients.

**Reading (50 min).** Blei, Kucukelbir & McAuliffe, "Variational Inference: A Review for Statisticians" (JASA 2017), §1–5 — the best single entry point; Bishop *PRML* §10.1–10.2; Hoffman, Blei, Wang & Paisley, "Stochastic Variational Inference" (JMLR 2013), §1–3.

## The mean-field family

The workhorse family is fully factorised: $q(z) = \prod_j q_j(z_j)$. No functional form is assumed for each $q_j$; the form falls out of the optimisation. Holding all factors but one fixed, the ELBO as a functional of $q_j$ is

$$
\mathcal{L}(q_j) = \mathbb{E}_{q_j}\Big[\mathbb{E}_{q_{-j}}[\log p(x,z)]\Big] - \mathbb{E}_{q_j}[\log q_j] + \text{const},
$$

which is (minus) the free energy of Chapter 1 with energy $-\mathbb{E}_{q_{-j}}[\log p(x,z)]$. The Boltzmann template gives the optimal factor immediately:

$$
\log q_j^\star(z_j) = \mathbb{E}_{q_{-j}}\big[\log p(x,z)\big] + \text{const}.
$$

**Coordinate-ascent VI (CAVI)** cycles through the factors applying this update. Each update maximises the ELBO in one coordinate, so the ELBO is monotone non-decreasing — your single best debugging signal. If your ELBO ever goes down, there is a bug in an update or in the ELBO computation.

## Conditional conjugacy

When does the update have a closed form? Suppose each *complete conditional* $p(z_j\mid z_{-j},x)$ is in an exponential family with natural parameter $\eta_j(z_{-j},x)$. Then $\log p(x,z) = \log p(z_j\mid z_{-j},x) + \text{terms without } z_j$, and

$$
\log q_j^\star(z_j) = \log h(z_j) + \mathbb{E}_{q_{-j}}\big[\eta_j(z_{-j},x)\big]^\top T(z_j) + \text{const}.
$$

So $q_j^\star$ is in the *same* family as the complete conditional, with natural parameter equal to the **expected** natural parameter. This covers mixtures, LDA, hierarchical regression, HMMs and much more.

## A worked model: Bayesian mixture of Gaussians

Following Blei et al. §3: $\mu_k\sim\mathcal{N}(0,\sigma^2 I)$, $c_i\sim\mathrm{Cat}(1/K)$, $x_i\mid c_i,\mu\sim\mathcal{N}(\mu_{c_i}, I)$. Take $q(\mu_k)=\mathcal{N}(m_k, s_k^2 I)$ and $q(c_i)=\mathrm{Cat}(\varphi_i)$. Exercise m2-e3 derives the updates

$$
\varphi_{ik}\propto\exp\Big(x_i^\top m_k - \tfrac12\big(D s_k^2 + \|m_k\|^2\big)\Big),\qquad
s_k^2 = \Big(\tfrac1{\sigma^2} + \sum_i\varphi_{ik}\Big)^{-1},\qquad
m_k = s_k^2\sum_i\varphi_{ik}x_i .
$$

Compare with EM for a GMM: the responsibilities now account for uncertainty in $\mu_k$ (the $Ds_k^2$ term), and the means are shrunk toward the prior.

## What mean field gets wrong

Mean field ignores posterior correlations, and the reverse KL makes the error systematic: $q$ **underestimates posterior variance**. For a Gaussian target $\mathcal{N}(\mu,\Lambda^{-1})$, the optimal factor $q_j$ has variance $1/\Lambda_{jj}$ — the *conditional* variance — which is smaller than the marginal variance $(\Lambda^{-1})_{jj}$ whenever $z_j$ is correlated with anything. The mean is exact; the uncertainty is not.

::: animation meanfield-gauss
CAVI on a correlated 2-D Gaussian. Each step updates one coordinate, so the path of the mean zig-zags along the axes toward the true mean. The orange contours are the converged $q$: correctly centred, but much too narrow along the correlated direction. Raise the correlation $\rho$ to see convergence slow down and the variance error grow.
:::

## Stochastic variational inference

CAVI touches every data point in every iteration. In models with **global** variables $\beta$ (cluster means, topics) and **local** variables $z_i$ (one per data point), Hoffman et al. observed that

1. the natural gradient of the ELBO with respect to the global natural parameter $\lambda$ is simply $\hat\lambda - \lambda$, where $\hat\lambda$ is the CAVI target $\mathbb{E}[\eta_g(z,x)]$;
2. $\hat\lambda$ is a sum over data points, so a minibatch scaled by $N/B$ gives an unbiased estimate.

A natural-gradient step with size $\rho_t$ is then a weighted average, $\lambda\leftarrow(1-\rho_t)\lambda + \rho_t\hat\lambda_{\text{batch}}$, and Robbins–Monro step sizes $\rho_t = (t+\tau)^{-\kappa}$ with $\kappa\in(0.5,1]$ guarantee convergence. SVI made VI practical on millions of documents, and its two ideas — stochastic optimisation of the ELBO and natural-gradient preconditioning — reappear in every later chapter.

The natural gradient is the ordinary gradient preconditioned by the inverse Fisher information of $q$. For exponential families the Fisher information is $\nabla^2 A(\lambda)$, which is exactly what cancels in point 1. Steps in natural parameters therefore respect the geometry of distributions instead of the arbitrary geometry of the parameterisation.

::: exercise m2-e1
title: The optimal mean-field factor
points: 8
--- prompt
Let $q(z) = \prod_j q_j(z_j)$. Show that, with all factors except $q_j$ held fixed, the ELBO is maximised by $\log q_j^\star(z_j) = \mathbb{E}_{q_{-j}}[\log p(x,z)] + \text{const}$. Write the ELBO as a negative KL between $q_j$ and a suitably normalised distribution.
--- solution
Split the ELBO: $\mathcal{L} = \mathbb{E}_q[\log p(x,z)] - \sum_i\mathbb{E}_{q_i}[\log q_i]$. Using independence under $q$,
$$\mathcal{L} = \int q_j(z_j)\,\underbrace{\mathbb{E}_{q_{-j}}[\log p(x,z)]}_{=: \log\tilde p_j(z_j) + \log C}\,dz_j - \int q_j\log q_j\,dz_j + \text{const},$$
where $\tilde p_j(z_j) = \exp(\mathbb{E}_{q_{-j}}[\log p(x,z)])/C$ is normalised by $C$. Then
$$\mathcal{L} = -\mathrm{KL}(q_j\,\|\,\tilde p_j) + \text{const},$$
with constants independent of $q_j$. The KL is minimised (to zero) by $q_j = \tilde p_j$, i.e. $\log q_j^\star = \mathbb{E}_{q_{-j}}[\log p(x,z)] - \log C$.
--- rubric
- Uses factorisation to separate the terms depending on $q_j$ (entropy of other factors is constant).
- Defines the normalised $\tilde p_j \propto \exp\mathbb{E}_{q_{-j}}\log p$ and writes the ELBO as $-\mathrm{KL}(q_j\|\tilde p_j)$ + const (a Lagrange/functional-derivative route is also full credit).
- Concludes the optimum and notes it is global for that coordinate.
:::

::: exercise m2-e2
title: CAVI for the Normal–Gamma model
points: 10
--- prompt
Data $x_1..x_N \sim \mathcal{N}(\mu, \tau^{-1})$ with prior $\mu\mid\tau\sim\mathcal{N}(\mu_0, (\lambda_0\tau)^{-1})$ and $\tau\sim\mathrm{Gamma}(a_0,b_0)$. Using $q(\mu,\tau) = q(\mu)q(\tau)$, derive the CAVI updates: show $q(\mu) = \mathcal{N}(\mu_N, \lambda_N^{-1})$ and $q(\tau)=\mathrm{Gamma}(a_N,b_N)$, and give $\mu_N,\lambda_N,a_N,b_N$ in terms of moments of the other factor.
--- solution
$\log p = \tfrac N2\log\tau - \tfrac\tau2\sum_n(x_n-\mu)^2 + \tfrac12\log(\lambda_0\tau) - \tfrac{\lambda_0\tau}2(\mu-\mu_0)^2 + (a_0-1)\log\tau - b_0\tau + \text{const}$.

**$q(\mu)$:** keep terms in $\mu$, take $\mathbb{E}_\tau$:
$$\log q(\mu) = -\tfrac{\mathbb{E}[\tau]}2\Big[\sum_n(x_n-\mu)^2 + \lambda_0(\mu-\mu_0)^2\Big] + \text{const},$$
a quadratic in $\mu$: Gaussian with precision $\lambda_N = (\lambda_0+N)\mathbb{E}[\tau]$ and mean $\mu_N = \dfrac{\lambda_0\mu_0 + N\bar x}{\lambda_0+N}$.

**$q(\tau)$:** keep terms in $\tau$, take $\mathbb{E}_\mu$:
$$\log q(\tau) = \Big(a_0 - 1 + \tfrac{N+1}2\Big)\log\tau - \tau\Big(b_0 + \tfrac12\mathbb{E}_\mu\Big[\sum_n(x_n-\mu)^2 + \lambda_0(\mu-\mu_0)^2\Big]\Big) + \text{const},$$
a Gamma with $a_N = a_0 + \frac{N+1}2$ and $b_N = b_0 + \tfrac12\mathbb{E}_\mu[\cdots]$, where the expectation uses $\mathbb{E}[\mu]=\mu_N$, $\mathbb{E}[\mu^2]=\mu_N^2+\lambda_N^{-1}$. Iterate: $\mathbb{E}[\tau]=a_N/b_N$ feeds $\lambda_N$, which feeds $b_N$. Note $\mu_N$ and $a_N$ do not change across iterations.
--- rubric
- Correct log joint including the $\tfrac12\log\tau$ from the prior on $\mu$.
- $q(\mu)$ Gaussian with $\mu_N$ and $\lambda_N=(\lambda_0+N)\mathbb{E}[\tau]$.
- $q(\tau)$ Gamma with $a_N = a_0+(N+1)/2$ and $b_N$ using second moments of $q(\mu)$.
- Notes the coupling between updates (iterate to convergence).
:::

::: exercise m2-e3
title: CAVI for the Bayesian mixture
points: 10
--- prompt
For the model $\mu_k\sim\mathcal{N}(0,\sigma^2 I_D)$, $c_i\sim\mathrm{Cat}(1/K)$, $x_i\mid c_i,\mu\sim\mathcal{N}(\mu_{c_i}, I_D)$, with $q(\mu_k)=\mathcal{N}(m_k, s_k^2 I)$ and $q(c_i) = \mathrm{Cat}(\varphi_i)$, derive the CAVI updates for $\varphi_{ik}$, $m_k$ and $s_k^2$.
--- solution
**$q(c_i)$:** $\log q(c_i=k) = \mathbb{E}_{q(\mu_k)}[\log p(x_i\mid\mu_k)] + \text{const} = -\tfrac12\mathbb{E}\|x_i-\mu_k\|^2 + \text{const}$. With $\mathbb{E}\|\mu_k\|^2 = \|m_k\|^2 + Ds_k^2$,
$$\varphi_{ik}\propto\exp\big(x_i^\top m_k - \tfrac12(\|m_k\|^2+Ds_k^2)\big).$$
**$q(\mu_k)$:** $\log q(\mu_k) = -\frac{\|\mu_k\|^2}{2\sigma^2} - \tfrac12\sum_i\varphi_{ik}\|x_i-\mu_k\|^2 + \text{const}$, using $\mathbb{E}[\mathbb{1}(c_i=k)] = \varphi_{ik}$. Completing the square: precision $\frac1{\sigma^2}+\sum_i\varphi_{ik}$ (times $I$), so
$$s_k^2 = \Big(\tfrac{1}{\sigma^2}+\sum_i\varphi_{ik}\Big)^{-1},\qquad m_k = s_k^2\sum_i\varphi_{ik}x_i.$$
--- rubric
- Writes the log joint with indicator $\mathbb{1}(c_i=k)$ and takes the right expectations.
- $\varphi$ update includes the $Ds_k^2$ variance correction.
- Gaussian $q(\mu_k)$ with correct precision and mean.
:::

::: exercise m2-e4
title: The natural gradient is a weighted average
points: 8
--- prompt
Let a global variational factor $q(\beta\mid\lambda)$ be in an exponential family with natural parameter $\lambda$ and log-partition $A$, and suppose (conditional conjugacy) the ELBO as a function of $\lambda$ is $\mathcal{L}(\lambda) = \nabla A(\lambda)^\top(\hat\lambda - \lambda) + A(\lambda) + \text{const}$, where $\hat\lambda$ does not depend on $\lambda$. Compute $\nabla_\lambda\mathcal{L}$, then the natural gradient $\tilde\nabla_\lambda\mathcal{L} = (\nabla^2A(\lambda))^{-1}\nabla_\lambda\mathcal{L}$, and show a natural-gradient step of size $\rho$ gives $\lambda\leftarrow(1-\rho)\lambda+\rho\hat\lambda$.
--- solution
Differentiate: $\nabla_\lambda\mathcal{L} = \nabla^2A(\lambda)(\hat\lambda-\lambda) - \nabla A(\lambda) + \nabla A(\lambda) = \nabla^2A(\lambda)(\hat\lambda - \lambda)$.

The Fisher information of an exponential family in its natural parameterisation is $\nabla^2A(\lambda)$, so
$$\tilde\nabla_\lambda\mathcal{L} = (\nabla^2A)^{-1}\nabla^2A\,(\hat\lambda-\lambda) = \hat\lambda - \lambda.$$
A step $\lambda\leftarrow\lambda+\rho(\hat\lambda-\lambda) = (1-\rho)\lambda + \rho\hat\lambda$. With $\rho=1$ this is exactly the CAVI update; SVI replaces $\hat\lambda$ with an unbiased minibatch estimate and uses $\rho_t\to0$.
--- rubric
- Correct ordinary gradient, with the two $\nabla A$ terms cancelling.
- Identifies the Fisher information as $\nabla^2A$ and obtains $\hat\lambda-\lambda$.
- Writes the convex-combination update and connects $\rho=1$ to CAVI.
:::

::: exercise m2-e5
title: Mean field underestimates variance
points: 8
--- prompt
Let $p(z) = \mathcal{N}(\mu, \Lambda^{-1})$ in $\mathbb{R}^2$. Using the optimal-factor formula, show that the mean-field factors are $q_j = \mathcal{N}(m_j, \Lambda_{jj}^{-1})$, find the fixed point of the means, and show $\Lambda_{jj}^{-1}\le(\Lambda^{-1})_{jj}$ with equality iff $\Lambda_{12}=0$.
--- solution
$\log p = -\tfrac12(z-\mu)^\top\Lambda(z-\mu)+\text{const}$. Keeping terms in $z_1$ and averaging over $q_2$:
$$\log q_1(z_1) = -\tfrac12\Lambda_{11}z_1^2 + z_1\big(\Lambda_{11}\mu_1 - \Lambda_{12}(m_2-\mu_2)\big)+\text{const},$$
so $q_1 = \mathcal{N}(m_1, \Lambda_{11}^{-1})$ with $m_1 = \mu_1 - \Lambda_{11}^{-1}\Lambda_{12}(m_2-\mu_2)$; symmetrically for $q_2$. The fixed point $m=\mu$ satisfies both equations, and it is unique when $\Lambda_{12}^2 < \Lambda_{11}\Lambda_{22}$ (guaranteed by positive definiteness).

Marginal variance: $(\Lambda^{-1})_{11} = \frac{\Lambda_{22}}{\Lambda_{11}\Lambda_{22}-\Lambda_{12}^2}$. Then
$$(\Lambda^{-1})_{11} - \Lambda_{11}^{-1} = \frac{\Lambda_{12}^2}{\Lambda_{11}(\Lambda_{11}\Lambda_{22}-\Lambda_{12}^2)}\ge0,$$
with equality iff $\Lambda_{12}=0$. With correlation $\rho$ and unit variances, $q$'s variance is $1-\rho^2$.
--- rubric
- Derives Gaussian factors with variance $1/\Lambda_{jj}$ and the mean update.
- Shows $m=\mu$ is the fixed point (uniqueness argument a bonus).
- Correct comparison with the marginal variance and the equality condition.
:::
