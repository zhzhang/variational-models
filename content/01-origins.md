---
id: m1
title: Origins: free energy, EM and mean field
hours: 2.0
code: m1_em
examples: examples/m1_em_gmm.py
---

The evidence lower bound did not start in machine learning. It is the negative **variational free energy** of statistical physics, and expectation–maximisation is coordinate ascent on it. Seeing this lineage once makes every later bound in the course look like the same object in different clothes.

**Reading (55 min).** Bishop *PRML* §9.2–9.4; Neal & Hinton, "A View of the EM Algorithm that Justifies Incremental, Sparse, and Other Variants" (1998); Jordan, Ghahramani, Jaakkola & Saul, "An Introduction to Variational Methods for Graphical Models" (1999), §1–4. Optional: MacKay, *Information Theory, Inference, and Learning Algorithms*, ch. 33.

## A short history

The **calculus of variations** (Euler, Lagrange, 18th century) optimises functionals: functions of functions, such as the length of a curve. "Variational" in "variational inference" means exactly this: we optimise over a *distribution* $q$, which is a function.

In statistical mechanics, a system with states $z$ and energy $E(z)$ at inverse temperature $\beta$ has Boltzmann distribution $p(z) = e^{-\beta E(z)}/Z$, with partition function $Z = \sum_z e^{-\beta E(z)}$ and free energy $F = -\beta^{-1}\log Z$. Computing $Z$ is usually intractable. Gibbs, and later Bogoliubov and Feynman, showed that for *any* trial distribution $q$,

$$
F_q \;=\; \mathbb{E}_q[E(z)] - \beta^{-1} H(q) \;\ge\; F,
$$

with equality iff $q = p$. Minimising $F_q$ over a tractable family of $q$ gives both an approximation to $p$ and an upper bound on $F$. Choosing $q$ fully factorised gives **mean-field theory** (Weiss, 1907, for ferromagnets).

Dempster, Laird and Rubin (1977) unified many maximum-likelihood algorithms with missing data as **EM**. Neal and Hinton (1998) showed EM is coordinate descent on a free energy, which immediately justified partial E-steps and incremental variants. Peterson and Anderson (1987) and Hinton and van Camp (1993) had already brought mean-field ideas into neural networks, and Jordan et al. (1999) set out the general variational framework for graphical models that Chapter 2 builds on.

## The decomposition

Take a latent-variable model $p_\theta(x, z)$. For any distribution $q(z)$ with the right support,

$$
\log p_\theta(x) = \underbrace{\mathbb{E}_{q(z)}\big[\log p_\theta(x,z) - \log q(z)\big]}_{\mathcal{L}(q,\theta)\ \text{(ELBO)}} \;+\; \mathrm{KL}\big(q(z)\,\|\,p_\theta(z\mid x)\big).
$$

Since KL is non-negative, $\mathcal{L}$ is a lower bound on the log evidence, and the gap is exactly the KL from $q$ to the true posterior. In physics notation, set $\beta = 1$ and $E(z) = -\log p_\theta(x,z)$. Then $p_\theta(z\mid x)$ is the Boltzmann distribution, $Z = p_\theta(x)$, and $\mathcal{L}(q,\theta) = -F_q$. The ELBO *is* the negative variational free energy.

::: animation elbo-gap
A one-dimensional latent model with a Gaussian $q(z)=\mathcal{N}(m, s^2)$. The bar on the right always has the same total height, $\log p(x)$, and is split into the ELBO and the KL gap. Move $m$ and $s$: the ELBO is maximised exactly where the KL gap vanishes, at the true posterior.
:::

## EM as coordinate ascent

Maximising $\mathcal{L}(q, \theta)$ alternately in $q$ and in $\theta$ gives EM.

- **E-step.** Holding $\theta$ fixed, $\log p_\theta(x)$ does not depend on $q$, so maximising $\mathcal{L}$ over $q$ is minimising the KL. The optimum is $q(z) = p_\theta(z\mid x)$, which closes the gap.
- **M-step.** Holding $q$ fixed, $\mathcal{L}(q,\theta) = \mathbb{E}_q[\log p_\theta(x,z)] + H(q)$, and $H(q)$ does not depend on $\theta$. So we maximise the expected complete-data log-likelihood.

The log-likelihood can never decrease: after the E-step it equals $\mathcal{L}$, the M-step raises $\mathcal{L}$, and $\mathcal{L}$ is always below $\log p$. This also shows why exact EM needs a tractable posterior. When $p_\theta(z\mid x)$ is intractable, as with a neural-network decoder, we restrict $q$ to a family and the E-step becomes an optimisation problem: that is variational EM, and eventually the VAE.

For a Gaussian mixture, $z_n\in\{1,\dots,K\}$ and the posterior is a categorical "responsibility" vector $r_{nk} = p(z_n=k\mid x_n)$. The M-step is a weighted maximum-likelihood fit of each Gaussian.

::: animation em-gmm
EM on a two-dimensional mixture of three Gaussians. Each frame is one E-step plus one M-step; points are coloured by responsibility. The trace below shows the log-likelihood, which rises monotonically and flattens at a local optimum. Press "new data" to restart from a fresh initialisation; occasionally EM gets stuck with two components sharing a cluster.
:::

## The Boltzmann template

The E-step had a closed form because the optimum over *all* $q$ is the posterior. A more general tool, which gives every mean-field update you will meet, is this: among distributions with a fixed expected energy, the entropy is maximised by a Boltzmann distribution, $q^\star \propto e^{-\beta E}$. Equivalently, the minimiser of $\mathbb{E}_q[E] - H(q)$ over all $q$ is $q^\star \propto e^{-E}$. Exercise m1-e4 asks you to prove this with a Lagrange multiplier. Chapter 2 applies it one factor at a time.

## Mean field for the Ising model

For spins $s_i\in\{-1,+1\}$ with $E(s) = -\tfrac12\sum_{ij}J_{ij}s_is_j - \sum_i h_i s_i$, take $q(s) = \prod_i q_i(s_i)$ with means $m_i = \mathbb{E}_q[s_i]$. The variational free energy becomes a function of the $m_i$ alone, and its stationary points satisfy the self-consistency equations

$$
m_i = \tanh\!\Big(\beta\Big(\sum_j J_{ij}m_j + h_i\Big)\Big).
$$

Each spin feels the *average* field of its neighbours: that is the "mean field". On a grid with 4 neighbours and $J=1$, $h=0$, mean field predicts a phase transition at $\beta_c = 1/4$ (the true 2-D critical point is $\beta_c \approx 0.44$; mean field is qualitatively right and quantitatively off, a pattern you will see again with mean-field VI).

::: exercise m1-e1
title: Two derivations of the ELBO
points: 10
--- prompt
Derive $\log p(x) = \mathcal{L}(q) + \mathrm{KL}(q(z)\|p(z\mid x))$, where $\mathcal{L}(q) = \mathbb{E}_q[\log p(x,z) - \log q(z)]$, in two ways:

(a) by applying Jensen's inequality to $\log p(x) = \log \int p(x,z)\,dz$, which shows $\mathcal{L}\le\log p(x)$;

(b) by direct algebra using $p(x,z) = p(z\mid x)\,p(x)$, which gives the identity exactly.

Say which derivation tells you the size of the gap, and when the bound is tight.
--- solution
**(a)** Multiply and divide by $q$:
$$\log p(x) = \log\int q(z)\frac{p(x,z)}{q(z)}dz = \log \mathbb{E}_q\Big[\frac{p(x,z)}{q(z)}\Big] \ge \mathbb{E}_q\Big[\log\frac{p(x,z)}{q(z)}\Big] = \mathcal{L}(q)$$
by concavity of log. This gives the inequality only.

**(b)** Using $\log p(x,z) = \log p(z\mid x) + \log p(x)$ and that $\log p(x)$ is constant in $z$:
$$\mathcal{L}(q) = \mathbb{E}_q[\log p(z\mid x) + \log p(x) - \log q(z)] = \log p(x) - \mathbb{E}_q\Big[\log\frac{q(z)}{p(z\mid x)}\Big] = \log p(x) - \mathrm{KL}(q\|p(z\mid x)).$$

Derivation (b) identifies the gap exactly as $\mathrm{KL}(q\|p(z\mid x))$. The bound is tight iff $q(z) = p(z\mid x)$ a.e. (consistent with (a): Jensen is tight iff $p(x,z)/q(z) = p(x)$ is constant in $z$ under $q$, which is the same condition).
--- rubric
- (a) Correct importance-weight form and Jensen in the correct direction.
- (b) Correct substitution of Bayes' rule and identification of the KL term with the right sign and argument order.
- States that (b) gives the exact gap and that tightness holds iff $q$ equals the posterior.
:::

::: exercise m1-e2
title: EM never decreases the likelihood
points: 8
--- prompt
Using the decomposition from m1-e1, show that one EM iteration (E-step $q \leftarrow p(z\mid x,\theta^{\text{old}})$, then M-step $\theta^{\text{new}} = \arg\max_\theta \mathbb{E}_q[\log p(x,z\mid\theta)]$) satisfies $\log p(x\mid\theta^{\text{new}}) \ge \log p(x\mid\theta^{\text{old}})$. Explain why the M-step can ignore the entropy term.
--- solution
After the E-step, the KL is zero, so $\mathcal{L}(q,\theta^{\text{old}}) = \log p(x\mid\theta^{\text{old}})$.

Write $\mathcal{L}(q,\theta) = \mathbb{E}_q[\log p(x,z\mid\theta)] + H(q)$. With $q$ fixed, $H(q)$ does not depend on $\theta$, so maximising $\mathcal{L}$ in $\theta$ is maximising the expected complete-data log-likelihood. Hence $\mathcal{L}(q,\theta^{\text{new}}) \ge \mathcal{L}(q,\theta^{\text{old}})$.

Finally, for any $q$ and $\theta$, $\log p(x\mid\theta) \ge \mathcal{L}(q,\theta)$. Chaining:
$$\log p(x\mid\theta^{\text{new}}) \ge \mathcal{L}(q,\theta^{\text{new}}) \ge \mathcal{L}(q,\theta^{\text{old}}) = \log p(x\mid\theta^{\text{old}}).$$
--- rubric
- E-step makes the bound tight at $\theta^{\text{old}}$.
- Splits $\mathcal{L}$ into expected complete-data log-likelihood plus entropy, and notes the entropy is $\theta$-independent.
- The three-link chain of inequalities, in the right order.
:::

::: exercise m1-e3
title: EM updates for a Gaussian mixture
points: 10
--- prompt
For $p(x_n, z_n=k) = \pi_k\,\mathcal{N}(x_n\mid\mu_k,\Sigma_k)$, $n=1..N$, derive the E-step responsibilities $r_{nk}$ and the M-step updates for $\pi_k$, $\mu_k$ and $\Sigma_k$. Remember the constraint $\sum_k\pi_k = 1$.
--- solution
**E-step.** $r_{nk} = p(z_n=k\mid x_n) = \dfrac{\pi_k\mathcal{N}(x_n\mid\mu_k,\Sigma_k)}{\sum_j\pi_j\mathcal{N}(x_n\mid\mu_j,\Sigma_j)}$.

**M-step.** Maximise $Q = \sum_n\sum_k r_{nk}\big[\log\pi_k + \log\mathcal{N}(x_n\mid\mu_k,\Sigma_k)\big]$. Let $N_k = \sum_n r_{nk}$.

- $\pi_k$: add $\lambda(\sum_k\pi_k - 1)$; $\partial/\partial\pi_k$: $N_k/\pi_k + \lambda = 0$, so $\pi_k\propto N_k$ and $\pi_k = N_k/N$.
- $\mu_k$: $\nabla_{\mu_k}Q = \sum_n r_{nk}\Sigma_k^{-1}(x_n-\mu_k) = 0 \Rightarrow \mu_k = \frac{1}{N_k}\sum_n r_{nk}x_n$.
- $\Sigma_k$: differentiate w.r.t. $\Sigma_k^{-1}$ using $\partial\log|\Sigma^{-1}|/\partial\Sigma^{-1} = \Sigma$ and $\partial\,a^\top\Sigma^{-1}a/\partial\Sigma^{-1} = aa^\top$: $\tfrac12\sum_n r_{nk}\big[\Sigma_k - (x_n-\mu_k)(x_n-\mu_k)^\top\big] = 0$, so $\Sigma_k = \frac1{N_k}\sum_n r_{nk}(x_n-\mu_k)(x_n-\mu_k)^\top$.
--- rubric
- Responsibilities via Bayes' rule.
- Weights via a Lagrange multiplier (or equivalent argument) giving $N_k/N$.
- Weighted mean and weighted covariance, with a valid matrix-calculus justification for the covariance.
:::

::: exercise m1-e4
title: The Boltzmann distribution maximises entropy
points: 8
--- prompt
Using the calculus of variations, find the density $q$ that minimises $F[q] = \int q(z)E(z)\,dz + \int q(z)\log q(z)\,dz$ subject to $\int q = 1$. Then show directly that $F[q] = -\log Z + \mathrm{KL}(q\|q^\star)$, where $q^\star$ is your minimiser and $Z = \int e^{-E}$.
--- solution
Lagrangian $\mathcal{J}[q] = \int q(E + \log q)\,dz + \lambda(\int q\,dz - 1)$. The functional derivative is $\delta\mathcal{J}/\delta q(z) = E(z) + \log q(z) + 1 + \lambda$. Setting it to zero gives $q(z) = e^{-1-\lambda}e^{-E(z)}$; normalisation fixes $e^{-1-\lambda} = 1/Z$, so $q^\star(z) = e^{-E(z)}/Z$.

Directly: $\log q^\star = -E - \log Z$, so $E = -\log q^\star - \log Z$. Substituting,
$$F[q] = \int q(-\log q^\star - \log Z) + \int q\log q = -\log Z + \int q\log\frac{q}{q^\star} = -\log Z + \mathrm{KL}(q\|q^\star).$$
So $F \ge -\log Z$ with equality iff $q = q^\star$, which also confirms the stationary point is the global minimum.
--- rubric
- Correct Lagrangian and functional derivative (including the $+1$ from $q\log q$).
- Solves to $q^\star\propto e^{-E}$ and normalises.
- Shows $F = -\log Z + \mathrm{KL}$ and draws the conclusion that this is the global minimum.
:::

::: exercise m1-e5
title: Mean-field Ising equations
points: 8
--- prompt
For $E(s) = -\tfrac12\sum_{i,j}J_{ij}s_is_j - \sum_ih_is_i$ with symmetric $J$, zero diagonal, and spins $s_i\in\{\pm1\}$, take $q(s) = \prod_iq_i(s_i)$ with $m_i = \mathbb{E}_q[s_i]$. Write $\beta F_q = \beta\mathbb{E}_q[E] - H(q)$ as a function of $m$ and derive the stationarity condition $m_i = \tanh\big(\beta(\sum_jJ_{ij}m_j + h_i)\big)$.
--- solution
Under a factorised $q$ and with $J_{ii}=0$, $\mathbb{E}_q[s_is_j] = m_im_j$ for $i\neq j$, so
$$\mathbb{E}_q[E] = -\tfrac12\sum_{i,j}J_{ij}m_im_j - \sum_ih_im_i.$$
Each $q_i$ puts probability $\frac{1+m_i}{2}$ on $+1$, so
$$H(q) = -\sum_i\Big[\tfrac{1+m_i}{2}\log\tfrac{1+m_i}{2} + \tfrac{1-m_i}{2}\log\tfrac{1-m_i}{2}\Big].$$
Differentiate: $\partial\,\beta\mathbb{E}_q[E]/\partial m_i = -\beta(\sum_jJ_{ij}m_j + h_i)$ (using symmetry of $J$), and $\partial H/\partial m_i = -\tfrac12\log\frac{1+m_i}{1-m_i} = -\operatorname{artanh}(m_i)$. Stationarity of $\beta F_q$:
$$-\beta\Big(\sum_jJ_{ij}m_j + h_i\Big) + \operatorname{artanh}(m_i) = 0 \;\Rightarrow\; m_i = \tanh\Big(\beta\Big(\sum_jJ_{ij}m_j+h_i\Big)\Big).$$
--- rubric
- Factorisation gives $\mathbb{E}[s_is_j] = m_im_j$ (uses zero diagonal).
- Correct binary entropy in terms of $m_i$.
- Correct derivatives, including the symmetry of $J$ cancelling the $\tfrac12$, and the artanh/tanh step.
:::
