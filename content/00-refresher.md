---
id: m0
title: Refresher: KL, Jensen, exponential families
hours: 1.0
code: m0_kl
examples: examples/m0_kl_demo.py
---

Every derivation in this course uses five tools: Jensen's inequality, the Kullback–Leibler divergence, the closed-form Gaussian KL, Monte Carlo estimation, and the exponential family. This chapter collects them in one place. If they are fresh, skim the text, do the exercises quickly, and move on.

**Reading (25 min).** Bishop, *PRML* §1.6 and §2.4; Murphy, *Probabilistic Machine Learning: Advanced Topics* §5.1.

## Jensen's inequality

For a convex function $f$ and an integrable random variable $X$, $f(\mathbb{E}[X]) \le \mathbb{E}[f(X)]$. For concave $f$ the inequality flips. We will use it almost exclusively with $f = \log$, which is strictly concave:

$$
\log \mathbb{E}[X] \;\ge\; \mathbb{E}[\log X], \qquad X > 0,
$$

with equality if and only if $X$ is almost surely constant. That equality condition is not a footnote. It is exactly what tells you *when a variational bound is tight*, and you will use it in Chapters 1, 5 and 7.

## The KL divergence

For distributions $q$ and $p$ with $q \ll p$,

$$
\mathrm{KL}(q \,\|\, p) = \mathbb{E}_{q}\big[\log q(z) - \log p(z)\big].
$$

It is non-negative, zero exactly when $q = p$ almost everywhere, not symmetric, and does not satisfy the triangle inequality. It is the expected log-likelihood ratio, or in coding terms, the expected number of extra nats you pay for encoding samples from $q$ with a code built for $p$.

Asymmetry matters enormously for approximate inference. Variational inference minimises the **reverse** KL, $\mathrm{KL}(q\|p)$, because the expectation is under $q$, which we choose and can sample from. Maximum likelihood minimises the **forward** KL, $\mathrm{KL}(p_\text{data}\|q)$, where the expectation is under the data. The two behave very differently when $q$ is less flexible than $p$.

::: animation kl-modes
Fit a single Gaussian $q$ to a two-component mixture $p$ by gradient descent. Reverse KL $\mathrm{KL}(q\|p)$ heavily penalises putting $q$-mass where $p$ is tiny, so $q$ hides inside one mode. Forward KL $\mathrm{KL}(p\|q)$ heavily penalises missing any $p$-mass, so $q$ stretches across both. Drag the separation slider to see when the difference appears.
:::

## Gaussians

For $q = \mathcal{N}(\mu_1, \Sigma_1)$ and $p = \mathcal{N}(\mu_2, \Sigma_2)$ in $\mathbb{R}^d$:

$$
\mathrm{KL}(q\|p) = \tfrac12\Big[\operatorname{tr}(\Sigma_2^{-1}\Sigma_1) + (\mu_2-\mu_1)^\top\Sigma_2^{-1}(\mu_2-\mu_1) - d + \log\tfrac{|\Sigma_2|}{|\Sigma_1|}\Big].
$$

The diagonal case against a standard normal, $\tfrac12\sum_j(\mu_j^2 + \sigma_j^2 - 1 - \log\sigma_j^2)$, is the KL term in every VAE you will ever train. Two more Gaussian facts recur constantly: affine maps of Gaussians are Gaussian, and conditioning a jointly Gaussian vector gives a Gaussian whose mean is linear in the conditioning variable:

$$
\begin{pmatrix}a\\b\end{pmatrix}\sim\mathcal{N}\!\left(\begin{pmatrix}\mu_a\\\mu_b\end{pmatrix},\begin{pmatrix}\Sigma_{aa}&\Sigma_{ab}\\\Sigma_{ba}&\Sigma_{bb}\end{pmatrix}\right)
\;\Rightarrow\;
a\mid b \sim \mathcal{N}\big(\mu_a + \Sigma_{ab}\Sigma_{bb}^{-1}(b-\mu_b),\; \Sigma_{aa}-\Sigma_{ab}\Sigma_{bb}^{-1}\Sigma_{ba}\big).
$$

You will derive the DDPM posterior $q(x_{t-1}\mid x_t, x_0)$ in Chapter 7 with exactly this identity.

## Monte Carlo estimation

When $\mathbb{E}_q[f]$ has no closed form, average $f$ over samples. The estimator $\hat{f}_n = \frac1n\sum_i f(z_i)$ is unbiased with standard error $\sigma_f/\sqrt{n}$. The $1/\sqrt n$ rate is slow, which is why variance reduction gets a whole chapter (Chapter 3). Note also that $\log \hat{f}_n$ is a *biased* estimator of $\log \mathbb{E}[f]$ (biased downward, by Jensen). That bias is the importance-weighted bound of Chapter 5.

## Exponential families

A family $p(x\mid\eta) = h(x)\exp\big(\eta^\top T(x) - A(\eta)\big)$ with natural parameter $\eta$, sufficient statistic $T$ and log-partition $A$. Gaussians, Bernoullis, categoricals, Gammas, Dirichlets and Poissons are all members. Two properties carry the whole of Chapter 2: $A$ is convex, and its derivatives are the cumulants of $T$, so $\nabla A(\eta) = \mathbb{E}[T(x)]$ and $\nabla^2 A(\eta) = \operatorname{Cov}[T(x)]$. Conjugacy, closed-form CAVI updates and the natural gradient all follow from these.

::: exercise m0-e1
title: KL is non-negative
points: 6
--- prompt
Prove that $\mathrm{KL}(q\|p) \ge 0$ for densities $q, p$ (assume $q \ll p$), and state precisely when equality holds. Use Jensen's inequality.
--- solution
Write
$$-\mathrm{KL}(q\|p) = \mathbb{E}_q\Big[\log\frac{p(z)}{q(z)}\Big] \le \log \mathbb{E}_q\Big[\frac{p(z)}{q(z)}\Big] = \log\int_{q>0} p(z)\,dz \le \log 1 = 0,$$
using concavity of $\log$ (Jensen). Hence $\mathrm{KL}(q\|p)\ge 0$.

Equality requires equality in both steps. Jensen is tight for strictly concave $\log$ iff $p(z)/q(z)$ is $q$-almost surely constant, say $c$; the second step is tight iff $p$ puts no mass outside the support of $q$. Together, $p = c\,q$ a.e. and both integrate to 1, so $c = 1$ and $q = p$ almost everywhere.
--- rubric
- Applies Jensen to the concave log with the ratio $p/q$ under $q$ (or equivalently convex $-\log$), with the inequality in the right direction.
- Evaluates $\mathbb{E}_q[p/q] = \int p \le 1$ (noting the support, or assuming common support).
- Equality: ratio constant $q$-a.s. and hence $q = p$ a.e. Full credit needs the equality condition argued, not just stated.
:::

::: exercise m0-e2
title: Diagonal Gaussian KL
points: 6
--- prompt
Starting from the definition $\mathrm{KL}(q\|p)=\mathbb{E}_q[\log q - \log p]$, derive the KL divergence between $q = \mathcal{N}(\mu, \operatorname{diag}(\sigma^2))$ and $p = \mathcal{N}(0, I)$ in $\mathbb{R}^d$. Express the result in terms of $\mu_j$ and $\log\sigma_j^2$.
--- solution
Both densities factorise over coordinates, so the KL is a sum of one-dimensional terms. For one coordinate,
$$\log q(z) = -\tfrac12\log(2\pi\sigma^2) - \frac{(z-\mu)^2}{2\sigma^2},\qquad \log p(z) = -\tfrac12\log(2\pi) - \frac{z^2}{2}.$$
Under $q$: $\mathbb{E}[(z-\mu)^2] = \sigma^2$ and $\mathbb{E}[z^2] = \mu^2+\sigma^2$. So
$$\mathbb{E}_q[\log q - \log p] = -\tfrac12\log\sigma^2 - \tfrac12 + \tfrac12(\mu^2+\sigma^2).$$
Summing,
$$\mathrm{KL}(q\|p) = \tfrac12\sum_{j=1}^d\big(\mu_j^2 + \sigma_j^2 - 1 - \log\sigma_j^2\big),\quad \sigma_j^2 = e^{\log\sigma_j^2}.$$
--- rubric
- Uses factorisation (or the general trace/determinant formula correctly specialised).
- Correct expectations $\mathbb{E}_q[(z-\mu)^2]=\sigma^2$ and $\mathbb{E}_q[z^2]=\mu^2+\sigma^2$.
- Final formula exactly right, including the $-1$ and the factor $\tfrac12$.
:::

::: exercise m0-e3
title: Mode seeking versus mass covering
points: 6
--- prompt
Let $p = \tfrac12\mathcal{N}(-a, s^2) + \tfrac12\mathcal{N}(a, s^2)$ with $a \gg s$, and let $q = \mathcal{N}(m, v)$. Argue (a careful qualitative argument is enough) that minimising $\mathrm{KL}(p\|q)$ gives $m=0$ and $v = a^2+s^2$, while minimising $\mathrm{KL}(q\|p)$ gives $q$ close to one of the components. Identify which term in each objective drives the behaviour.
--- solution
**Forward KL.** $\mathrm{KL}(p\|q) = -H(p) - \mathbb{E}_p[\log q]$. Only the cross-entropy depends on $q$, and for a Gaussian $q$, $-\mathbb{E}_p[\log q] = \tfrac12\log(2\pi v) + \frac{\mathbb{E}_p[(x-m)^2]}{2v}$. Setting derivatives to zero gives moment matching: $m = \mathbb{E}_p[x] = 0$ and $v = \operatorname{Var}_p(x) = a^2 + s^2$. The driver is the $-\log q(x)$ penalty at points where $p$ has mass: if $q$ is small anywhere $p$ is not, the cost blows up, so $q$ must cover both modes.

**Reverse KL.** $\mathrm{KL}(q\|p) = \mathbb{E}_q[\log q] - \mathbb{E}_q[\log p]$. The term $-\mathbb{E}_q[\log p]$ is huge wherever $q$ places mass but $p$ is tiny, e.g. in the gap near $0$ when $a\gg s$, where $-\log p \approx a^2/(2s^2)$. A broad $q$ centred at $0$ pays this. Placing $q \approx \mathcal{N}(\pm a, s^2)$ instead costs only about $\log 2$ (since $p \approx \tfrac12\mathcal{N}(a,s^2)$ there), so the minimum sits on one mode. The driver is the "zero-forcing" penalty: $q$ must be zero where $p$ is.
--- rubric
- Forward KL: reduces to cross-entropy and shows (or convincingly argues) moment matching, giving $m=0$, $v=a^2+s^2$.
- Reverse KL: identifies the $-\mathbb{E}_q\log p$ term penalising mass in low-$p$ regions; compares the centred solution's large cost with the single-mode cost of about $\log 2$.
- Names the behaviours: mass covering (zero-avoiding) for forward, mode seeking (zero-forcing) for reverse.
:::

::: exercise m0-e4
title: The log-partition function
points: 6
--- prompt
For an exponential family $p(x\mid\eta) = h(x)\exp(\eta^\top T(x) - A(\eta))$, show that $\nabla_\eta A(\eta) = \mathbb{E}[T(x)]$ and $\nabla^2_\eta A(\eta) = \operatorname{Cov}[T(x)]$. Conclude that $A$ is convex. You may exchange differentiation and integration.
--- solution
Normalisation gives $A(\eta) = \log \int h(x)\exp(\eta^\top T(x))\,dx$. Differentiating,
$$\nabla A(\eta) = \frac{\int h(x)\,T(x)\,e^{\eta^\top T(x)}dx}{\int h(x)\,e^{\eta^\top T(x)}dx} = \int T(x)\,p(x\mid\eta)\,dx = \mathbb{E}[T(x)].$$
Differentiating again, using $\nabla_\eta p(x\mid\eta) = p(x\mid\eta)\,(T(x) - \nabla A(\eta))$,
$$\nabla^2 A(\eta) = \int T(x)\,(T(x)-\mathbb{E}T)^\top p(x\mid\eta)\,dx = \mathbb{E}[TT^\top] - \mathbb{E}[T]\mathbb{E}[T]^\top = \operatorname{Cov}[T(x)].$$
A covariance matrix is positive semi-definite, so the Hessian of $A$ is PSD everywhere and $A$ is convex.
--- rubric
- Writes $A$ as the log of the normaliser and differentiates to get the mean of $T$.
- Correct second derivative, identifying it as a covariance (the quotient-rule or score-function route are both fine).
- Concludes convexity from PSD Hessian.
:::
