---
id: m3
title: Black-box VI and gradient estimators
hours: 1.5
code: m3_gradients
examples: examples/m3_gradient_variance.py
---

CAVI needs conjugacy, and deriving updates by hand does not scale to new models. **Black-box VI** drops both requirements: pick any parametric $q_\phi(z)$, write the ELBO as an expectation, and follow a Monte Carlo estimate of its gradient. Everything then hinges on one question: how do you differentiate an expectation with respect to the parameters of the distribution it is taken under?

$$
\nabla_\phi\,\mathbb{E}_{q_\phi(z)}\big[f(z)\big],\qquad f(z) = \log p(x,z) - \log q_\phi(z).
$$

(The second term also depends on $\phi$ directly, but $\mathbb{E}_q[\nabla_\phi\log q_\phi] = 0$, so that dependence contributes nothing in expectation.)

**Reading (40 min).** Ranganath, Gerrish & Blei, "Black Box Variational Inference" (AISTATS 2014); Mohamed, Rosca, Figurnov & Mnih, "Monte Carlo Gradient Estimation in Machine Learning" (JMLR 2020), §1–5; skim Kucukelbir et al., "Automatic Differentiation Variational Inference" (JMLR 2017), §2–3.

## The score-function estimator

Also called REINFORCE or the likelihood-ratio estimator. Move the gradient inside the integral and use $\nabla q = q\nabla\log q$:

$$
\nabla_\phi\,\mathbb{E}_{q_\phi}[f(z)] = \mathbb{E}_{q_\phi}\big[f(z)\,\nabla_\phi\log q_\phi(z)\big].
$$

It needs only samples from $q$ and the ability to evaluate $\nabla\log q$. $f$ can be non-differentiable and $z$ can be discrete. The price is variance: the estimator multiplies the (possibly large) value of $f$ by a zero-mean score that fluctuates wildly.

Because $\mathbb{E}_q[\nabla\log q] = 0$, you can subtract any constant **baseline** $b$ from $f$ without bias: $\mathbb{E}[(f-b)\nabla\log q]$. Choosing $b$ well (a running mean of $f$, or the optimal control-variate coefficient from exercise m3-e2) cuts variance dramatically. Rao–Blackwellisation, which exploits the factorisation of $q$, is the other classical tool.

## The pathwise (reparameterisation) estimator

If you can write $z = g_\phi(\epsilon)$ with $\epsilon\sim p(\epsilon)$ independent of $\phi$ — for a Gaussian, $z = \mu + \sigma\epsilon$ — then the expectation is over a fixed distribution and the gradient passes straight through:

$$
\nabla_\phi\,\mathbb{E}_{q_\phi}[f(z)] = \mathbb{E}_{p(\epsilon)}\big[\nabla_z f(g_\phi(\epsilon))\;\nabla_\phi g_\phi(\epsilon)\big].
$$

This uses the *gradient* of $f$, not just its value, which typically gives far lower variance. It needs $f$ differentiable in $z$ and a differentiable sampling path, so it does not directly apply to discrete latents. That limitation produced the Gumbel-softmax (concrete) relaxation: replace a categorical sample $\arg\max_k(\log\pi_k + G_k)$, with $G_k$ Gumbel noise, by $\operatorname{softmax}((\log\pi + G)/\tau)$, which is differentiable and approaches one-hot as $\tau\to0$.

::: animation grad-variance
Estimating $\frac{d}{d\mu}\mathbb{E}_{\mathcal{N}(\mu,\sigma^2)}[z^2] = 2\mu$. Each dot is a single-sample gradient estimate; the histograms accumulate. Both estimators are centred on the true value (dashed line), but the score-function estimates are spread far wider. Increase $\sigma$ and watch the gap grow.
:::

## Which to use

| Situation | Estimator |
| --- | --- |
| Continuous latent, differentiable model | Pathwise. Default for VAEs and diffusion. |
| Discrete latent | Score function with baselines, or a continuous relaxation |
| Non-differentiable simulator or reward | Score function |
| Very high-dimensional, expensive $f$ | Pathwise if at all possible; score-function variance scales badly with dimension |

The reparameterisation trick is the single technical step that made deep latent-variable models practical. Chapter 4 combines it with amortised inference to get the VAE.

::: exercise m3-e1
title: The score-function identity and baselines
points: 8
--- prompt
(a) Prove $\nabla_\phi\mathbb{E}_{q_\phi}[f(z)] = \mathbb{E}_{q_\phi}[f(z)\nabla_\phi\log q_\phi(z)]$, stating the condition you need to exchange derivative and integral. (b) Show $\mathbb{E}_{q_\phi}[\nabla_\phi\log q_\phi(z)] = 0$. (c) Conclude that subtracting a constant baseline $b$ from $f$ leaves the estimator unbiased.
--- solution
(a) $\nabla_\phi\int q_\phi(z)f(z)\,dz = \int f(z)\nabla_\phi q_\phi(z)\,dz$ provided differentiation under the integral is allowed — e.g. $q_\phi$ differentiable in $\phi$ and $|f(z)\nabla_\phi q_\phi(z)|$ dominated by an integrable function uniformly in a neighbourhood of $\phi$ (dominated convergence / Leibniz rule), with the support of $q_\phi$ not depending on $\phi$. Then $\nabla q = q\nabla\log q$ gives $\int f\,q\,\nabla\log q = \mathbb{E}_q[f\nabla\log q]$.

(b) Take $f\equiv1$: $\mathbb{E}_q[\nabla\log q] = \nabla_\phi\int q_\phi = \nabla_\phi 1 = 0$.

(c) $\mathbb{E}[(f-b)\nabla\log q] = \mathbb{E}[f\nabla\log q] - b\,\mathbb{E}[\nabla\log q] = \mathbb{E}[f\nabla\log q]$.
--- rubric
- (a) Log-derivative trick, with a stated sufficient condition (dominated convergence or equivalent; support independent of $\phi$).
- (b) The score has zero mean, via normalisation.
- (c) Unbiasedness of the baseline-corrected estimator.
:::

::: exercise m3-e2
title: The optimal control-variate coefficient
points: 8
--- prompt
For a scalar parameter with score $s(z) = \partial_\phi\log q_\phi(z)$, consider estimators $g_c = (f(z) - c)\,s(z)$ for constant $c$. Find the $c^\star$ minimising $\operatorname{Var}[g_c]$, and give its sample estimate.
--- solution
$\mathbb{E}[g_c]$ does not depend on $c$ (previous exercise), so minimising variance is minimising $\mathbb{E}[g_c^2] = \mathbb{E}[f^2s^2] - 2c\,\mathbb{E}[fs^2] + c^2\,\mathbb{E}[s^2]$. This is a convex quadratic in $c$; setting the derivative to zero,
$$c^\star = \frac{\mathbb{E}[f(z)\,s(z)^2]}{\mathbb{E}[s(z)^2]}.$$
Estimate both expectations from the same (or, to avoid a small bias, a separate) batch of samples: $\hat c = \sum_i f_is_i^2/\sum_is_i^2$. For vector parameters apply this per coordinate. Note $c^\star\neq\mathbb{E}[f]$ in general; it is a score-weighted mean of $f$.
--- rubric
- Recognises the mean is independent of $c$, so minimise the second moment.
- Correct quadratic and optimum $c^\star = \mathbb{E}[fs^2]/\mathbb{E}[s^2]$.
- Gives a sample estimate (and ideally the per-coordinate remark).
:::

::: exercise m3-e3
title: Exact variances for a Gaussian
points: 10
--- prompt
Let $q = \mathcal{N}(\mu,\sigma^2)$ and $f(z) = z^2$, so $\frac{d}{d\mu}\mathbb{E}[f] = 2\mu$. Compute the exact variance of the single-sample score-function estimator $f(z)\,\frac{z-\mu}{\sigma^2}$ and of the single-sample pathwise estimator $2z$ (with $z=\mu+\sigma\epsilon$). Compare them at $\mu=0$ and describe how each scales with $\sigma$.
--- solution
Write $z = \mu+\sigma\epsilon$, $\epsilon\sim\mathcal{N}(0,1)$, with $\mathbb{E}\epsilon^2=1$, $\mathbb{E}\epsilon^4=3$, $\mathbb{E}\epsilon^6=15$, odd moments zero.

**Pathwise:** $g = 2(\mu+\sigma\epsilon)$; $\operatorname{Var}[g] = 4\sigma^2$.

**Score function:** $g = (\mu+\sigma\epsilon)^2\,\epsilon/\sigma = \frac{\mu^2\epsilon + 2\mu\sigma\epsilon^2 + \sigma^2\epsilon^3}{\sigma}$. Mean: $2\mu$. Second moment:
$$\mathbb{E}[g^2] = \frac{1}{\sigma^2}\mathbb{E}\big[\mu^4\epsilon^2 + 4\mu^2\sigma^2\epsilon^4 + \sigma^4\epsilon^6 + 4\mu^3\sigma\epsilon^3 + 2\mu^2\sigma^2\epsilon^4 + 4\mu\sigma^3\epsilon^5\big] = \frac{\mu^4}{\sigma^2} + 18\mu^2 + 15\sigma^2.$$
So $\operatorname{Var}[g] = \frac{\mu^4}{\sigma^2} + 14\mu^2 + 15\sigma^2$.

At $\mu=0$: score function $15\sigma^2$ versus pathwise $4\sigma^2$. For $\mu\ne0$ the score-function variance also has $\mu^4/\sigma^2$, which explodes as $\sigma\to0$ (the posterior concentrating), while the pathwise variance shrinks to zero. The pathwise estimator is lower variance for every $\mu,\sigma$.
--- rubric
- Correct pathwise variance $4\sigma^2$.
- Correct expansion of the score-function estimator and Gaussian moments (3, 15).
- Final variance $\mu^4/\sigma^2 + 14\mu^2 + 15\sigma^2$ (or equivalent) and a correct comparison, including the $\sigma\to0$ behaviour.
:::

::: exercise m3-e4
title: Discrete latents and relaxations
points: 6
--- prompt
Explain why the pathwise estimator does not apply directly when $z$ is categorical. Show that $\arg\max_k(\log\pi_k + G_k)$ with i.i.d. standard Gumbel $G_k$ is distributed as $\mathrm{Cat}(\pi)$ (you may quote the Gumbel CDF $F(g)=\exp(-e^{-g})$), and describe how the Gumbel-softmax relaxation trades bias for variance.
--- solution
For categorical $z$, any sampling path $z = g_\phi(\epsilon)$ is piecewise constant in $\phi$: its derivative is zero almost everywhere and undefined at jumps, so $\nabla_z f\cdot\nabla_\phi g$ carries no information. (And $f$ is only defined on the discrete set, so $\nabla_z f$ is not meaningful.)

Gumbel-max: let $X_k = \log\pi_k + G_k$, so $P(X_k\le x) = \exp(-\pi_ke^{-x})$ with density $\pi_ke^{-x}\exp(-\pi_ke^{-x})$. Then
$$P(\arg\max = k) = \int \pi_ke^{-x}e^{-\pi_ke^{-x}}\prod_{j\ne k}e^{-\pi_je^{-x}}dx = \int\pi_ke^{-x}e^{-e^{-x}\sum_j\pi_j}dx = \pi_k,$$
using $\sum_j\pi_j=1$ and substituting $u=e^{-x}$.

Gumbel-softmax replaces the argmax with $\operatorname{softmax}((\log\pi+G)/\tau)$: a differentiable function of $\pi$ given the noise, so pathwise gradients exist. The relaxed sample is not one-hot, so the objective being differentiated differs from the true one (bias). Small $\tau$ reduces the bias but makes gradients high-variance and ill-conditioned; large $\tau$ is smooth but biased. The straight-through variant uses a hard sample on the forward pass and the relaxed gradient on the backward pass.
--- rubric
- Explains the zero/undefined derivative of a discrete sampling path.
- Gumbel-max proof (integral or an equivalent argument via exponential races).
- Describes the temperature bias-variance trade-off.
:::
