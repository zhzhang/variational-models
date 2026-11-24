---
id: m7
title: Diffusion as a hierarchical VAE: DDPM
hours: 2.5
code: m7_ddpm
examples: examples/m7_ddpm.py
---

This is the chapter the course has been building toward. A denoising diffusion probabilistic model is a hierarchical VAE (Chapter 5) with $T$ latent layers $x_1,\dots,x_T$, each the same size as the data, a **fixed** Gaussian encoder that gradually adds noise, and a learned decoder that removes it one step at a time. You will derive its training loss from the ELBO, line by line, and see that "predict the noise" is a reweighted ELBO.

**Reading (55 min).** Sohl-Dickstein et al., "Deep Unsupervised Learning using Nonequilibrium Thermodynamics" (ICML 2015) — the origin, in the physics language of Chapter 1; Ho, Jain & Abbeel, "Denoising Diffusion Probabilistic Models" (NeurIPS 2020); Luo, "Understanding Diffusion Models: A Unified Perspective" (2022), §2–3 — follow every line. Optional: Nichol & Dhariwal, "Improved DDPM" (ICML 2021); Song, Meng & Ermon, "DDIM" (ICLR 2021).

## The forward (encoder) process

Fix a schedule $0<\beta_1<\dots<\beta_T<1$ and define

$$
q(x_t\mid x_{t-1}) = \mathcal{N}\big(\sqrt{1-\beta_t}\,x_{t-1},\ \beta_tI\big),\qquad \alpha_t = 1-\beta_t,\quad\bar\alpha_t = \prod_{s=1}^t\alpha_s.
$$

The scaling by $\sqrt{1-\beta_t}$ keeps the variance bounded ("variance preserving"). Composing Gaussians gives the marginal in closed form,

$$
q(x_t\mid x_0) = \mathcal{N}\big(\sqrt{\bar\alpha_t}\,x_0,\ (1-\bar\alpha_t)I\big),\quad\text{i.e.}\quad x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,
$$

so you can jump to any noise level without simulating the chain. With $\bar\alpha_T\approx0$, $x_T$ is essentially $\mathcal{N}(0,I)$ regardless of $x_0$.

::: animation ddpm-2d
Data from a mixture of eight Gaussians. "Forward" adds noise step by step until the points are indistinguishable from $\mathcal{N}(0, I)$. "Reverse" runs ancestral sampling from pure noise using the *exact* noise predictor $\mathbb{E}[\epsilon\mid x_t]$, which is available in closed form for Gaussian-mixture data. The slider scrubs through $t$. Watch the modes form late in the reverse process, then sharpen.
:::

## The reverse (decoder) process

The generative model runs the chain backwards: $p(x_T) = \mathcal{N}(0,I)$ and $p_\theta(x_{t-1}\mid x_t) = \mathcal{N}(\mu_\theta(x_t,t),\ \sigma_t^2I)$, with fixed variances $\sigma_t^2$ (either $\beta_t$ or $\tilde\beta_t$, below). The true reverse conditional $q(x_{t-1}\mid x_t)$ is not Gaussian in general, but for small $\beta_t$ it is very nearly so, which is why many small steps are needed.

## The ELBO

Treat $x_{1:T}$ as latents with encoder $q(x_{1:T}\mid x_0)$. The ELBO is

$$
\mathbb{E}_q\Big[\log\frac{p(x_T)\prod_tp_\theta(x_{t-1}\mid x_t)}{\prod_tq(x_t\mid x_{t-1})}\Big].
$$

Written this way, each term compares $p_\theta(x_{t-1}\mid x_t)$ with $q(x_t\mid x_{t-1})$ — distributions over *different* variables — and the Monte Carlo estimate has high variance. The trick (exercise m7-e2) is to rewrite the encoder with Bayes' rule conditioned on $x_0$:

$$
q(x_t\mid x_{t-1}) = q(x_t\mid x_{t-1},x_0) = \frac{q(x_{t-1}\mid x_t,x_0)\,q(x_t\mid x_0)}{q(x_{t-1}\mid x_0)}.
$$

The ratio of marginals telescopes and the negative ELBO becomes a sum of KL divergences between Gaussians:

$$
-\mathcal{L} = \underbrace{\mathrm{KL}\big(q(x_T\mid x_0)\,\|\,p(x_T)\big)}_{L_T}
+ \sum_{t=2}^T\underbrace{\mathbb{E}_q\,\mathrm{KL}\big(q(x_{t-1}\mid x_t,x_0)\,\|\,p_\theta(x_{t-1}\mid x_t)\big)}_{L_{t-1}}
\underbrace{-\,\mathbb{E}_q\log p_\theta(x_0\mid x_1)}_{L_0}.
$$

Compare exercise m5-e4: $q(x_{t-1}\mid x_t, x_0)$ is the top-down posterior that turns every layer's term into a proper conditional KL. $L_T$ has no parameters, and each $L_{t-1}$ is a KL between two Gaussians, available in closed form given $x_t$.

## The posterior and the noise parameterisation

Completing the square (exercise m7-e3) gives

$$
q(x_{t-1}\mid x_t, x_0) = \mathcal{N}\big(\tilde\mu_t(x_t,x_0),\ \tilde\beta_tI\big),\quad
\tilde\mu_t = \frac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}x_0 + \frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t,\quad
\tilde\beta_t = \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t.
$$

With equal variances, $L_{t-1} = \frac{1}{2\sigma_t^2}\|\tilde\mu_t - \mu_\theta\|^2 + \text{const}$. Substituting $x_0 = (x_t - \sqrt{1-\bar\alpha_t}\epsilon)/\sqrt{\bar\alpha_t}$ into $\tilde\mu_t$ and choosing the same form for the model,

$$
\mu_\theta(x_t,t) = \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t,t)\Big),
$$

turns each term into a weighted noise-prediction error, $L_{t-1} = w_t\,\mathbb{E}\|\epsilon - \epsilon_\theta(x_t,t)\|^2$. Ho et al. found that dropping the weights $w_t$ trains better samples:

$$
L_\text{simple} = \mathbb{E}_{t\sim U\{1..T\},\,x_0,\,\epsilon}\big\|\epsilon - \epsilon_\theta\big(\sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\epsilon,\ t\big)\big\|^2.
$$

Dropping $w_t$ up-weights the noisier steps relative to the true ELBO, spending capacity on large-scale structure rather than imperceptible detail. Chapter 8 shows every such weighting is still an ELBO, under a reparameterised noise schedule.

## Three equivalent predictions

A network that predicts the noise $\epsilon$ also predicts the clean data $x_0$ and the **score** $\nabla_{x_t}\log q(x_t)$:

$$
\hat x_0 = \frac{x_t - \sqrt{1-\bar\alpha_t}\,\hat\epsilon}{\sqrt{\bar\alpha_t}},\qquad
\nabla_{x_t}\log q(x_t) \approx -\frac{\hat\epsilon}{\sqrt{1-\bar\alpha_t}}.
$$

The link between the optimal denoiser and the score is **Tweedie's formula**, $\mathbb{E}[x_0\mid x_t] = \big(x_t + (1-\bar\alpha_t)\nabla\log q(x_t)\big)/\sqrt{\bar\alpha_t}$ (exercise m7-e5). It is why diffusion models are also called score-based models, and it is the doorway to Chapter 8.

## Sampling

**Ancestral sampling** draws $x_T\sim\mathcal{N}(0,I)$ and then $x_{t-1}\sim p_\theta(x_{t-1}\mid x_t)$ for $t = T,\dots,1$: $T$ network evaluations. **DDIM** (Song et al.) observes that the training loss only constrains the marginals $q(x_t\mid x_0)$, so a family of non-Markovian forward processes shares the same trained network. Its deterministic member jumps between any two noise levels via the predicted $\hat x_0$:

$$
x_{s} = \sqrt{\bar\alpha_s}\,\hat x_0 + \sqrt{1-\bar\alpha_s}\,\hat\epsilon,\qquad s<t,
$$

giving good samples in 25–100 steps.

::: exercise m7-e1
title: The closed-form marginal
points: 6
--- prompt
Prove by induction that $q(x_t\mid x_0) = \mathcal{N}(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I)$ for the forward process $q(x_t\mid x_{t-1}) = \mathcal{N}(\sqrt{\alpha_t}x_{t-1},(1-\alpha_t)I)$.
--- solution
Base case $t=1$: $\bar\alpha_1 = \alpha_1$, which is the definition.

Inductive step: assume $x_{t-1} = \sqrt{\bar\alpha_{t-1}}x_0 + \sqrt{1-\bar\alpha_{t-1}}\,\epsilon'$. Then $x_t = \sqrt{\alpha_t}x_{t-1} + \sqrt{1-\alpha_t}\,\epsilon''$ with $\epsilon''$ independent of $\epsilon'$:
$$x_t = \sqrt{\alpha_t\bar\alpha_{t-1}}x_0 + \sqrt{\alpha_t(1-\bar\alpha_{t-1})}\,\epsilon' + \sqrt{1-\alpha_t}\,\epsilon''.$$
The two noise terms are independent zero-mean Gaussians, so their sum is Gaussian with variance $\alpha_t - \alpha_t\bar\alpha_{t-1} + 1 - \alpha_t = 1-\bar\alpha_t$ (per coordinate). With $\alpha_t\bar\alpha_{t-1} = \bar\alpha_t$ this is $x_t = \sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$.
--- rubric
- Base case.
- Inductive step using reparameterised samples (or Gaussian convolution).
- Correct variance arithmetic, using independence.
:::

::: exercise m7-e2
title: Deriving the diffusion ELBO
points: 12
--- prompt
Starting from $\mathcal{L} = \mathbb{E}_{q(x_{1:T}\mid x_0)}\big[\log p(x_T) + \sum_{t=1}^T\log p_\theta(x_{t-1}\mid x_t) - \sum_{t=1}^T\log q(x_t\mid x_{t-1})\big]$, derive $-\mathcal{L} = L_T + \sum_{t=2}^TL_{t-1} + L_0$ as defined in the chapter. Show the telescoping explicitly.
--- solution
Separate $t=1$, and for $t\ge2$ use the Markov property and Bayes' rule:
$$q(x_t\mid x_{t-1}) = q(x_t\mid x_{t-1},x_0) = \frac{q(x_{t-1}\mid x_t,x_0)\,q(x_t\mid x_0)}{q(x_{t-1}\mid x_0)}.$$
Then
$$\sum_{t=2}^T\log q(x_t\mid x_{t-1}) = \sum_{t=2}^T\log q(x_{t-1}\mid x_t,x_0) + \sum_{t=2}^T\big[\log q(x_t\mid x_0) - \log q(x_{t-1}\mid x_0)\big].$$
The second sum telescopes to $\log q(x_T\mid x_0) - \log q(x_1\mid x_0)$. Adding the $t=1$ term $\log q(x_1\mid x_0)$ cancels the last piece. So
$$\mathcal{L} = \mathbb{E}_q\Big[\log\frac{p(x_T)}{q(x_T\mid x_0)} + \sum_{t=2}^T\log\frac{p_\theta(x_{t-1}\mid x_t)}{q(x_{t-1}\mid x_t,x_0)} + \log p_\theta(x_0\mid x_1)\Big].$$
Each log-ratio's expectation is a negative KL once we take the expectation over the right variable: the first depends only on $x_T$, whose marginal is $q(x_T\mid x_0)$, giving $-\mathrm{KL}(q(x_T\mid x_0)\|p(x_T))$; the $t$-th depends on $(x_{t-1},x_t)$, and $q(x_{t-1},x_t\mid x_0) = q(x_t\mid x_0)q(x_{t-1}\mid x_t,x_0)$, giving $-\mathbb{E}_{q(x_t\mid x_0)}\mathrm{KL}(q(x_{t-1}\mid x_t,x_0)\|p_\theta(x_{t-1}\mid x_t))$. Negating gives $L_T + \sum_{t\ge2}L_{t-1} + L_0$.
--- rubric
- Uses the Markov property to add $x_0$ to the conditioning, then Bayes' rule.
- Shows the telescoping sum and the cancellation with the $t=1$ term.
- Identifies each term as a (expected) KL with the correct marginalisation argument.
:::

::: exercise m7-e3
title: The forward-process posterior
points: 10
--- prompt
Derive $q(x_{t-1}\mid x_t,x_0) = \mathcal{N}(\tilde\mu_t,\tilde\beta_tI)$ with the $\tilde\mu_t$ and $\tilde\beta_t$ given in the chapter. Work in one dimension (the covariance is isotropic). You may complete the square, or use Gaussian conditioning on the joint of $(x_{t-1},x_t)$ given $x_0$.
--- solution
Up to terms constant in $x_{t-1}$, $\log q(x_{t-1}\mid x_t,x_0) = \log q(x_t\mid x_{t-1}) + \log q(x_{t-1}\mid x_0)$:
$$-\frac{(x_t-\sqrt{\alpha_t}x_{t-1})^2}{2\beta_t} - \frac{(x_{t-1}-\sqrt{\bar\alpha_{t-1}}x_0)^2}{2(1-\bar\alpha_{t-1})}.$$
Collect the $x_{t-1}^2$ coefficient: precision $\frac{\alpha_t}{\beta_t} + \frac1{1-\bar\alpha_{t-1}} = \frac{\alpha_t(1-\bar\alpha_{t-1}) + \beta_t}{\beta_t(1-\bar\alpha_{t-1})} = \frac{1-\bar\alpha_t}{\beta_t(1-\bar\alpha_{t-1})}$, using $\alpha_t - \bar\alpha_t + 1 - \alpha_t = 1-\bar\alpha_t$. So $\tilde\beta_t = \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t$.

Linear coefficient: $\frac{\sqrt{\alpha_t}}{\beta_t}x_t + \frac{\sqrt{\bar\alpha_{t-1}}}{1-\bar\alpha_{t-1}}x_0$. Mean = variance × linear coefficient:
$$\tilde\mu_t = \frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t + \frac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}x_0.$$
--- rubric
- Correct product of the two Gaussian factors (or correct joint covariance for the conditioning route).
- Correct precision, simplified with $\alpha_t\bar\alpha_{t-1}=\bar\alpha_t$.
- Correct mean coefficients for $x_t$ and $x_0$.
:::

::: exercise m7-e4
title: From KL to noise prediction
points: 10
--- prompt
With $p_\theta(x_{t-1}\mid x_t) = \mathcal{N}(\mu_\theta,\sigma_t^2I)$ and $\sigma_t^2 = \tilde\beta_t$, show $L_{t-1} = \frac{1}{2\sigma_t^2}\mathbb{E}\|\tilde\mu_t - \mu_\theta\|^2$. Then write $\tilde\mu_t$ in terms of $x_t$ and $\epsilon$, adopt the matching parameterisation of $\mu_\theta$ via $\epsilon_\theta$, and find the weight $w_t$ in $L_{t-1} = w_t\,\mathbb{E}\|\epsilon - \epsilon_\theta(x_t,t)\|^2$. What does $L_\text{simple}$ do to these weights?
--- solution
For two Gaussians with equal covariance $\sigma^2I$, $\mathrm{KL} = \frac{\|\mu_1-\mu_2\|^2}{2\sigma^2}$, giving the first claim.

Substitute $x_0 = (x_t-\sqrt{1-\bar\alpha_t}\epsilon)/\sqrt{\bar\alpha_t}$ into $\tilde\mu_t$. The $x_t$ coefficient becomes $\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1}) + \beta_t/\sqrt{\alpha_t}}{1-\bar\alpha_t} = \frac{\alpha_t(1-\bar\alpha_{t-1}) + \beta_t}{\sqrt{\alpha_t}(1-\bar\alpha_t)} = \frac1{\sqrt{\alpha_t}}$ (using $\sqrt{\bar\alpha_{t-1}}/\sqrt{\bar\alpha_t} = 1/\sqrt{\alpha_t}$), and the $\epsilon$ coefficient is $-\frac{\beta_t}{\sqrt{\alpha_t}\sqrt{1-\bar\alpha_t}}$:
$$\tilde\mu_t = \frac1{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon\Big).$$
With $\mu_\theta$ of the same form using $\epsilon_\theta$, $\tilde\mu_t - \mu_\theta = -\frac{\beta_t}{\sqrt{\alpha_t}\sqrt{1-\bar\alpha_t}}(\epsilon - \epsilon_\theta)$, so
$$w_t = \frac{\beta_t^2}{2\sigma_t^2\,\alpha_t\,(1-\bar\alpha_t)}.$$
$L_\text{simple}$ sets every $w_t$ to 1 (and samples $t$ uniformly), which relative to the ELBO down-weights the small-$t$ terms, where $w_t$ is large, and so emphasises the noisier steps.
--- rubric
- Equal-variance Gaussian KL.
- Correct rewriting of $\tilde\mu_t$ in terms of $x_t$ and $\epsilon$, including the algebra for the $x_t$ coefficient.
- Correct $w_t$.
- Correct description of what $L_\text{simple}$ changes.
:::

::: exercise m7-e5
title: Tweedie's formula and the three parameterisations
points: 10
--- prompt
Let $x_t = \sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\epsilon$ with $x_0\sim p_\text{data}$. Prove Tweedie's formula $\mathbb{E}[x_0\mid x_t] = \frac{x_t + (1-\bar\alpha_t)\nabla\log q(x_t)}{\sqrt{\bar\alpha_t}}$, where $q(x_t)$ is the marginal. Deduce that the optimal noise predictor satisfies $\mathbb{E}[\epsilon\mid x_t] = -\sqrt{1-\bar\alpha_t}\,\nabla\log q(x_t)$.
--- solution
Write $a = \sqrt{\bar\alpha_t}$, $s^2 = 1-\bar\alpha_t$. Then $q(x_t) = \int p(x_0)\,\mathcal{N}(x_t;ax_0,s^2I)\,dx_0$, and
$$\nabla_{x_t}q(x_t) = \int p(x_0)\,\mathcal{N}(x_t;ax_0,s^2I)\,\frac{ax_0 - x_t}{s^2}\,dx_0.$$
Dividing by $q(x_t)$ turns $p(x_0)\mathcal{N}(\cdot)/q(x_t)$ into the posterior $p(x_0\mid x_t)$:
$$\nabla\log q(x_t) = \frac{a\,\mathbb{E}[x_0\mid x_t] - x_t}{s^2}\;\Rightarrow\;\mathbb{E}[x_0\mid x_t] = \frac{x_t + s^2\nabla\log q(x_t)}{a}.$$
For the noise: $\epsilon = (x_t - ax_0)/s$, so $\mathbb{E}[\epsilon\mid x_t] = \frac{x_t - a\,\mathbb{E}[x_0\mid x_t]}{s} = \frac{x_t - x_t - s^2\nabla\log q}{s} = -s\,\nabla\log q(x_t)$. The MSE-optimal $\epsilon_\theta$ is this conditional mean, so $\epsilon_\theta^\star = -\sqrt{1-\bar\alpha_t}\,\nabla\log q(x_t)$.
--- rubric
- Differentiates the marginal under the integral and recognises the posterior.
- Correct algebra to Tweedie's formula with $a$ and $s^2$.
- Correct conversion to the noise predictor, noting that the MSE minimiser is the conditional mean.
:::

::: exercise m7-e6
title: Diffusion versus VAE
points: 6
--- prompt
Map the pieces of a DDPM onto a hierarchical VAE: what are the encoder, the latents, the prior, the decoder and the KL terms? Then give two reasons, grounded in the derivation, why diffusion training is more stable than a deep hierarchical VAE and why posterior collapse cannot occur.
--- solution
Encoder: the fixed forward process $q(x_{1:T}\mid x_0)$ (no parameters). Latents: $x_1,\dots,x_T$, each the data's dimension. Prior: $p(x_T) = \mathcal{N}(0,I)$ at the top, and $p_\theta(x_{t-1}\mid x_t)$ as the top-down conditional priors. Decoder: $p_\theta(x_0\mid x_1)$ plus the chain of reverse conditionals, all sharing one network indexed by $t$. KL terms: $L_{t-1}$ for each layer and $L_T$ at the top.

Stability: (1) the encoder is fixed, so there is no moving target and no encoder/decoder co-adaptation; the posterior $q(x_{t-1}\mid x_t,x_0)$ is exact and closed-form, so each term is a closed-form Gaussian KL. (2) Any timestep can be sampled directly from $q(x_t\mid x_0)$, so training is a simple regression with uniform-$t$ minibatches rather than a deep stochastic forward pass.

Collapse: the encoder is not learned, so it cannot become uninformative; $x_t$ carries information about $x_0$ by construction ($\bar\alpha_t>0$ for $t<T$). The decoder must denoise to reduce each $L_{t-1}$ — it cannot "ignore the latent".
--- rubric
- Correct mapping of all five pieces.
- At least two valid stability reasons tied to the fixed encoder / closed-form terms / direct sampling of $x_t$.
- Correct argument that collapse is impossible because the encoder is fixed and informative.
:::
