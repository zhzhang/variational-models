---
id: m5
title: Better bounds and better VAEs
hours: 2.0
code: m5_better_vaes
examples: examples/m5_iwae_beta_vq.py
---

A trained VAE has three characteristic problems: the ELBO is a loose bound, the latent code sometimes stops carrying information (**posterior collapse**), and samples are blurry. This chapter covers the fixes that shaped modern latent models: tighter importance-weighted bounds, the rate–distortion view behind $\beta$-VAE, discrete codes (VQ-VAE), and deep **hierarchical** VAEs. The last one matters most for what follows: a diffusion model is a hierarchical VAE.

**Reading (50 min).** Burda, Grosse & Salakhutdinov, "Importance Weighted Autoencoders" (ICLR 2016); Higgins et al., "$\beta$-VAE" (ICLR 2017) with Alemi et al., "Fixing a Broken ELBO" (ICML 2018); van den Oord, Vinyals & Kavukcuoglu, "Neural Discrete Representation Learning" (NeurIPS 2017). Skim: Sønderby et al., "Ladder VAEs" (2016); Vahdat & Kautz, "NVAE" (2020); Child, "Very Deep VAEs" (ICLR 2021); Bowman et al. (2016) on posterior collapse.

## Importance-weighted bounds

The importance-sampling estimate of $p(x)$ from Chapter 4 is unbiased, so Jensen makes its logarithm a lower bound:

$$
\mathcal{L}_K = \mathbb{E}_{z_{1:K}\sim q}\Big[\log\frac1K\sum_{k=1}^K w_k\Big],\qquad w_k = \frac{p_\theta(x, z_k)}{q_\phi(z_k\mid x)}.
$$

$\mathcal{L}_1$ is the ELBO, the bounds increase monotonically in $K$, and $\mathcal{L}_K\to\log p_\theta(x)$ as $K\to\infty$ (when the weights are bounded). Training on $\mathcal{L}_K$ — the IWAE — gives better log-likelihoods and more active latent units.

There is a catch (Rainforth et al., ICML 2018): as $K$ grows, the signal-to-noise ratio of the *encoder* gradient goes to zero like $1/\sqrt K$, while the decoder's improves like $\sqrt K$. Tighter is not uniformly better.

::: animation iwae-bound
A model where $\log p(x)$ is known exactly: $p(z)=\mathcal{N}(0,1)$, $p(x\mid z)=\mathcal{N}(z,1)$. The encoder $q(z\mid x)=\mathcal{N}(ax, s^2)$ is deliberately wrong. Bars show Monte Carlo estimates of $\mathcal{L}_K$ for increasing $K$; the dashed line is $\log p(x)$. Set $a=0.5$ and $s^2=0.5$ (the true posterior) and every bar touches the line: with the right proposal every weight equals $p(x)$. (Each bar averages 400 estimates, so expect Monte Carlo wobble in the third decimal place; a bar a hair above the line is noise, not a violated bound.)
:::

## Rate, distortion and $\beta$

Alemi et al. write the averaged negative ELBO as **distortion** $D = -\mathbb{E}[\log p(x\mid z)]$ plus **rate** $R = \mathbb{E}[\mathrm{KL}(q(z\mid x)\|p(z))]$. Many $(R, D)$ pairs achieve the same ELBO, so the ELBO alone does not determine how much the latent is used. The $\beta$-VAE objective $D + \beta R$ selects a point on the rate–distortion frontier: $\beta<1$ favours informative codes and sharp reconstructions, $\beta>1$ favours compressed, often more disentangled codes.

**Posterior collapse** is the extreme $R=0$. If the decoder can model $p(x)$ on its own (for example an autoregressive decoder), then setting $q(z\mid x) = p(z)$ costs nothing in distortion and saves all the rate, so the ELBO optimum ignores $z$. Remedies include KL annealing (warm up $\beta$ from 0), free bits (a floor on the per-dimension KL), weaker decoders, and architectures where collapse is impossible by construction — such as diffusion, where the encoder is not learned at all.

## Discrete codes: VQ-VAE

VQ-VAE replaces the Gaussian encoder with a nearest-neighbour lookup in a learned codebook $\{e_k\}$: $z_q = e_{k^\star}$ with $k^\star = \arg\min_k\|z_e(x) - e_k\|$. With a uniform prior over codes the KL is the constant $\log K$, so training reduces to reconstruction plus two auxiliary terms:

$$
\mathcal{L} = -\log p(x\mid z_q) + \big\|\operatorname{sg}[z_e] - e\big\|^2 + \beta\big\|z_e - \operatorname{sg}[e]\big\|^2,
$$

where $\operatorname{sg}$ stops gradients. The argmin has no gradient, so the encoder is trained with the **straight-through** estimator: copy the decoder's gradient at $z_q$ onto $z_e$. A powerful prior (originally PixelCNN, later transformers) is fitted to the codes afterwards. VQ-VAE and its KL-regularised cousin are the first stage of latent diffusion (Chapter 9).

## Hierarchical VAEs

Stack latents $z_L\to\dots\to z_1\to x$ with $p(z_L)\prod_\ell p(z_{\ell-1}\mid z_\ell)\,p(x\mid z_1)$. With a bottom-up encoder $q(z_1\mid x)\prod_\ell q(z_\ell\mid z_{\ell-1})$, the ELBO becomes reconstruction minus a *sum of per-layer KL terms*. NVAE and VDVAE made such models with dozens of layers competitive with autoregressive models on likelihood.

Now make three changes: give every latent the same dimension as $x$, fix the encoder to $q(z_\ell\mid z_{\ell-1}) = \mathcal{N}(\sqrt{1-\beta_\ell}\,z_{\ell-1}, \beta_\ell I)$ with no parameters, and share one network across all decoder layers. That is a diffusion model, and Chapter 7 derives its loss from exactly the per-layer KL sum you write down in exercise m5-e4.

::: exercise m5-e1
title: IWAE bounds are ordered
points: 10
--- prompt
With $w_k = p(x,z_k)/q(z_k\mid x)$ i.i.d. for $z_k\sim q$, prove (a) $\mathcal{L}_K\le\log p(x)$ and (b) $\mathcal{L}_K\le\mathcal{L}_{K+1}$. For (b), write the average of $K+1$ weights as an average over subsets of size $K$.
--- solution
(a) $\mathbb{E}[\tfrac1K\sum_kw_k] = \mathbb{E}[w_1] = \int q\frac{p(x,z)}{q} = p(x)$. By Jensen, $\mathcal{L}_K = \mathbb{E}[\log\tfrac1K\sum w_k]\le\log\mathbb{E}[\tfrac1K\sum w_k] = \log p(x)$.

(b) For any $K+1$ numbers, $\frac1{K+1}\sum_{k=1}^{K+1}w_k = \mathbb{E}_I\big[\frac1K\sum_{k\in I}w_k\big]$ where $I$ is a uniformly random subset of size $K$ (each index is in $I$ with probability $K/(K+1)$). Then by Jensen applied to the inner expectation over $I$:
$$\mathcal{L}_{K+1} = \mathbb{E}_{w}\Big[\log\mathbb{E}_I\tfrac1K\sum_{k\in I}w_k\Big]\ge\mathbb{E}_{w}\mathbb{E}_I\Big[\log\tfrac1K\sum_{k\in I}w_k\Big] = \mathcal{L}_K,$$
where the last equality uses that $\{w_k\}_{k\in I}$ is distributed as $K$ i.i.d. weights for every $I$ (exchangeability).
--- rubric
- (a) Unbiasedness of the average weight plus Jensen.
- (b) Subset-averaging representation (or an equivalent argument) and Jensen in the correct direction.
- Uses exchangeability to identify each subset term with $\mathcal{L}_K$.
:::

::: exercise m5-e2
title: β-VAE as a constrained problem
points: 6
--- prompt
Show that $\min_{\theta,\phi} D + \beta R$ is the Lagrangian of minimising distortion $D$ subject to a rate constraint $R\le C$. Where do $\beta<1$, $\beta=1$ and $\beta>1$ sit, and what is the slope of the rate–distortion curve at the optimum?
--- solution
The constrained problem $\min D$ s.t. $R\le C$ has Lagrangian $D + \beta(R - C)$ with multiplier $\beta\ge0$; dropping the constant $-\beta C$ gives $D+\beta R$. At an optimum on the (convex) achievable frontier $D^\star(R)$, stationarity gives $\frac{dD^\star}{dR} = -\beta$: $\beta$ is the negative slope of the frontier at the chosen point.

$\beta=1$ is the ELBO. $\beta<1$ makes rate cheap, so the optimum moves to high rate and low distortion (sharp reconstructions, latents used heavily; samples from the prior may be poor). $\beta>1$ makes rate expensive, moving to low rate and higher distortion (compressed codes; at large $\beta$ the code collapses toward $R=0$).
--- rubric
- Correct Lagrangian identification with the multiplier as $\beta$.
- Slope $dD/dR = -\beta$.
- Correct qualitative placement of the three regimes.
:::

::: exercise m5-e3
title: Posterior collapse
points: 6
--- prompt
Suppose the decoder family contains a distribution $p_\theta(x\mid z) = r(x)$ that ignores $z$, and that $\max_r\mathbb{E}_{p_\text{data}}[\log r(x)]$ is at least as large as the best achievable expected reconstruction term of any model that uses $z$. Show that $q_\phi(z\mid x) = p(z)$ together with that decoder is a global maximiser of the averaged ELBO.
--- solution
For any $(\theta,\phi)$, the averaged ELBO is $\mathbb{E}_{p_\text{data}}\big[\mathbb{E}_{q_\phi}\log p_\theta(x\mid z)\big] - \mathbb{E}_{p_\text{data}}\mathrm{KL}(q_\phi(z\mid x)\|p(z))$. The second term is $\le0$ always. By assumption the first term is at most $\mathbb{E}_{p_\text{data}}[\log r^\star(x)]$. So every model has averaged ELBO $\le\mathbb{E}[\log r^\star(x)]$.

The collapsed model ($q_\phi(z\mid x)=p(z)$, decoder $r^\star$) achieves reconstruction $\mathbb{E}[\log r^\star(x)]$ and KL exactly $0$, so it attains the upper bound. Hence it is a global maximiser, and the latent carries no information ($I_q(x;z)=0$).
--- rubric
- Upper-bounds any model's ELBO by the best $z$-free log-likelihood using KL ≥ 0 and the assumption.
- Shows the collapsed solution attains that bound.
- Concludes zero mutual information.
:::

::: exercise m5-e4
title: The two-layer hierarchical ELBO
points: 10
--- prompt
For $p(z_2)\,p(z_1\mid z_2)\,p(x\mid z_1)$ with encoder $q(z_1\mid x)\,q(z_2\mid z_1)$, write the ELBO as a reconstruction term minus two KL-type terms, one per layer. Say which terms are closed-form when all conditionals are Gaussian, and which need sampling. Keep your answer: Chapter 7 extends it to $T$ layers.
--- solution
$$\mathcal{L} = \mathbb{E}_{q(z_1,z_2\mid x)}\big[\log p(x\mid z_1) + \log p(z_1\mid z_2) + \log p(z_2) - \log q(z_1\mid x) - \log q(z_2\mid z_1)\big].$$
Group by layer:
$$\mathcal{L} = \mathbb{E}_{q(z_1\mid x)}[\log p(x\mid z_1)] - \mathbb{E}_{q(z_1,z_2\mid x)}\Big[\log\frac{q(z_1\mid x)}{p(z_1\mid z_2)}\Big] - \mathbb{E}_{q(z_1\mid x)}\mathrm{KL}\big(q(z_2\mid z_1)\,\|\,p(z_2)\big).$$
The top term is an expected KL between Gaussians — closed form given $z_1$, then averaged by sampling $z_1$. The middle term is not a KL of two distributions over the same conditioning (the first depends on $x$, the second on $z_2$, which is drawn from $q(z_2\mid z_1)$), so it must be estimated by sampling $z_1$ and $z_2$. Top-down inference (ladder VAE / NVAE: $q(z_2\mid x)q(z_1\mid z_2,x)$) fixes this, making every term $\mathbb{E}\,\mathrm{KL}(q(z_\ell\mid z_{>\ell},x)\|p(z_\ell\mid z_{>\ell}))$ — exactly the structure of the diffusion ELBO, where $q(x_{t-1}\mid x_t,x_0)$ plays the role of the top-down posterior.
--- rubric
- Correct full ELBO with all five log terms.
- Grouping into reconstruction plus a per-layer term for each of $z_1$ and $z_2$, with correct conditioning.
- Correct statement about which terms are analytic, and (for full marks) the observation that a top-down posterior turns every term into a conditional KL.
:::

::: exercise m5-e5
title: Straight-through gradients in VQ-VAE
points: 6
--- prompt
In VQ-VAE the forward pass uses $z_q = e_{k^\star(z_e)}$. Explain why $\partial z_q/\partial z_e$ is zero almost everywhere, what the straight-through estimator does instead (write it with stop-gradients), and why the codebook loss $\|\operatorname{sg}[z_e]-e\|^2$ and commitment loss $\beta\|z_e - \operatorname{sg}[e]\|^2$ are both needed.
--- solution
$k^\star(z_e)$ is piecewise constant in $z_e$ (constant on each Voronoi cell), so $z_q$ is piecewise constant: zero derivative inside cells, undefined on boundaries. No reconstruction gradient would reach the encoder.

Straight-through: compute $\tilde z = z_e + \operatorname{sg}[z_q - z_e]$. Its value equals $z_q$, but $\partial\tilde z/\partial z_e = I$, so the decoder's gradient at $z_q$ is copied to $z_e$ — an approximation that assumes $z_e$ and $z_q$ are close.

The reconstruction loss then never updates the codebook (its gradient bypasses $e$), so the codebook loss moves each selected $e_k$ toward the encoder outputs assigned to it (a k-means-like update; an EMA update is a common alternative). The commitment loss keeps $z_e$ close to its code, which keeps the straight-through approximation valid and stops encoder outputs from drifting or growing without bound.
--- rubric
- Piecewise-constant argument for the zero gradient.
- Correct straight-through formula and what it approximates.
- Correct role of both auxiliary losses.
:::
