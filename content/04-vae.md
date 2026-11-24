---
id: m4
title: Variational autoencoders
hours: 2.5
code: m4_vae
examples: examples/m4_vae_mnist.py
---

The variational autoencoder (Kingma & Welling 2014; Rezende, Mohamed & Wierstra 2014) is black-box VI with two additions: the likelihood $p_\theta(x\mid z)$ is a neural network, and instead of fitting separate variational parameters for each data point, a second network — the **encoder** — maps each $x$ to the parameters of $q_\phi(z\mid x)$. Both networks are trained together, by stochastic gradient ascent on the ELBO, using the pathwise estimator from Chapter 3.

**Reading (55 min).** Kingma & Welling, "Auto-Encoding Variational Bayes" (ICLR 2014), including Appendix B; Rezende, Mohamed & Wierstra, "Stochastic Backpropagation and Approximate Inference in Deep Generative Models" (ICML 2014); Kingma & Welling, "An Introduction to Variational Autoencoders" (2019), ch. 2.

## The model

- Prior $p(z) = \mathcal{N}(0, I)$.
- Decoder $p_\theta(x\mid z)$: a network outputting Bernoulli logits (binary images) or Gaussian means.
- Encoder $q_\phi(z\mid x) = \mathcal{N}\big(\mu_\phi(x), \operatorname{diag}\sigma^2_\phi(x)\big)$.

The per-example objective is the ELBO of Chapter 1 with $q$ replaced by the encoder:

$$
\mathcal{L}(\theta,\phi;x) = \underbrace{\mathbb{E}_{q_\phi(z\mid x)}\big[\log p_\theta(x\mid z)\big]}_{\text{reconstruction}} - \underbrace{\mathrm{KL}\big(q_\phi(z\mid x)\,\|\,p(z)\big)}_{\text{regularisation}}.
$$

The KL is closed-form (Chapter 0). The reconstruction term is estimated with one reparameterised sample, $z = \mu_\phi(x) + \sigma_\phi(x)\odot\epsilon$. Gradients flow to $\phi$ through both terms, and to $\theta$ through the reconstruction.

::: animation reparam
The reparameterisation trick. The encoder outputs $\mu$ and $\sigma$ (sliders). Noise $\epsilon\sim\mathcal{N}(0,I)$ is drawn once and held fixed (grey dots); each sample is the deterministic map $z = \mu + \sigma\odot\epsilon$ (coloured dots). Moving $\mu$ translates every sample and moving $\sigma$ scales them about $\mu$, so $\partial z/\partial\mu$ and $\partial z/\partial\sigma$ exist sample by sample. Press "resample" to draw new noise.
:::

## Amortisation and its gaps

In Chapter 2 each data point had its own variational parameters. **Amortised inference** shares one encoder across all points: inference for a new $x$ is a single forward pass. The cost is a second source of slack. Cremer, Li & Duvenaud (2018) split the gap between $\log p_\theta(x)$ and the trained ELBO into

- the **approximation gap**: $\log p_\theta(x) - \max_{q\in\mathcal{Q}}\mathcal{L}(q)$, from the Gaussian family being too simple, and
- the **amortisation gap**: $\max_{q\in\mathcal{Q}}\mathcal{L}(q) - \mathcal{L}(q_\phi(\cdot\mid x))$, from the encoder not finding the best member of the family for this $x$.

Empirically the amortisation gap is often the larger one. Chapters 5 and 6 attack the approximation gap with better bounds and richer posteriors.

## Reading the ELBO averaged over data

Averaging the KL term over the data distribution and rearranging (Hoffman & Johnson's "ELBO surgery", 2016) gives

$$
\mathbb{E}_{p_\text{data}}\big[\mathrm{KL}(q_\phi(z\mid x)\|p(z))\big] = I_q(x;z) + \mathrm{KL}\big(q_\phi(z)\,\|\,p(z)\big),
$$

where $q_\phi(z) = \mathbb{E}_{p_\text{data}}[q_\phi(z\mid x)]$ is the **aggregate posterior** and $I_q$ is the mutual information between $x$ and $z$ under the encoder joint. The KL term therefore penalises two different things: carrying information about $x$ in $z$ (which a good model needs to do) and a mismatch between the aggregate posterior and the prior (which makes sampling from the prior produce bad images). This decomposition explains several pathologies, including posterior collapse in Chapter 5.

## Practicalities that bite

- **Sum, don't average, over pixels.** The likelihood is a sum over dimensions. Using a per-pixel mean silently multiplies the KL by 784.
- **Gaussian decoders set a hidden $\beta$.** With fixed variance $s^2$, $-\log p(x\mid z) = \|x-\hat x\|^2/(2s^2) + \text{const}$. Choosing $s^2$ scales the reconstruction against the KL, exactly like the $\beta$ of $\beta$-VAE.
- **Blurry samples.** A factorised Gaussian decoder predicts the conditional *mean* of each pixel, and averages of plausible images are blurry. The cure is a more expressive decoder or a different generator — which is where diffusion comes in.
- **Inactive units.** Some latent dimensions end up with $q(z_j\mid x)\approx p(z_j)$ for every $x$. Count them with the active-units statistic $\operatorname{Var}_x\big(\mathbb{E}_q[z_j]\big) > 0.01$.

## Evaluating log-likelihood

The ELBO is only a bound. To estimate $\log p_\theta(x)$, use importance sampling with the encoder as proposal:

$$
\log p_\theta(x) \approx \log\frac1K\sum_{k=1}^K\frac{p_\theta(x, z_k)}{q_\phi(z_k\mid x)},\qquad z_k\sim q_\phi(z\mid x).
$$

This is consistent as $K\to\infty$ and, by Jensen, biased downward for finite $K$ — which Chapter 5 turns into a training objective.

::: exercise m4-e1
title: The VAE objective
points: 6
--- prompt
Starting from $\log p_\theta(x) = \mathcal{L}(q) + \mathrm{KL}(q(z)\|p_\theta(z\mid x))$, take $q = q_\phi(z\mid x)$ and show the ELBO equals $\mathbb{E}_{q_\phi}[\log p_\theta(x\mid z)] - \mathrm{KL}(q_\phi(z\mid x)\|p(z))$. Explain what each term encourages, and what optimising over $\phi$ does to the KL to the *true posterior*.
--- solution
$\mathcal{L} = \mathbb{E}_{q_\phi}[\log p_\theta(x,z) - \log q_\phi(z\mid x)] = \mathbb{E}_{q_\phi}[\log p_\theta(x\mid z)] + \mathbb{E}_{q_\phi}[\log p(z) - \log q_\phi(z\mid x)] = \mathbb{E}_{q_\phi}[\log p_\theta(x\mid z)] - \mathrm{KL}(q_\phi(z\mid x)\|p(z))$.

The first term rewards codes $z$ from which the decoder reconstructs $x$ well; the second keeps each encoding close to the prior, limiting the information $z$ carries and keeping the latent space usable for sampling.

Because $\log p_\theta(x)$ does not depend on $\phi$, maximising $\mathcal{L}$ over $\phi$ is exactly minimising $\mathrm{KL}(q_\phi(z\mid x)\|p_\theta(z\mid x))$: the encoder is trained to approximate the true posterior of the current decoder. Maximising over $\theta$ raises $\log p_\theta(x)$ but can also lower the KL by making the true posterior easier to approximate.
--- rubric
- Correct split of $\log p(x,z)$ into $\log p(x\mid z) + \log p(z)$ and identification of the KL to the prior.
- Interpretation of both terms.
- States that optimising $\phi$ minimises the KL to the true posterior because $\log p_\theta(x)$ is $\phi$-independent.
:::

::: exercise m4-e2
title: Gaussian KL in terms of log-variance
points: 4
--- prompt
Encoders usually output $\ell = \log\sigma^2$ rather than $\sigma$. Write $\mathrm{KL}(\mathcal{N}(\mu,\operatorname{diag}e^{\ell})\|\mathcal{N}(0,I))$ and its gradients with respect to $\mu_j$ and $\ell_j$. Why is the log-variance parameterisation preferred?
--- solution
$\mathrm{KL} = \tfrac12\sum_j(\mu_j^2 + e^{\ell_j} - 1 - \ell_j)$.

$\partial\mathrm{KL}/\partial\mu_j = \mu_j$ and $\partial\mathrm{KL}/\partial\ell_j = \tfrac12(e^{\ell_j} - 1)$.

The network output is unconstrained (any real $\ell$ gives a valid positive variance) and the KL is smooth and convex in $\ell$ with minimum at $\ell=0$. Parameterising $\sigma$ directly needs a positivity constraint and has a $-\log\sigma$ term whose gradient blows up as $\sigma\to0$.
--- rubric
- Correct formula.
- Correct gradients.
- Gives the unconstrained/numerical-stability reason.
:::

::: exercise m4-e3
title: Likelihoods are losses in disguise
points: 6
--- prompt
(a) Show that for a Bernoulli decoder with logits $\eta(z)$, $-\log p(x\mid z)$ equals the binary cross-entropy summed over pixels. (b) For a Gaussian decoder $\mathcal{N}(\hat x(z), s^2 I)$ in $D$ dimensions, write $-\log p(x\mid z)$ and show that maximising the ELBO is equivalent to minimising $\|x-\hat x\|^2 + 2s^2\,\mathrm{KL}$ up to constants. What does that imply about choosing $s^2$?
--- solution
(a) With $p_d = \sigma(\eta_d)$, $\log p(x\mid z) = \sum_d[x_d\log p_d + (1-x_d)\log(1-p_d)]$, so $-\log p(x\mid z) = \sum_d\mathrm{BCE}(x_d, p_d)$ — the sum, not the mean.

(b) $-\log p(x\mid z) = \frac{\|x-\hat x(z)\|^2}{2s^2} + \frac D2\log(2\pi s^2)$. The negative ELBO is then $\frac{1}{2s^2}\mathbb{E}\|x-\hat x\|^2 + \mathrm{KL} + \text{const}$; multiplying by $2s^2>0$ gives $\mathbb{E}\|x-\hat x\|^2 + 2s^2\,\mathrm{KL}$. So $s^2$ acts exactly as a $\beta$ on the KL: small $s^2$ favours sharp reconstructions and informative latents (risking a mismatch between aggregate posterior and prior), large $s^2$ favours latents close to the prior (risking posterior collapse). One can also learn $s^2$, which makes it a proper maximum-likelihood choice.
--- rubric
- (a) Correct BCE identity, with the sum over pixels noted.
- (b) Correct Gaussian negative log-likelihood and rescaling argument.
- Interprets $s^2$ as an implicit $\beta$ with the right direction of effect.
:::

::: exercise m4-e4
title: Approximation and amortisation gaps
points: 6
--- prompt
Define $\mathcal{L}^\star(x) = \max_{q\in\mathcal{Q}}\mathcal{L}(q;x)$, where $\mathcal{Q}$ is the diagonal-Gaussian family. Decompose $\log p_\theta(x) - \mathcal{L}(q_\phi(\cdot\mid x);x)$ into two non-negative gaps, express each as a difference of KL divergences to the true posterior, and describe one experiment that measures each.
--- solution
$$\log p_\theta(x) - \mathcal{L}(q_\phi) = \underbrace{\big[\log p_\theta(x) - \mathcal{L}^\star\big]}_{\text{approximation}} + \underbrace{\big[\mathcal{L}^\star - \mathcal{L}(q_\phi)\big]}_{\text{amortisation}}.$$
Using $\log p = \mathcal{L}(q) + \mathrm{KL}(q\|p(z\mid x))$: approximation gap $=\min_{q\in\mathcal{Q}}\mathrm{KL}(q\|p(z\mid x))\ge0$; amortisation gap $=\mathrm{KL}(q_\phi\|p(z\mid x)) - \min_{q\in\mathcal Q}\mathrm{KL}(q\|p(z\mid x))\ge0$.

Measurement: estimate $\log p_\theta(x)$ with many importance samples (e.g. $K=5000$). Compute $\mathcal{L}(q_\phi)$ from the encoder. Estimate $\mathcal{L}^\star$ by initialising per-example variational parameters at the encoder output and optimising them directly (SVI-style) until convergence. The two differences give the two gaps. Repeating with a flow-based $\mathcal{Q}$ shows how much the approximation gap shrinks.
--- rubric
- Correct two-term decomposition with both terms non-negative.
- Expresses each in KL terms.
- Sensible experiment: IS estimate of $\log p$ plus per-datapoint optimisation for $\mathcal{L}^\star$.
:::

::: exercise m4-e5
title: ELBO surgery
points: 10
--- prompt
Let $q(x,z) = p_\text{data}(x)\,q_\phi(z\mid x)$ and $q(z) = \int q(x,z)\,dx$. Prove that
$$\mathbb{E}_{p_\text{data}(x)}\big[\mathrm{KL}(q_\phi(z\mid x)\,\|\,p(z))\big] = I_q(x;z) + \mathrm{KL}(q(z)\,\|\,p(z)),$$
where $I_q(x;z) = \mathbb{E}_{q(x,z)}\big[\log\frac{q(z\mid x)}{q(z)}\big]$. Use the result to explain why simply pushing the KL term to zero is not what we want.
--- solution
Insert $q(z)$:
$$\mathbb{E}_{p_\text{data}}\mathbb{E}_{q(z\mid x)}\Big[\log\frac{q(z\mid x)}{p(z)}\Big] = \mathbb{E}_{q(x,z)}\Big[\log\frac{q(z\mid x)}{q(z)}\Big] + \mathbb{E}_{q(x,z)}\Big[\log\frac{q(z)}{p(z)}\Big].$$
The first term is $I_q(x;z)$. In the second the integrand depends only on $z$, and the $z$-marginal of $q(x,z)$ is $q(z)$, so it equals $\mathbb{E}_{q(z)}[\log q(z)/p(z)] = \mathrm{KL}(q(z)\|p(z))$.

Both terms are non-negative. Driving the average KL to zero forces $I_q(x;z)=0$: the code carries no information about $x$ (posterior collapse). What we actually want is a small $\mathrm{KL}(q(z)\|p(z))$ — so samples from the prior land where the decoder was trained — while keeping enough mutual information to reconstruct. The ELBO trades these off through a single term, which is one motivation for $\beta$-VAE, InfoVAE and learned priors.
--- rubric
- Correct insertion of $q(z)$ and splitting.
- Correct identification of both terms, including the marginalisation step for the second.
- Interpretation: zero KL implies zero mutual information; the useful target is the aggregate-posterior mismatch.
:::
