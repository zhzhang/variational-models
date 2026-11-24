---
id: m9
title: Modern frontier: latent diffusion, flow matching, guidance
hours: 1.5
code: m9_flow_matching
examples: examples/m9_flow_matching_vs_ddpm.py
---

Today's production image, video and audio generators are assembled from parts you have already built: a VAE-style autoencoder to compress the data, a diffusion or flow model on the latents, classifier-free guidance at sampling time, and often distillation to cut the number of steps. This chapter maps each part back to an earlier chapter, with one new idea worked in detail: **flow matching**.

**Reading (55 min).** Read the abstract, the method section and the main figure of each.

| Paper | Idea | Builds on |
| --- | --- | --- |
| Rombach et al., "High-Resolution Image Synthesis with Latent Diffusion Models" (CVPR 2022) | Train a KL- or VQ-regularised autoencoder, then diffuse in its latent space | Ch. 4–5, 7 |
| Ho & Salimans, "Classifier-Free Diffusion Guidance" (2022) | Combine conditional and unconditional predictions to trade diversity for fidelity | Ch. 8 |
| Peebles & Xie, "Scalable Diffusion Models with Transformers" (ICCV 2023) | Transformer backbone for latent diffusion | Ch. 7 |
| Lipman et al., "Flow Matching for Generative Modeling" (ICLR 2023); Liu, Gong & Liu, "Rectified Flow" (ICLR 2023) | Regress a velocity field along a simple interpolation path | Ch. 6, 8 |
| Esser et al., "Scaling Rectified Flow Transformers" (Stable Diffusion 3, ICML 2024) | Rectified flow at scale with SNR-based timestep weighting | Ch. 8–9 |
| Salimans & Ho, "Progressive Distillation" (ICLR 2022); Song et al., "Consistency Models" (ICML 2023) | 1–4 step sampling | Ch. 8 |
| Wang et al., "ProlificDreamer" (NeurIPS 2023) | Variational score distillation: particle VI with a diffusion prior | Ch. 2–3 |
| Sahoo et al., "Masked Diffusion Language Models" (NeurIPS 2024); Lou, Meng & Ermon, "SEDD" (ICML 2024) | Diffusion on discrete tokens, trained on an ELBO | Ch. 5, 7 |

## Latent diffusion

Pixel-space diffusion spends most of its capacity and compute on imperceptible detail. Rombach et al. first train an autoencoder with a perceptual and adversarial loss plus a *tiny* KL weight (around $10^{-6}$) or a VQ layer — just enough regularisation to keep the latent space smooth and bounded — and then train a diffusion model on the latents. That is a two-stage variational model: the first stage is a VAE with the rate pushed high (Chapter 5's rate–distortion picture), and the second stage is a learned prior over its latents, replacing the $\mathcal{N}(0,I)$ that made VAE samples poor.

## Flow matching

Pick an interpolation between data and noise. The linear (rectified-flow) path is

$$
x_t = (1-t)\,x_0 + t\,\epsilon,\qquad t\in[0,1],
$$

with conditional velocity $\frac{d}{dt}x_t = \epsilon - x_0$. The **marginal** velocity field $u_t(x) = \mathbb{E}[\epsilon - x_0\mid x_t = x]$ generates exactly the marginals of $x_t$ (by the continuity equation of Chapter 6), so integrating $\dot x = u_t(x)$ from $t=1$ (noise) to $t=0$ produces data. We cannot evaluate $u_t$, but — just like denoising score matching — regressing on the *conditional* target gives the same minimiser:

$$
\mathcal{L}_\text{CFM}(\theta) = \mathbb{E}_{t,\,x_0,\,\epsilon}\big\|v_\theta(x_t,t) - (\epsilon - x_0)\big\|^2.
$$

Training is simulation-free (no ODE solves), and because the conditional paths are straight, the learned trajectories are much straighter than those of the diffusion ODE, so far fewer integration steps are needed.

The linear path is a diffusion schedule in disguise: $\alpha_t = 1-t$, $\sigma_t = t$, so $\lambda_t = 2\log\frac{1-t}{t}$. A velocity prediction is an affine function of an $\epsilon$-prediction and an $x_0$-prediction at the same $x_t$, and the CFM loss is a weighted diffusion loss in the sense of Chapter 8 (Kingma & Gao 2023; Gao et al., "Diffusion Meets Flow Matching", 2024).

::: animation flow-vs-diffusion
Trajectories from noise (left) to an 8-mode target, computed with the exact marginal velocity for flow matching and the exact score for the diffusion probability-flow ODE. Flow-matching paths are close to straight lines, so a handful of Euler steps already lands on the modes; diffusion paths curve, and the same number of steps undershoots. Use the step slider to compare at equal compute.
:::

## Classifier-free guidance

Train one network on both conditional and unconditional inputs by replacing the label with a null token 10–20% of the time. At sampling time combine the two predictions:

$$
\hat\epsilon_w = \hat\epsilon(x_t,\varnothing) + w\big(\hat\epsilon(x_t,c) - \hat\epsilon(x_t,\varnothing)\big).
$$

Because $\epsilon$-predictions are affine in the score, this corresponds to the score of $p(x)^{1-w}p(x\mid c)^w\propto p(x)\,p(c\mid x)^w$: the class likelihood raised to a power. $w>1$ sharpens toward prototypical examples of the class at the cost of diversity. The same formula works for velocity predictions.

::: animation cfg-guidance
Two overlapping classes in 2-D. Samples are drawn with the guided score at weight $w$. At $w=0$ you get the unconditional mixture, at $w=1$ the true class-conditional, and at larger $w$ the samples are pushed away from the other class and concentrate where $p(c\mid x)$ is highest.
:::

## Distillation

Every sampler so far needs tens of network evaluations. Progressive distillation trains a student to match two teacher DDIM steps in one, halving the step count repeatedly. Consistency models train a network to map *any* point on a probability-flow ODE trajectory directly to its endpoint, enabling one-step generation. Both rely on the deterministic ODE of Chapter 8.

::: exercise m9-e1
title: Conditional flow matching has the right gradient
points: 10
--- prompt
Let $u_t(x) = \mathbb{E}[\epsilon - x_0\mid x_t = x]$ and define $\mathcal{L}_\text{FM}(\theta) = \mathbb{E}_{t,x_t}\|v_\theta(x_t,t) - u_t(x_t)\|^2$ and $\mathcal{L}_\text{CFM}(\theta) = \mathbb{E}_{t,x_0,\epsilon}\|v_\theta(x_t,t) - (\epsilon - x_0)\|^2$. Show $\mathcal{L}_\text{CFM}(\theta) = \mathcal{L}_\text{FM}(\theta) + C$ with $C$ independent of $\theta$. Conclude that they have the same gradients and the same minimiser.
--- solution
Let $y = \epsilon - x_0$. Expand $\mathcal{L}_\text{CFM} = \mathbb{E}\|v_\theta\|^2 - 2\mathbb{E}[v_\theta(x_t,t)^\top y] + \mathbb{E}\|y\|^2$. By the tower property, conditioning on $(t, x_t)$:
$$\mathbb{E}[v_\theta(x_t,t)^\top y] = \mathbb{E}\big[v_\theta(x_t,t)^\top\mathbb{E}[y\mid x_t,t]\big] = \mathbb{E}[v_\theta^\top u_t(x_t)].$$
And $\mathcal{L}_\text{FM} = \mathbb{E}\|v_\theta\|^2 - 2\mathbb{E}[v_\theta^\top u_t] + \mathbb{E}\|u_t\|^2$. Subtracting, $\mathcal{L}_\text{CFM} - \mathcal{L}_\text{FM} = \mathbb{E}\|y\|^2 - \mathbb{E}\|u_t(x_t)\|^2 = \mathbb{E}\operatorname{tr}\operatorname{Cov}(y\mid x_t,t)$, which does not depend on $\theta$. Hence $\nabla_\theta\mathcal{L}_\text{CFM} = \nabla_\theta\mathcal{L}_\text{FM}$, and both are minimised by $v_\theta = u_t$ (for an expressive enough family).
--- rubric
- Expands both squares.
- Tower property to replace the conditional target with $u_t$ in the cross term.
- Identifies the constant (expected conditional variance) and concludes equal gradients and minimisers.
:::

::: exercise m9-e2
title: Flow matching as a diffusion schedule
points: 8
--- prompt
For $x_t = (1-t)x_0 + t\epsilon$: (a) give $\alpha_t$, $\sigma_t$ and $\log\mathrm{SNR}(t)$; (b) given predictions $\hat\epsilon$ and $\hat x_0$ that are consistent with $x_t$, express the velocity $v = \hat\epsilon - \hat x_0$ in terms of $x_t$ and $\hat\epsilon$ alone, and in terms of $x_t$ and $\hat x_0$ alone; (c) show the CFM loss equals an $\epsilon$-prediction loss with weight $1/(1-t)^2$.
--- solution
(a) $\alpha_t = 1-t$, $\sigma_t = t$, $\log\mathrm{SNR} = 2\log\frac{1-t}{t}$ (from $+\infty$ at $t=0$ to $-\infty$ at $t=1$).

(b) Consistency means $x_t = (1-t)\hat x_0 + t\hat\epsilon$. Then $\hat x_0 = \frac{x_t - t\hat\epsilon}{1-t}$, so $v = \hat\epsilon - \frac{x_t - t\hat\epsilon}{1-t} = \frac{\hat\epsilon - x_t}{1-t}$. Similarly $\hat\epsilon = \frac{x_t - (1-t)\hat x_0}{t}$, so $v = \frac{x_t - \hat x_0}{t}$.

(c) The true conditional velocity is $\frac{\epsilon - x_t}{1-t}$ by the same algebra, so $\|v_\theta - (\epsilon-x_0)\|^2 = \frac{\|\hat\epsilon_\theta - \epsilon\|^2}{(1-t)^2}$ when $v_\theta$ is parameterised through $\hat\epsilon_\theta$. Equivalently, in $x_0$ terms the weight is $1/t^2$. Uniform $t$ plus this weight is one particular weighting $w(\lambda)$ in Chapter 8's sense.
--- rubric
- Correct schedule and log-SNR.
- Both velocity expressions.
- Correct weight $1/(1-t)^2$ (or $1/t^2$ for $x_0$), linked to a diffusion weighting.
:::

::: exercise m9-e3
title: What classifier-free guidance samples
points: 8
--- prompt
Show that $\nabla\log p(x) + w\big(\nabla\log p(x\mid c) - \nabla\log p(x)\big)$ is the score of $\tilde p_w(x\mid c)\propto p(x)\,p(c\mid x)^w$. Explain why $w>1$ reduces diversity, and why sampling with the guided score at each noise level does *not* in general produce exact samples from $\tilde p_w$ at $t=0$.
--- solution
By Bayes, $\nabla_x\log p(x\mid c) = \nabla_x\log p(c\mid x) + \nabla_x\log p(x)$ ($\log p(c)$ is constant in $x$). So the guided score is $\nabla\log p(x) + w\nabla\log p(c\mid x) = \nabla_x\log\big(p(x)p(c\mid x)^w\big)$, the score of $\tilde p_w$ up to its normaliser.

For $w>1$, the factor $p(c\mid x)^w$ is sharper than $p(c\mid x)$: it concentrates mass where the classifier is most confident (away from other classes' regions), so the distribution is more peaked and less diverse; as $w\to\infty$ it approaches the set of maximisers of $p(c\mid x)$ weighted by $p(x)$.

At noise level $t$, guidance uses $p_t(x)p_t(c\mid x)^w$, where both factors are noised marginals. But the family $\{p_t(x)p_t(c\mid x)^w\}_t$ is not the set of marginals of any single diffusion of $\tilde p_w$: noising does not commute with raising to a power. So the sampler follows scores of a sequence of distributions that are not consistent with one forward process, and the endpoint is only approximately $\tilde p_w$. (It is still useful; the approximation is why guidance needs tuning.)
--- rubric
- Bayes decomposition of the conditional score and the resulting $p(x)p(c\mid x)^w$.
- Correct diversity explanation.
- Identifies that noised products/powers are not the marginals of a single diffusion.
:::
