---
id: capstone
title: Capstone: latent diffusion from your own parts
hours: 1.5
---

Assemble a miniature Stable Diffusion from components you have already written, then explain what each variational piece contributes. The code is a project rather than a set of functions to fill in: `src/varcourse/solutions/capstone.py` is a complete reference to compare against, and `examples/capstone_latent_diffusion.py` runs the whole pipeline.

## Build

1. **Stage 1, autoencoder.** Train the KL-regularised convolutional autoencoder on Fashion-MNIST (or CIFAR-10 if you have a GPU), mapping $28\times28$ images to a $4\times7\times7$ latent. Use a small KL weight, around $10^{-6}$, as in Rombach et al. Reuse your Chapter 4 KL and reparameterisation code.
2. **Stage 2, latent prior.** Freeze the autoencoder, encode the training set with the posterior mean, rescale latents to unit standard deviation, and train a class-conditional flow-matching model on them (Chapter 9), replacing the label with a null token 10% of the time.
3. **Stage 3, guided sampling.** Sample with classifier-free guidance at $w\in\{0, 1, 3, 7\}$ and decode.

```
uv run python examples/capstone_latent_diffusion.py            # full run (about 10-20 min on a laptop GPU)
uv run python examples/capstone_latent_diffusion.py --smoke    # 10-second check
uv run pytest tests/test_capstone.py -v
```

## Report (one page)

- Sample grids at each guidance weight.
- A quality proxy: accuracy of a small classifier on your samples, and a nearest-neighbour check against the training set for memorisation. (FID if you have the tooling.)
- Training time compared with pixel-space diffusion from Chapter 7.
- Answers to the two exercises below.

## Going further

- **Theory of VI:** Wainwright & Jordan, "Graphical Models, Exponential Families, and Variational Inference" (2008).
- **A general framework:** Albergo, Boffi & Vanden-Eijnden, "Stochastic Interpolants" (2023), which contains diffusion and flow matching as special cases.
- **Courses:** Stanford CS236 (Deep Generative Models); MIT 6.S184 (Flow Matching and Diffusion Models).
- **Derivations to check your work:** Lilian Weng, "What are Diffusion Models?"; Yang Song, "Generative Modeling by Estimating Gradients of the Data Distribution"; Sander Dieleman's blog posts on diffusion and guidance.
- **Code:** Hugging Face `diffusers`; Meta's `flow_matching` library.

::: exercise cap-e1
title: Which bound does each stage optimise?
points: 10
--- prompt
For the two-stage latent diffusion model you built: (a) write the objective of stage 1 as a weighted ELBO and say what the KL weight trades off; (b) write the objective of stage 2 and say in what sense it is (or is not) an ELBO; (c) explain why the full system's $\log p(x)$ is not simply the sum of the two stages' bounds, and propose how you would obtain a valid lower bound on $\log p(x)$ for the whole model.
--- solution
(a) Stage 1 minimises $\mathbb{E}_{q_\phi(z\mid x)}[-\log p_\theta(x\mid z)] + \beta\,\mathrm{KL}(q_\phi(z\mid x)\|\mathcal{N}(0,I))$ with $\beta\approx10^{-6}$: a $\beta$-VAE at very high rate (Chapter 5). The tiny $\beta$ buys sharp reconstructions (low distortion) and a latent space that is merely kept bounded and smooth; it does not make the aggregate posterior close to $\mathcal{N}(0,I)$, which is why we cannot sample from the prior directly.

(b) Stage 2 fits a model $p_\psi(z)$ to the encoded latents, by flow matching: a weighted diffusion-style loss on $z$. With the likelihood weighting (Chapter 8) it would be an ELBO on $\log p_\psi(z)$ for the encoded $z$; with the uniform-$t$ CFM weighting it is a different weighting of the same per-noise-level losses, i.e. an ELBO only under noise augmentation (Kingma & Gao), not a bound on $\log p_\psi(z)$ itself.

(c) The full generative model is $p(x) = \int p_\theta(x\mid z)p_\psi(z)\,dz$. A valid bound uses the encoder as the variational posterior: $\log p(x)\ge\mathbb{E}_{q_\phi(z\mid x)}[\log p_\theta(x\mid z) + \log p_\psi(z) - \log q_\phi(z\mid x)]$. It needs $\log p_\psi(z)$ at sampled $z$ — computable with the probability-flow ODE (exact up to solver error) or lower-bounded by the diffusion ELBO, which keeps the whole thing a bound. Stage 1's KL weight is irrelevant at evaluation time; the entropy of $q_\phi$ appears with weight 1. Sampling $z$ (not the posterior mean) is needed for the bound.
--- rubric
- (a) Weighted ELBO and correct interpretation of the tiny KL weight.
- (b) Stage 2 as a (weighted) diffusion/flow loss, with a correct statement about when it is an ELBO.
- (c) Correct full-model bound using the encoder and $\log p_\psi(z)$ via PF-ODE or the diffusion ELBO.
:::

::: exercise cap-e2
title: Guidance, diversity and memorisation
points: 8
--- prompt
Using your sample grids and the theory from Chapter 9, explain the trends you see as $w$ goes from 0 to 7, in terms of $p(x)\,p(c\mid x)^w$. Then explain why the nearest-neighbour memorisation check matters more for a small dataset and a large $w$, and give one concrete change to the training setup that would reduce memorisation.
--- solution
At $w=0$ samples come from the unconditional model, so classes mix (labels are ignored). At $w=1$ they follow $p(x\mid c)$: correct class with natural variety. As $w$ grows they follow $p(x)p(c\mid x)^w$, which concentrates where the implicit classifier is most confident: samples become more prototypical, higher contrast and less diverse, and at large $w$ often oversaturated or distorted because the guided score leaves the region the model was trained on (the noised family is not a true diffusion, as in m9-e3).

Memorisation: a flexible model trained to convergence on a small dataset can approach the empirical distribution, whose samples are exact training points; high $w$ further concentrates samples onto the most class-typical training examples. So nearest-neighbour distances to the training set shrink and copies become likely. Mitigations: stop earlier or use a smaller model, train on more data or with augmentation, use more label dropout or a lower $w$, or add noise to latents (stage-1 KL weight higher). Any one with a clear rationale is fine.
--- rubric
- Correct description of the $w=0$, $w=1$, $w>1$ regimes in terms of the guided distribution.
- Explains why small data and high $w$ increase memorisation risk.
- Gives a concrete, justified mitigation.
:::
