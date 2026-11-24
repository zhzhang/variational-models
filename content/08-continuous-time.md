---
id: m8
title: Continuous time: variational diffusion and score SDEs
hours: 2.0
code: m8_continuous
examples: examples/m8_continuous.py
---

Let the number of diffusion steps go to infinity. Two views of the limit emerge, and they describe the same object. The **variational** view (Kingma et al., VDM) shows the continuous-time ELBO depends on the noise schedule only through the signal-to-noise ratio at its two endpoints, so the schedule in between is a free choice of *weighting*, not of model. The **score** view (Song et al.) describes the forward process as a stochastic differential equation, sampling as solving a reverse-time SDE, and — remarkably — a deterministic ODE with the same marginals that gives exact likelihoods.

**Reading (50 min).** Kingma, Salimans, Poole & Ho, "Variational Diffusion Models" (NeurIPS 2021), §3–5; Song, Sohl-Dickstein, Kingma, Kumar, Ermon & Poole, "Score-Based Generative Modeling through Stochastic Differential Equations" (ICLR 2021), §2–4; Kingma & Gao, "Understanding Diffusion Objectives as the ELBO with Simple Data Augmentation" (NeurIPS 2023). Background: Vincent (2011) on denoising score matching; Karras et al., "EDM" (NeurIPS 2022).

## Signal-to-noise ratio

Write the forward marginal as $z_t = \alpha_tx + \sigma_t\epsilon$ for $t\in[0,1]$ and define $\mathrm{SNR}(t) = \alpha_t^2/\sigma_t^2$, strictly decreasing. In the variance-preserving case $\alpha_t^2 = \operatorname{sigmoid}(\lambda_t)$ and $\sigma_t^2 = \operatorname{sigmoid}(-\lambda_t)$ with $\lambda_t = \log\mathrm{SNR}(t)$. A noise schedule is just a monotone function $t\mapsto\lambda_t$.

## The continuous-time ELBO

VDM writes the $T$-step diffusion loss (the sum of the $L_{t-1}$ from Chapter 7) in terms of a denoiser $\hat x_\theta(z_t;t)$:

$$
\mathcal{L}_T = \frac T2\,\mathbb{E}_{\epsilon,\,i\sim U\{1..T\}}\Big[\big(\mathrm{SNR}(s) - \mathrm{SNR}(t)\big)\,\|x - \hat x_\theta(z_t;t)\|^2\Big],\qquad s = \tfrac{i-1}{T},\ t = \tfrac iT.
$$

As $T\to\infty$ the difference quotient becomes a derivative:

$$
\mathcal{L}_\infty = -\frac12\,\mathbb{E}_{\epsilon,\,t\sim U(0,1)}\Big[\mathrm{SNR}'(t)\,\|x - \hat x_\theta(z_t;t)\|^2\Big].
$$

Now change variables from $t$ to $v = \mathrm{SNR}(t)$:

$$
\mathcal{L}_\infty = \frac12\int_{\mathrm{SNR}_\text{min}}^{\mathrm{SNR}_\text{max}}\mathbb{E}_{x,\epsilon}\|x - \tilde x_\theta(z_v; v)\|^2\,dv.
$$

The schedule has vanished, apart from its endpoints. Two schedules with the same endpoints give the same ELBO for the same denoiser as a function of SNR. The schedule only changes the **variance** of the Monte Carlo estimate (where in SNR you put your samples of $t$), which is why VDM learns it to minimise variance. More generally, Kingma & Gao show that any monotone weighting of the per-SNR losses, including $L_\text{simple}$, is an ELBO of the data under noise augmentation.

::: animation sde-vs-ode
Both panels start from the same Gaussian noise and use the exact score of an 8-Gaussian mixture. Left: the reverse SDE — trajectories are jittery, and nearby starting points can end in different modes. Right: the probability-flow ODE — smooth, deterministic trajectories that land on the same distribution. The density strip at the bottom shows both endpoint histograms agree.
:::

## The SDE view

The DDPM forward chain is a discretisation of the **variance-preserving SDE**

$$
dx = -\tfrac12\beta(t)\,x\,dt + \sqrt{\beta(t)}\,dw,
$$

and more generally $dx = f(x,t)\,dt + g(t)\,dw$. Anderson (1982) showed the time reversal is again a diffusion,

$$
dx = \big[f(x,t) - g(t)^2\nabla_x\log p_t(x)\big]dt + g(t)\,d\bar w,
$$

running from $t=1$ to $t=0$. All it needs is the **score** $\nabla_x\log p_t$, which by Tweedie (Chapter 7) is what a denoiser learns. Training it is **denoising score matching**: regress $s_\theta(x_t,t)$ onto $\nabla_{x_t}\log q(x_t\mid x_0) = -\epsilon/\sigma_t$, which has the same minimiser as regressing onto the intractable marginal score.

## The probability-flow ODE

Among all processes with the marginals $p_t$, one is deterministic:

$$
\frac{dx}{dt} = f(x,t) - \tfrac12g(t)^2\nabla_x\log p_t(x).
$$

Exercise m8-e4 proves its marginals match via the Fokker–Planck equation. Because it is an ODE, it is a continuous normalizing flow (Chapter 6): the instantaneous change of variables gives exact log-likelihoods,

$$
\log p_0(x_0) = \log p_1(x_1) + \int_0^1\nabla\cdot v(x_t,t)\,dt,
$$

with the divergence estimated by Hutchinson's trick $\nabla\cdot v = \mathbb{E}_u[u^\top(\partial v/\partial x)u]$. It also enables high-order ODE solvers, deterministic encoding of data into noise, and the DDIM sampler, which is a first-order discretisation of this ODE.

## Which objective?

The ELBO, denoising score matching and "predict the noise" all train the same network up to a per-noise-level weighting $w(\lambda)$. The weighting decides where model capacity goes: likelihood-optimal weighting favours low noise (fine detail that matters for bits/dim), perceptual weightings favour mid-to-high noise (structure that matters to people). That is the whole difference.

::: exercise m8-e1
title: From discrete to continuous time
points: 8
--- prompt
Starting from $\mathcal{L}_T = \frac T2\mathbb{E}_{i}\big[(\mathrm{SNR}(s)-\mathrm{SNR}(t))\,\|x-\hat x_\theta(z_t;t)\|^2\big]$ with $s = t - 1/T$, show that $\mathcal{L}_T\to-\frac12\mathbb{E}_{t\sim U(0,1)}\big[\mathrm{SNR}'(t)\|x - \hat x_\theta(z_t;t)\|^2\big]$ as $T\to\infty$, stating the smoothness you assume.
--- solution
Write the expectation over $i$ as an average: $\mathcal{L}_T = \frac12\sum_{i=1}^T\big(\mathrm{SNR}(\tfrac{i-1}T)-\mathrm{SNR}(\tfrac iT)\big)\,m(\tfrac iT)$, where $m(t) = \mathbb{E}_\epsilon\|x-\hat x_\theta(z_t;t)\|^2$. By the mean value theorem, $\mathrm{SNR}(\tfrac{i-1}T)-\mathrm{SNR}(\tfrac iT) = -\mathrm{SNR}'(\xi_i)\tfrac1T$ for some $\xi_i$ in the interval. So $\mathcal{L}_T = -\frac12\sum_i\frac1T\,\mathrm{SNR}'(\xi_i)\,m(\tfrac iT)$, a Riemann sum. If $\mathrm{SNR}$ is $C^1$ and $m$ is continuous on $[0,1]$, it converges to $-\frac12\int_0^1\mathrm{SNR}'(t)\,m(t)\,dt = -\frac12\mathbb{E}_{t\sim U(0,1)}[\mathrm{SNR}'(t)\,m(t)]$. The result is non-negative because $\mathrm{SNR}'<0$.
--- rubric
- Rewrites the expectation as a sum over $i$ with $1/T$ weights.
- Mean value theorem (or Taylor) to get the derivative.
- Riemann-sum limit with stated regularity; notes the sign.
:::

::: exercise m8-e2
title: The ELBO is invariant to the schedule
points: 8
--- prompt
Assume the denoiser depends on $t$ only through $v=\mathrm{SNR}(t)$, $\hat x_\theta(z_t;t) = \tilde x_\theta(z;v)$, and note that $z_t = \alpha_tx+\sigma_t\epsilon$ has a distribution (given $x$) determined by $v$ up to scaling. By changing variables $v = \mathrm{SNR}(t)$, show $\mathcal{L}_\infty = \frac12\int_{v_\text{min}}^{v_\text{max}}\mathbb{E}\|x - \tilde x_\theta(z_v;v)\|^2dv$. What can a learned schedule still improve, and what can't it?
--- solution
$\mathcal{L}_\infty = -\frac12\int_0^1\mathrm{SNR}'(t)\,m(\mathrm{SNR}(t))\,dt$ with $m(v) = \mathbb{E}\|x-\tilde x_\theta(z_v;v)\|^2$. Substitute $v = \mathrm{SNR}(t)$, $dv = \mathrm{SNR}'(t)dt$; as $t$ goes $0\to1$, $v$ goes $v_\text{max}\to v_\text{min}$:
$$\mathcal{L}_\infty = -\frac12\int_{v_\text{max}}^{v_\text{min}}m(v)\,dv = \frac12\int_{v_\text{min}}^{v_\text{max}}m(v)\,dv.$$
(The scaling point: in the variance-preserving parameterisation $z_v$ has a fixed distribution for each $v$; for other parameterisations one rescales $z$ by $1/\alpha$ or passes $v$ to the network, which is equivalent.) The integrand and limits depend only on the endpoints, not on the path $t\mapsto v$. A learned schedule therefore cannot change the value of the ELBO for a given denoiser, but it changes where the uniform-$t$ samples fall in $v$, i.e. the variance of the Monte Carlo estimator and hence optimisation speed. Learning the endpoints can change the bound.
--- rubric
- Correct substitution including the reversal of the limits and sign.
- States that only the endpoints matter.
- Correctly says the schedule affects estimator variance, not the objective (endpoints excepted).
:::

::: exercise m8-e3
title: DDPM as a discretised SDE
points: 6
--- prompt
Show that the DDPM step $x_t = \sqrt{1-\beta_t}\,x_{t-1} + \sqrt{\beta_t}\,\epsilon$ with $\beta_t = \beta(t)\Delta t$ is, to first order in $\Delta t$, an Euler–Maruyama step of $dx = -\tfrac12\beta(t)x\,dt + \sqrt{\beta(t)}\,dw$. Then show the VP SDE preserves unit variance when $\operatorname{Var}(x_0) = 1$.
--- solution
$\sqrt{1-\beta(t)\Delta t} = 1 - \tfrac12\beta(t)\Delta t + O(\Delta t^2)$, so $x_t - x_{t-1} = -\tfrac12\beta(t)x_{t-1}\Delta t + \sqrt{\beta(t)}\sqrt{\Delta t}\,\epsilon + O(\Delta t^2)$. With $\Delta w = \sqrt{\Delta t}\,\epsilon\sim\mathcal{N}(0,\Delta t)$ this is the Euler–Maruyama step $\Delta x = f\Delta t + g\Delta w$ with $f = -\tfrac12\beta x$, $g = \sqrt\beta$.

Variance: for a linear SDE, $v(t) = \operatorname{Var}(x_t)$ satisfies $\dot v = 2\cdot(-\tfrac12\beta)v + g^2 = -\beta v + \beta = \beta(1-v)$ (Itô: $d(x^2) = 2x\,dx + g^2dt$). With $v(0)=1$, $v\equiv1$ is the solution. In general $v(t) = 1 - (1 - v(0))e^{-\int_0^t\beta}$, so the variance is driven to 1.
--- rubric
- First-order expansion of the square root.
- Identification of drift and diffusion with $\Delta w\sim\mathcal{N}(0,\Delta t)$.
- Variance ODE via Itô (or via the closed-form marginal) and the preserved-variance conclusion.
:::

::: exercise m8-e4
title: The probability-flow ODE has the right marginals
points: 10
--- prompt
For $dx = f(x,t)dt + g(t)dw$ in $\mathbb{R}^d$ the marginals obey the Fokker–Planck equation $\partial_tp_t = -\nabla\cdot(fp_t) + \tfrac12g^2\Delta p_t$. Show that this can be written as a continuity equation $\partial_tp_t = -\nabla\cdot(\tilde fp_t)$ with $\tilde f = f - \tfrac12g^2\nabla\log p_t$, and conclude that the ODE $\dot x = \tilde f(x,t)$ started from $p_0$ has marginals $p_t$.
--- solution
Use $\Delta p = \nabla\cdot\nabla p = \nabla\cdot(p\,\nabla\log p)$, since $\nabla p = p\nabla\log p$. Then
$$\partial_tp_t = -\nabla\cdot(fp_t) + \tfrac12g^2\nabla\cdot(p_t\nabla\log p_t) = -\nabla\cdot\Big(\big(f - \tfrac12g^2\nabla\log p_t\big)p_t\Big) = -\nabla\cdot(\tilde fp_t).$$
The density $\rho_t$ of an ODE $\dot x = \tilde f(x,t)$ satisfies the continuity equation $\partial_t\rho_t = -\nabla\cdot(\tilde f\rho_t)$ (Chapter 6). This is a linear first-order PDE in $\rho$ for a fixed (given) velocity field $\tilde f$; with $\rho_0 = p_0$ and enough regularity for uniqueness, $\rho_t = p_t$ for all $t$. Note $\tilde f$ depends on $p_t$ itself, but that is fine: we construct the ODE using the SDE's $p_t$, then check $p_t$ solves the ODE's continuity equation.
--- rubric
- Rewrites the Laplacian term using $\nabla p = p\nabla\log p$.
- Arrives at the continuity equation with the correct $\tilde f$ (factor $\tfrac12$).
- Uses uniqueness of the continuity equation's solution to conclude equality of marginals.
:::

::: exercise m8-e5
title: Denoising score matching
points: 8
--- prompt
Let $q(x_t) = \int p(x_0)\,q(x_t\mid x_0)dx_0$. Show that
$$\mathbb{E}_{q(x_t)}\|s(x_t) - \nabla\log q(x_t)\|^2 = \mathbb{E}_{p(x_0)q(x_t\mid x_0)}\|s(x_t) - \nabla_{x_t}\log q(x_t\mid x_0)\|^2 + C,$$
where $C$ does not depend on $s$. Conclude that both have the same minimiser, and write the DSM target for $q(x_t\mid x_0) = \mathcal{N}(\alpha_tx_0,\sigma_t^2I)$.
--- solution
Expand both squares. The $\|s\|^2$ terms agree because $x_t$ has marginal $q(x_t)$ in both. The squared-target terms do not involve $s$. The cross terms: on the left, $-2\mathbb{E}_{q(x_t)}[s^\top\nabla\log q(x_t)] = -2\int s(x_t)^\top\nabla q(x_t)\,dx_t$. Since $\nabla q(x_t) = \int p(x_0)\nabla_{x_t}q(x_t\mid x_0)\,dx_0 = \int p(x_0)q(x_t\mid x_0)\nabla_{x_t}\log q(x_t\mid x_0)\,dx_0$,
$$-2\int s^\top\nabla q\,dx_t = -2\,\mathbb{E}_{p(x_0)q(x_t\mid x_0)}\big[s(x_t)^\top\nabla_{x_t}\log q(x_t\mid x_0)\big],$$
which is the right-hand cross term. So the two objectives differ by a constant $C$ (the difference of the target-norm terms), and have the same minimiser — the marginal score.

For the Gaussian kernel, $\nabla_{x_t}\log q(x_t\mid x_0) = -(x_t-\alpha_tx_0)/\sigma_t^2 = -\epsilon/\sigma_t$, so DSM regresses $s(x_t)$ onto $-\epsilon/\sigma_t$; weighting by $\sigma_t^2$ gives $\mathbb{E}\|\sigma_ts(x_t)+\epsilon\|^2$, the noise-prediction loss.
--- rubric
- Expands both objectives and matches the $\|s\|^2$ terms.
- Correct cross-term identity via the derivative of the marginal.
- Concludes same minimiser; gives the Gaussian target $-\epsilon/\sigma_t$.
:::
