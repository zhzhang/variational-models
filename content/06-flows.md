---
id: m6
title: Richer posteriors: normalizing flows
hours: 1.5
code: m6_flows
examples: examples/m6_flow_targets.py
---

The diagonal Gaussian posterior is the main source of the approximation gap. A **normalizing flow** builds a flexible $q$ by pushing a simple base sample through a chain of invertible maps, keeping track of how each map stretches volume so the density stays computable. This chapter introduces flows as variational posteriors, then takes the continuous-time limit — the instantaneous change-of-variables formula — which is the bridge to the probability-flow ODE (Chapter 8) and flow matching (Chapter 9).

**Reading (35 min).** Rezende & Mohamed, "Variational Inference with Normalizing Flows" (ICML 2015); Papamakarios et al., "Normalizing Flows for Probabilistic Modeling and Inference" (JMLR 2021), §1–3; Dinh, Sohl-Dickstein & Bengio, "Density Estimation using Real NVP" (ICLR 2017); skim Kingma et al., "Improved VI with Inverse Autoregressive Flow" (2016); Chen et al., "Neural Ordinary Differential Equations" (NeurIPS 2018), §4.

## Change of variables

If $z_0\sim q_0$ and $z_K = f_K\circ\cdots\circ f_1(z_0)$ with each $f_k$ a diffeomorphism, then

$$
\log q_K(z_K) = \log q_0(z_0) - \sum_{k=1}^K\log\left|\det\frac{\partial f_k}{\partial z_{k-1}}\right|.
$$

For VI we never need to invert the flow: sample $z_0$, push it forward, and accumulate log-determinants. The ELBO for an unnormalised target $\tilde p$ is

$$
\mathcal{L} = \mathbb{E}_{z_0\sim q_0}\Big[\log\tilde p(z_K) - \log q_0(z_0) + \sum_k\log\Big|\det\frac{\partial f_k}{\partial z_{k-1}}\Big|\Big],
$$

and the pathwise estimator from Chapter 3 applies directly. The design problem is a family of maps that is expressive, invertible, and has a cheap Jacobian determinant (a general $d\times d$ determinant costs $O(d^3)$).

## Two families

**Planar flows** $f(z) = z + u\,h(w^\top z+b)$ bend space along one direction. The Jacobian is a rank-one update of the identity, so the matrix determinant lemma gives the determinant in $O(d)$. Invertibility needs $w^\top u\ge-1$ (for $h=\tanh$), enforced by reparameterising $u$. Each layer is weak; many are needed.

**Coupling layers** (RealNVP) split $z = (z_a, z_b)$, leave $z_a$ unchanged, and transform $z_b \mapsto z_b\odot\exp(s(z_a)) + t(z_a)$ with arbitrary networks $s, t$. The Jacobian is triangular, so its log-determinant is $\sum s(z_a)$, and the inverse is just as cheap. Alternating which half is transformed gives an expressive flow. Autoregressive flows (IAF, MAF) generalise this to one dimension at a time.

::: animation planar-flow
A cloud of samples from $\mathcal{N}(0, I)$ pushed through a sequence of planar layers, one at a time. Each layer contracts or expands space along its direction $w$; the colour shows the accumulated log-determinant (warm = expanded, so lower density). Press "random flow" to draw new layer parameters.
:::

## Continuous-time flows

Let the number of layers go to infinity with each layer an infinitesimal step, $dz/dt = v(z,t)$. The density along a trajectory then obeys the **instantaneous change of variables**

$$
\frac{d\log p_t(z(t))}{dt} = -\nabla\cdot v\big(z(t), t\big),
$$

so the log-determinant of a whole flow becomes the integral of the divergence of a velocity field. No architectural restrictions are needed for invertibility (an ODE with a Lipschitz field is invertible by running it backwards), and the divergence can be estimated cheaply with Hutchinson's trick. Continuous normalizing flows were expensive to *train* by maximum likelihood because every step requires an ODE solve. Chapter 8 shows that a trained diffusion model already defines such an ODE, and Chapter 9 shows how to regress the velocity field directly, simulation-free.

::: exercise m6-e1
title: Change of variables
points: 6
--- prompt
Let $f:\mathbb{R}^d\to\mathbb{R}^d$ be a $C^1$ diffeomorphism and $y=f(z)$ with $z\sim q_0$. Derive $q_Y(y) = q_0(f^{-1}(y))\,\big|\det J_{f^{-1}}(y)\big| = q_0(z)\,|\det J_f(z)|^{-1}$, and the log form for a composition of $K$ maps.
--- solution
For any measurable set $B$, $P(Y\in B) = P(z\in f^{-1}(B)) = \int_{f^{-1}(B)}q_0(z)\,dz$. Substitute $z = f^{-1}(y)$ (multivariate change of variables for integrals, valid for a $C^1$ diffeomorphism): $dz = |\det J_{f^{-1}}(y)|\,dy$, so $P(Y\in B) = \int_B q_0(f^{-1}(y))|\det J_{f^{-1}}(y)|\,dy$, identifying the density. By the inverse function theorem $J_{f^{-1}}(y) = J_f(z)^{-1}$, so $|\det J_{f^{-1}}| = |\det J_f(z)|^{-1}$.

For $z_K = f_K\circ\cdots\circ f_1(z_0)$ apply this $K$ times (or use the chain rule $\det J = \prod\det J_{f_k}$): $\log q_K(z_K) = \log q_0(z_0) - \sum_k\log|\det J_{f_k}(z_{k-1})|$.
--- rubric
- Starts from probabilities of sets (or the CDF) and applies the change-of-variables theorem.
- Uses the inverse function theorem to switch between the two forms.
- Correct composition formula with the minus sign.
:::

::: exercise m6-e2
title: Planar-flow determinant
points: 6
--- prompt
For $f(z) = z + u\,h(w^\top z + b)$ with $u,w\in\mathbb{R}^d$, compute the Jacobian and use the matrix determinant lemma $\det(I + ab^\top) = 1 + b^\top a$ to show $\det J_f = 1 + u^\top\psi(z)$ with $\psi(z) = h'(w^\top z+b)\,w$. Why does $h=\tanh$ need $w^\top u\ge-1$ for invertibility?
--- solution
$J_f = I + u\,h'(w^\top z+b)\,w^\top = I + u\,\psi(z)^\top$. By the lemma, $\det J_f = 1 + \psi(z)^\top u = 1 + h'(w^\top z+b)\,w^\top u$.

Invertibility: decompose $z$ along $w$. The component $\alpha = w^\top z$ maps to $\alpha + (w^\top u)h(\alpha+b)$ (the orthogonal part is then determined), so $f$ is invertible iff this scalar map is monotone, i.e. $1 + (w^\top u)h'(\alpha+b) > 0$ for all $\alpha$ (strictly, $\ge0$ with isolated zeros suffices). For $\tanh$, $h'\in(0,1]$, so we need $1 + w^\top u\cdot h' > 0$ for all $h'\in(0,1]$, i.e. $w^\top u\ge-1$. The same condition keeps $\det J_f>0$.
--- rubric
- Correct rank-one Jacobian.
- Correct application of the determinant lemma.
- Invertibility argument via the scalar map along $w$ and the range of $\tanh'$.
:::

::: exercise m6-e3
title: Affine coupling layers
points: 6
--- prompt
For the RealNVP layer $y_a = z_a$, $y_b = z_b\odot\exp(s(z_a)) + t(z_a)$, write the Jacobian in block form, its log-determinant, and the inverse map. Explain why $s$ and $t$ can be arbitrary networks.
--- solution
$$J = \begin{pmatrix} I & 0\\ \partial y_b/\partial z_a & \operatorname{diag}(\exp s(z_a))\end{pmatrix},$$
block lower-triangular, so $\log|\det J| = \sum_j s_j(z_a)$.

Inverse: $z_a = y_a$, then $z_b = (y_b - t(y_a))\odot\exp(-s(y_a))$, with log-determinant $-\sum_js_j(y_a)$.

The off-diagonal block $\partial y_b/\partial z_a$ involves derivatives of $s$ and $t$ but never enters the determinant, and inversion only evaluates $s$ and $t$ forward (on the unchanged half). So neither needs to be invertible or have a tractable Jacobian.
--- rubric
- Block-triangular Jacobian and log-determinant $\sum s$.
- Correct inverse.
- Explains why $s,t$ are unrestricted.
:::

::: exercise m6-e4
title: Instantaneous change of variables
points: 10
--- prompt
Let $z(t)$ solve $\dot z = v(z,t)$ and let $p_t$ be the density of $z(t)$. Starting from the continuity equation $\partial_tp_t + \nabla\cdot(p_tv) = 0$, show that along a trajectory $\frac{d}{dt}\log p_t(z(t)) = -\nabla\cdot v(z(t),t)$. Then check it for $v(z) = Az$.
--- solution
By the chain rule along the trajectory,
$$\frac{d}{dt}p_t(z(t)) = \partial_tp_t + \nabla p_t\cdot\dot z = \partial_tp_t + \nabla p_t\cdot v.$$
The continuity equation expands to $\partial_tp_t = -\nabla\cdot(p_tv) = -\nabla p_t\cdot v - p_t\nabla\cdot v$. Substituting, $\frac{d}{dt}p_t(z(t)) = -p_t\,\nabla\cdot v$; dividing by $p_t$ gives $\frac{d}{dt}\log p_t(z(t)) = -\nabla\cdot v(z(t),t)$.

Check: $v = Az$ gives $z(t) = e^{tA}z(0)$, a linear map with $\log|\det e^{tA}| = \operatorname{tr}(tA)$. By the discrete formula $\log p_t(z(t)) = \log p_0(z(0)) - t\operatorname{tr}A$. The ODE gives $\frac{d}{dt}\log p = -\nabla\cdot(Az) = -\operatorname{tr}A$, integrating to the same thing.
--- rubric
- Total derivative along the trajectory.
- Correct expansion of the divergence of $p_tv$ and cancellation.
- Linear check via $\det e^{tA} = e^{t\operatorname{tr}A}$.
:::
