# Derivations

Everything the code does, proved or derived. Sections map onto modules:
Sec. 2 → `mcmc/metropolis.py`, Sec. 3 → `mcmc/gibbs.py`, Sec. 4 → `mcmc/hmc.py`
and `mcmc/nuts.py`, Sec. 5 → `mcmc/models.py`, Sec. 6 → `mcmc/diagnostics.py`,
Sec. 7 → `mcmc/ais.py`. Sec. 8 is a set of exercises over the whole document,
with collapsed solutions and a pointer to the test or experiment that checks
each answer.

## 1. The problem

We want expectations under a distribution known only up to a constant,

$$\pi(x) = \frac{\tilde\pi(x)}{Z}, \qquad Z = \int \tilde\pi(x)\,dx \text{ unknown},$$

which is exactly the situation in Bayesian inference: the posterior
$p(\theta \mid y) \propto p(y \mid \theta)\, p(\theta)$ has an intractable
normalizer $p(y)$. MCMC constructs a Markov chain $x_0, x_1, \dots$ whose
stationary distribution is $\pi$; then, under conditions in Sec. 1.2, time
averages converge:

$$\frac{1}{N}\sum_{t=1}^{N} f(x_t) \;\xrightarrow{\text{a.s.}}\; \mathbb{E}_\pi[f].$$

Everything below only ever evaluates **ratios** $\tilde\pi(x')/\tilde\pi(x)$,
so $Z$ cancels: that cancellation is the entire reason MCMC works with
unnormalized densities.

### 1.1 Invariance and detailed balance

A transition kernel $P(x \to x')$ leaves $\pi$ **invariant** if
$\int \pi(x) P(x \to x')\,dx = \pi(x')$. A stronger, easier-to-verify
condition is **detailed balance** (reversibility):

$$\pi(x)\,P(x \to x') = \pi(x')\,P(x' \to x) \quad \forall x, x'.$$

Integrating both sides over $x$ gives invariance immediately. Detailed
balance is sufficient, not necessary, but every sampler here satisfies it
(Gibbs blockwise, HMC after the momentum-flip construction).

### 1.2 From invariance to convergence

Invariance alone is not enough (a chain stuck at its start point trivially
preserves any $\pi$ supported there). The chain must also be
$\pi$-**irreducible** (every set with positive $\pi$-mass is reachable) and
**aperiodic**. For Harris-recurrent chains this yields the ergodic law of
large numbers and convergence of the marginal distribution of $x_t$ to $\pi$
in total variation (Meyn & Tweedie 2009; Roberts & Rosenthal 2004 is a
readable survey). A Gaussian random-walk proposal is positive everywhere, so
RWMH on a positive continuous target is irreducible and aperiodic; the same
holds for HMC because the momentum refresh is full-support.

## 2. Metropolis–Hastings

From $x$, propose $x' \sim q(\cdot \mid x)$ and accept with probability

$$\alpha(x \to x') = \min\!\left(1,\; \frac{\tilde\pi(x')\, q(x \mid x')}{\tilde\pi(x)\, q(x' \mid x)}\right),$$

otherwise stay at $x$.

**Claim: the resulting kernel satisfies detailed balance.**
For $x \ne x'$ the transition density is $P(x \to x') = q(x' \mid x)\,\alpha(x \to x')$. Then

$$\pi(x)\,q(x' \mid x)\,\min\!\left(1, \frac{\pi(x')q(x \mid x')}{\pi(x)q(x' \mid x)}\right)
= \min\Big(\pi(x)\,q(x' \mid x),\; \pi(x')\,q(x \mid x')\Big),$$

which is **symmetric under $x \leftrightarrow x'$**, hence equals
$\pi(x')\,P(x' \to x)$. The $x = x'$ (rejection) term balances trivially. ∎

With a symmetric proposal $q(x' \mid x) = q(x \mid x')$ (our Gaussian random
walk $x' = x + \sigma\varepsilon$), the ratio collapses to
$\min(1, \tilde\pi(x')/\tilde\pi(x))$: *always accept moves uphill, accept
downhill moves with probability equal to the density ratio*. In code this is
done in log space, $\log U < \log\tilde\pi(x') - \log\tilde\pi(x)$, to avoid
overflow.

**Scaling facts** (Roberts, Gelman & Gilks 1997): for product-form targets in
dimension $d \to \infty$, the optimal proposal scale is
$\sigma \propto d^{-1/2}$ and the optimal acceptance rate tends to
$\approx 0.234$ (in low dimension the optimum is higher). Two consequences
visible in our experiments: RWMH needs more, smaller steps as $d$ grows, and
even at the optimum it explores diffusively: distance covered grows like
$\sqrt{N}$, which is why its autocorrelation time on the correlated Gaussian
is ~37× HMC's.

## 3. Gibbs sampling

Partition $x = (x_1, \dots, x_K)$ into blocks and repeatedly resample block
$i$ from its **full conditional** $\pi(x_i \mid x_{-i})$.

**Claim: a full-conditional update is an MH move that is always accepted.**
Take the proposal $q(x' \mid x) = \pi(x_i' \mid x_{-i})$ with $x'_{-i} = x_{-i}$.
Using $\pi(x) = \pi(x_i \mid x_{-i})\,\pi(x_{-i})$:

$$\frac{\pi(x')\,q(x \mid x')}{\pi(x)\,q(x' \mid x)}
= \frac{\pi(x_i' \mid x_{-i})\,\pi(x_{-i})\;\pi(x_i \mid x_{-i})}
       {\pi(x_i \mid x_{-i})\,\pi(x_{-i})\;\pi(x_i' \mid x_{-i})} = 1. \;\blacksquare$$

Each block update leaves $\pi$ invariant; a fixed-order sweep (systematic
scan) is a composition of invariant kernels, hence invariant. The sweep is
not reversible as a whole, but invariance is all Sec. 1.2 needs.

### 3.1 Gaussian full conditionals

For $x \sim N(\mu, \Sigma)$ with precision $P = \Sigma^{-1}$, isolate the
terms in $\log\pi$ involving $x_i$:

$$\log\pi = -\tfrac12 (x-\mu)^\top P (x-\mu)
= -\tfrac12 P_{ii} x_i^2 + x_i\Big(P_{ii}\mu_i - \sum_{j\ne i} P_{ij}(x_j - \mu_j)\Big) + \text{const}.$$

A quadratic in $x_i$ is a Gaussian:

$$x_i \mid x_{-i} \sim N\!\Big(\mu_i - \tfrac{1}{P_{ii}}\sum_{j \ne i} P_{ij}(x_j - \mu_j),\; \tfrac{1}{P_{ii}}\Big).$$

**Why Gibbs can still mix slowly.** For the bivariate Gaussian with
correlation $\rho$, substituting the conditionals shows the sub-chain in
$x_1$ is an AR(1) process with coefficient $\rho^2$: each half-sweep loses
only a factor $\rho$ of memory. Lag-1 autocorrelation $\rho^2$ means
$\tau \approx (1+\rho^2)/(1-\rho^2)$, diverging as $\rho \to 1$: the
coordinate axes are simply the wrong directions to move in. (Verified
empirically in `tests/test_gibbs.py`.)

## 4. Hamiltonian Monte Carlo

### 4.1 Augmentation

Introduce a momentum $p \in \mathbb{R}^d$ and define the joint target

$$\pi(x, p) \propto e^{-H(x,p)}, \qquad
H(x, p) = U(x) + K(p), \quad U = -\log\tilde\pi(x), \quad K = \tfrac12 \lVert p\rVert^2.$$

Because $H$ separates, $x$ and $p$ are independent under the joint; the
$x$-marginal is exactly $\pi$ and $p \sim N(0, I)$. Sampling the joint and
discarding $p$ solves the original problem. (A general mass matrix $M$ gives
$K = \tfrac12 p^\top M^{-1} p$ and $p \sim N(0, M)$; the default is $M = I$, and
Sec. 4.8 adapts a diagonal $M$ as a preconditioner.)

### 4.2 Three properties of Hamiltonian flow

Hamilton's equations
$\dot x = \partial H/\partial p = p$, $\dot p = -\partial H/\partial x = -\nabla U(x)$
generate a flow $\Phi_t$ with:

1. **Energy conservation.**
   $\frac{dH}{dt} = \nabla_x H \cdot \dot x + \nabla_p H \cdot \dot p
   = \nabla U \cdot p + p \cdot (-\nabla U) = 0.$
2. **Volume preservation (Liouville).** The phase-space velocity field
   $V = (\partial H/\partial p, -\partial H/\partial x)$ has divergence
   $\nabla\!\cdot\!V = \sum_i \big(\partial^2 H/\partial x_i \partial p_i - \partial^2 H/\partial p_i \partial x_i\big) = 0$,
   so the flow has unit Jacobian.
3. **Time reversibility.** With $F(x,p) = (x,-p)$:
   $F \circ \Phi_t \circ F = \Phi_t^{-1}$ (run it backwards by flipping momentum).

If we could apply $\Phi_t$ exactly, the proposal $(x', p') = F(\Phi_t(x, p))$
would change $H$ by zero and be accepted always (see 4.4). We can't, so we
discretize, with an integrator chosen to keep properties 2 and 3 **exactly**
and lose only property 1 to $O(\varepsilon^2)$ error.

### 4.3 Leapfrog

One step of size $\varepsilon$ (kick–drift–kick):

$$p_{1/2} = p_0 + \tfrac{\varepsilon}{2}\nabla\log\tilde\pi(x_0), \qquad
x_1 = x_0 + \varepsilon\, p_{1/2}, \qquad
p_1 = p_{1/2} + \tfrac{\varepsilon}{2}\nabla\log\tilde\pi(x_1).$$

- **Volume preservation, exactly.** Each substep is a shear: the kick
  $(x, p) \mapsto (x,\, p + c\,g(x))$ has Jacobian
  $\begin{pmatrix} I & 0 \\ c\,\partial g/\partial x & I \end{pmatrix}$ with
  determinant 1; likewise the drift. A composition of unit-Jacobian maps has
  unit Jacobian.
- **Reversibility, exactly.** The step is a symmetric (palindromic)
  composition, so $F \circ L_\varepsilon^{n} \circ F = L_\varepsilon^{-n}$:
  flip the momentum and the same code retraces its path to float roundoff
  (asserted at $10^{-10}$ in `tests/test_hmc.py`).
- **Energy error, second order.** Symmetric one-step maps have local error
  $O(\varepsilon^3)$, hence global $O(\varepsilon^2)$ over a fixed trajectory
  time $T = L\varepsilon$; moreover leapfrog is *symplectic*, so it exactly
  conserves a nearby "shadow Hamiltonian", which keeps the energy error
  bounded (oscillating, not drifting) over long trajectories. The test
  halves $\varepsilon$ at fixed $T$ and checks the peak $|\Delta H|$ drops
  ~4×.

### 4.4 The accept step: MH for a deterministic involution

Let $S = F \circ L_\varepsilon^{L}$ (leapfrog $L$ steps, then flip momentum).
By the properties above, $S$ is (i) volume-preserving, $|\det DS| = 1$, and
(ii) an **involution**: $S(S(z)) = z$. For a deterministic involutive
volume-preserving proposal, accepting $z \to S(z)$ with probability

$$\alpha(z) = \min\!\left(1, \frac{\pi(S(z))}{\pi(z)}\right) = \min\!\left(1, e^{-\Delta H}\right),
\qquad \Delta H = H(S(z)) - H(z),$$

satisfies detailed balance w.r.t. the joint: the flux from a set $A$ to
$S(A)$ is $\int_A \pi(z)\,\alpha(z)\,dz = \int_A \min(\pi(z), \pi(S(z)))\,dz$,
and the reverse flux from $S(A)$ pulls back through $S$ (unit Jacobian,
$S^{-1} = S$) to the identical integrand. ∎

The full HMC iteration alternates two $\pi(x,p)$-invariant kernels:

1. **Momentum refresh** $p \sim N(0, I)$, an exact Gibbs draw from
   $\pi(p \mid x) = \pi(p)$ (Sec. 3's argument: always accepted).
2. **Trajectory + flip + MH accept** as above.

The final flip can be dropped in practice because $K(p) = K(-p)$ and step 1
discards $p$ anyway. Without step 1 the chain would be confined to a single
energy level set; the refresh is what moves the chain across energies.

**Why this beats a random walk.** Along a trajectory the position moves
$O(L\varepsilon)$ in a *consistent* direction guided by $\nabla\log\pi$,
instead of $O(\varepsilon\sqrt{L})$ diffusively; with $\Delta H = O(\varepsilon^2)$
the move is still accepted with high probability. Distant proposals + high
acceptance = small autocorrelation (measured: $\tau \approx 1.8$ vs $68$ for
RWMH on the $\rho = 0.9$ Gaussian).

**Divergences.** When $\varepsilon$ is too large for the local curvature
(stiffest direction roughly requires $\varepsilon < 2/\sqrt{\lambda_{\max}(\nabla^2 U)}$,
the stability bound of leapfrog on a quadratic), the discretization explodes,
$\Delta H \to \infty$, and the proposal is rejected. We flag
$\Delta H > 25$ as a divergence and report counts; clusters of divergences
mark regions the sampler cannot enter, i.e. *biased* exploration (funnel
experiment).

### 4.5 Step-size adaptation (dual averaging)

During warmup we tune $\log\varepsilon$ to drive the mean acceptance
probability $\alpha_t$ to a target $\delta$ (Hoffman & Gelman 2014, Alg. 5,
after Nesterov 2009):

$$\bar h_t = \Big(1 - \tfrac{1}{t + t_0}\Big)\bar h_{t-1} + \tfrac{\delta - \alpha_t}{t + t_0}, \qquad
\log\varepsilon_t = \mu - \tfrac{\sqrt{t}}{\gamma}\,\bar h_t, \qquad
\log\bar\varepsilon_t = t^{-\kappa}\log\varepsilon_t + (1 - t^{-\kappa})\log\bar\varepsilon_{t-1},$$

with $\mu = \log 10\varepsilon_0$, $\gamma = 0.05$, $t_0 = 10$,
$\kappa = 0.75$; after warmup $\varepsilon$ is frozen at $\bar\varepsilon$.
Adaptation during sampling would break invariance (the kernel would depend on
the chain's own history), which is why it must stop at the end of warmup.

### 4.6 Funnels and non-centering

Neal's funnel $v \sim N(0, \sigma_v^2)$, $x_i \mid v \sim N(0, e^v)$ defeats
any single step size: leapfrog's stability limit in the $x$-directions is
$\propto e^{v/2}$, varying by orders of magnitude over the range of $v$.
The cure is a change of variables, not a better tuner. Let $x_i = e^{v/2} z_i$.
The density transforms with the Jacobian $\big|\partial x/\partial z\big| = e^{(d-1)v/2}$:

$$p(v, z) = N(v; 0, \sigma_v^2)\prod_i N\!\big(e^{v/2} z_i;\, 0,\, e^v\big)\; e^{(d-1)v/2}
= N(v; 0, \sigma_v^2)\prod_i N(z_i; 0, 1),$$

because $N(e^{v/2}z; 0, e^v) = (2\pi e^v)^{-1/2} e^{-z^2/2} = e^{-v/2}\,N(z; 0, 1)$
and the $e^{\pm(d-1)v/2}$ factors cancel exactly. In $(v, z)$ the target is a
product of independent Gaussians, trivial for HMC. This is the same
transformation as the eight-schools non-centered parameterization
($\theta_j = \mu + \tau\eta_j$), where hierarchical posteriors develop the
identical funnel in $(\log\tau, \theta)$ whenever the data only weakly
identify the group-level scale.

### 4.7 The Rosenbrock/banana: closed-form ground truth from a curved target

The funnel varies *scale*; the Rosenbrock density varies *direction*: its mass
lies on a thin parabolic ridge whose local covariance rotates along the arc, so
again no single step size and unit mass are ideal. Take

$$p(x_1, x_2) \propto \exp\!\big[-(x_1 - a)^2 - b\,(x_2 - x_1^2)^2\big].$$

Unlike a generic banana this one has *fully closed-form* ground truth, because
the $b$-term is Gaussian in $x_2$. Read the density as a conditional times a
marginal. Integrating $x_2$ out,

$$\int e^{-b(x_2 - x_1^2)^2}\,dx_2 = \sqrt{\pi/b}\quad(\text{independent of }x_1),$$

so the $x_1$-marginal is exactly $x_1 \sim N(a, \tfrac12)$ and the conditional is
$x_2 \mid x_1 \sim N(x_1^2,\ \tfrac1{2b})$. The normalizer is
$\sqrt{\pi}\cdot\sqrt{\pi/b}$. Its moments follow from the normal identities
$\mathbb E[X^2] = \mu^2+\sigma^2$, $\operatorname{Var}[X^2] = 2\sigma^4 + 4\mu^2\sigma^2$,
$\operatorname{Cov}[X, X^2] = 2\mu\sigma^2$ applied to $X = x_1$ with
$\mu=a,\ \sigma^2=\tfrac12$:

$$\mathbb E[x_1]=a,\quad \operatorname{Var}[x_1]=\tfrac12,\qquad
\mathbb E[x_2]=a^2+\tfrac12,$$
$$\operatorname{Var}[x_2]=\underbrace{\tfrac1{2b}}_{\mathbb E[\operatorname{Var}(x_2\mid x_1)]}
+\underbrace{\tfrac12 + 2a^2}_{\operatorname{Var}(x_1^2)},\qquad
\operatorname{Cov}[x_1,x_2]=\operatorname{Cov}(x_1,x_1^2)=a.$$

This gives an exact answer key on a *curved* problem: a generative sampler
($x_1$ then $x_2\mid x_1$), exact moments, and the exact $x_1$-marginal all
follow with no approximation. The hand-derived gradient is
$\partial_{x_1}\log p = -2(x_1-a) + 4b\,x_1(x_2 - x_1^2)$,
$\partial_{x_2}\log p = -2b\,(x_2 - x_1^2)$; `experiments/validate_exact.py`
(Part C) checks HMC against these and shows the residual covariance error that a
single step size leaves on the high-curvature arms, the motivation for
mass-matrix adaptation and NUTS.

### 4.8 Diagonal mass-matrix adaptation

Sections 4.6–4.7 show unit-metric HMC losing to *geometry*. The cheapest partial
fix is the mass matrix $M$. Keep $K(p) = \tfrac12 p^\top M^{-1} p$; then Hamilton's
equations become $\dot x = M^{-1} p$, $\dot p = \nabla\log\tilde\pi(x)$, so the
leapfrog *drift* carries the metric and the *kicks* do not:

$$p_{1/2} = p_0 + \tfrac{\varepsilon}{2}\nabla\log\tilde\pi(x_0),\quad
x_1 = x_0 + \varepsilon\, M^{-1} p_{1/2},\quad
p_1 = p_{1/2} + \tfrac{\varepsilon}{2}\nabla\log\tilde\pi(x_1),$$

with momentum refreshed from $p \sim N(0, M)$ and acceptance from
$\Delta H = \Delta U + \tfrac12(p'^\top M^{-1} p' - p^\top M^{-1} p)$. A diagonal
rescaling is still a shear composition, so volume preservation and reversibility
(Sec. 4.3–4.4), hence exactness, are untouched: $M$ changes *efficiency only*,
never the stationary distribution. In code this is the single line
`x += eps * inv_mass * p`, with `inv_mass` the diagonal of $M^{-1}$.

**Why it is a preconditioner.** Take a separable quadratic
$U = \sum_i x_i^2/(2\sigma_i^2)$, so the curvature along axis $i$ is $1/\sigma_i^2$.
Leapfrog on a harmonic oscillator of frequency $\omega_i = \sqrt{(M^{-1})_{ii}/\sigma_i^2}$
is stable only for $\varepsilon\,\omega_i < 2$, so a *single* $\varepsilon$ must
respect the stiffest $\omega_i$ while the softest direction is then integrated far
below its stability limit and drifts slowly. Choosing $(M^{-1})_{ii} = \sigma_i^2$
makes every $\omega_i = 1$: all directions share one natural frequency, one step
size fits all, and the trajectory traverses each coordinate at its own scale. This
is exactly whitening: HMC with metric $M = \Sigma^{-1}$ on $x$ equals unit-metric
HMC on $\Sigma^{-1/2}x$. The diagonal version whitens the *marginals*; it cannot
rotate, so it leaves correlations (and the funnel/banana curvature of 4.6–4.7)
uncorrected; that is what a dense metric (Sec. 4.10, where "cannot rotate" is
made exact: the leftover conditioning is $\kappa(R)$, the correlation matrix's
own), or Riemannian HMC, is for.

**Estimating it.** We want $(M^{-1})_{ii} = \operatorname{Var}_\pi[x_i]$, which we
do not know a priori, so it is learned during warmup from the sample variances.
Two practical points, both mirroring Stan:

- *Memoryless expanding windows.* Warmup splits into an initial buffer (metric
  fixed at $I$ while the chain first reaches the typical set), a sequence of
  windows each ~2× the last, and a terminal buffer. Each window estimates a
  *fresh* diagonal from only its own draws (early, pre-convergence samples are
  discarded rather than averaged in), and the step-size dual averaging (Sec. 4.5)
  is **restarted** after each metric change, because a new metric is a new
  integrator whose optimal $\varepsilon$ differs. The terminal buffer re-tunes
  $\varepsilon$ to the frozen final metric.
- *Regularization.* A short window gives a noisy variance; we shrink it toward a
  unit metric, $\hat v \leftarrow \tfrac{n}{n+5}\hat v + \tfrac{5}{n+5}\cdot 10^{-3}$,
  so a degenerate window cannot emit a wild scale.

Adaptation stops at the end of warmup for the same reason the step size freezes:
a kernel that depends on the chain's own history is no longer $\pi$-invariant.

**Measured (`experiments/mass_matrix.py`).** On diagonal Gaussians
$N(0,\operatorname{diag}(1, r^2))$ the adapted metric recovers
$(M^{-1})_{22}\approx r^2$ and whitens every $r$ to the *same* isotropic problem
(a flat $\approx 30$ ESS per 1000 gradients independent of $r$), while unit-metric
HMC swings erratically ($\approx 3$–$34$) as its single step size resonates with
the wide direction. On non-centered eight schools the diagonal metric drives the
wide $\mu$ and the $\eta_j$ to near-independence ($\tau\to 1$, up to $15\times$ the
unit-metric ESS/grad on $\eta_1$), but $\log\tau$ gains only $\sim 2.4\times$: the
funnel is curvature the diagonal cannot touch, the honest limit that motivates
Days 17–18 (NUTS).

### 4.9 The No-U-Turn Sampler

Dual averaging (4.5) removes the step-size knob; the mass matrix (4.8) removes
one scale mismatch. What is left in fixed-length HMC is the **trajectory length**
$L$. Too small and the proposal barely moves; too large and the trajectory
U-turns and comes back toward the start, so the extra gradients buy nothing (and
on a near-Gaussian target a fixed $L$ can *resonate* with the oscillation period,
which is why `hmc()` jitters $L$). NUTS (Hoffman & Gelman 2014; the multinomial
formulation of Betancourt 2017 used here) removes the knob by growing each
trajectory until it starts to fold back on itself.

**Recursive doubling.** From the current $(x, p)$, repeatedly *double* the
trajectory: draw a random time direction $\in\{-1,+1\}$ and integrate a new
sub-trajectory of the same length as everything built so far, extending the
appropriate end. After $j$ doublings the tree holds up to $2^j$ states built with
$2^j-1$ leapfrog steps. The two endpoints of every *balanced* sub-tree are exact
leapfrog images of each other, and the direction is chosen independently of the
current state, so the transition is reversible; this is what lets the accept
step be subsumed into the weighting rather than written out (contrast 4.4).

**The no-U-turn criterion.** A balanced sub-tree spanning
$(x_-,p_-)\ldots(x_+,p_+)$ is *turning* once advancing either end would stop
increasing the distance between them, i.e. the span vector no longer projects
positively onto the velocity $M^{-1}p$ at that end:

$$(x_+ - x_-)^\top M^{-1} p_- < 0 \quad\text{or}\quad (x_+ - x_-)^\top M^{-1} p_+ < 0.$$

(The metric enters through the velocity, so the criterion is the natural one in
the same geometry the leapfrog uses; identity metric $\Rightarrow$ just $p$.)
The instant *any* sub-tree turns, doubling stops: the length adapts to local
geometry, long in flat directions, short in tight ones, with no user input.

**Multinomial (canonical) selection.** Every visited state $z=(x,p)$ carries
canonical weight $\exp(-H(z))=\exp(\log\tilde\pi(x) - K(p))$. The next sample is
drawn from the whole trajectory with probability proportional to that weight.
Because the trajectory is a slice of the joint $\propto e^{-H}$ whose $x$-marginal
is $\pi$, the draw leaves $\pi$ invariant: the accept/reject of HMC is replaced
by *weighting the states the trajectory already visited*. We realise the
multinomial progressively while building: within a balanced doubling the newer
half is taken with probability equal to its share $W_{\text{new}}/(W_{\text{old}}+W_{\text{new}})$
of the canonical weight; at the top level the new half is taken with Stan's
*biased* probability $\min(1, W_{\text{new}}/W_{\text{old}})$, which pushes the
sample outward along the trajectory for faster mixing while remaining a valid
transition (Betancourt 2017, App.).

**Termination on pathological geometry.** Two valves keep the recursion finite
where the criterion never fires. A **maximum tree depth** caps work per
iteration (Stan's default 10 $\Rightarrow \le 1023$ steps). A **divergence**
check marks any leaf whose energy error $\Delta H$ exceeds a threshold (or is
non-finite) as invalid (weight zero, expansion halted) because a large $\Delta H$
means the symplectic integrator has left the level set the exact flow would
preserve (4.2), the signal that $\varepsilon$ is too large for the local
curvature. Divergences are recorded per iteration, so their *positions* are a
diagnostic: on the centered funnel they pile into the neck (§ measured below).

**Cost accounting.** Each leaf is one leapfrog step. A leapfrog step needs the
gradient at both endpoints, but the second endpoint of one leaf is the first
endpoint of the next, so caching the gradient makes NUTS cost exactly *one*
gradient per leaf, the honest denominator for the ESS-per-gradient comparison.
Step size is still dual-averaged (4.5), here driving the mean per-leaf
acceptance statistic $\overline{\alpha}$ to the target.

**Simplifications vs Stan (stated, not hidden).** This is a faithful but minimal
NUTS. It uses (i) a *fixed* metric, diagonal or dense (4.10) but supplied by the
caller and not adapted in warmup, and no Riemannian metric, so the funnel's
varying curvature is untouched, exactly as in 4.8; (ii) the endpoint-momentum U-turn check on each balanced sub-tree, not the
finer generalized criterion Stan also applies to the leftmost/rightmost
sub-sub-trees; (iii) a single shared step size and depth cap across chains. The
consequence is honest and visible: on the **centered** funnel our NUTS still
diverges in the neck, but so does Stan's, because the neck is a property of the
*parameterization*, not the sampler. The fix is the non-centering of 4.6, after
which NUTS mixes cleanly. NUTS removes the length knob; it does not remove the
need to choose good coordinates.

**Measured (`experiments/nuts_benchmark.py`).** Per gradient, on the
non-centered funnel NUTS delivers $\approx 29$ ESS$(v)$ per 1000 gradients
against a hand-tuned fixed-$L$ HMC's $\approx 7$ and RWMH's $\approx 4$: the
length automation *buys* efficiency rather than costing it, because a fixed
$L=20$ overshoots the U-turn on the easy directions. On non-centered eight
schools NUTS gives the most ESS$(\tau)$ per gradient of the three. On the
centered funnel it logs $\sim 13\%$ divergent iterations clustered in the neck
and under-covers $v$ ($\mathrm{sd}\,2.7$ vs the true $3.0$); non-centering drops
that to zero divergences and $\mathrm{sd}\,3.0$.

### 4.10 The dense metric: what the diagonal cannot do, exactly

Sec. 4.8 gives the diagonal metric and names its limit (it "cannot rotate"), and
Sec. 4.9's measurements pay for that limit ($\log\tau$ gains $2.4\times$ where
$\eta_1$ gains $15\times$). This section makes the limit quantitative and sets up
the dense metric that lifts it.

**How much conditioning a diagonal metric can remove.** Take a Gaussian target
with covariance $\Sigma_\pi$, so $U(x) = \tfrac12 x^\top A x$ with
$A = \Sigma_\pi^{-1}$. By Exercise 4(b), HMC with metric $M$ is identity-metric
HMC on $y = M^{1/2}x$, whose potential has Hessian $M^{-1/2}AM^{-1/2}$, similar
to $M^{-1}A$, so the eigenvalues that set leapfrog's stability limit and its
slowest direction are those of $M^{-1}A$, and the relevant conditioning is
$\kappa(M^{-1}A)$.

Write $\Sigma_\pi = SRS$ with $S = \operatorname{diag}(\sigma_i)$ and $R$ the
correlation matrix. The diagonal metric of Sec. 4.8 is the one warmup estimates,
$M^{-1} = \operatorname{diag}(\Sigma_\pi) = S^2$. Then

$$M^{-1}A = S^2 \cdot S^{-1}R^{-1}S^{-1} = S\,R^{-1}S^{-1},$$

a similarity transform of $R^{-1}$. So, reading $\kappa$ off the *eigenvalues*
(the whitened Hessian $M^{-1/2}AM^{-1/2}$ is symmetric, and it is its eigenvalue
ratio that sets the step size; the unsymmetric product $M^{-1}A$ has the same
eigenvalues but *not* the same singular values, so `cond(M^-1 @ A)` is the wrong
number and is wrong by six orders of magnitude at a scale ratio of 3000):

$$\boxed{\ \kappa_{\text{diag}} = \kappa(R)\ }$$

**the diagonal metric removes exactly the scale disparity and exactly none of
the correlation.** What is left over is the conditioning of the correlation
matrix, which no diagonal choice can touch: $M^{1/2}$ diagonal is an axis-wise
rescaling and $R$ is invariant under it. In two dimensions $R$ has eigenvalues
$1\pm\rho$, so

$$\kappa_{\text{diag}} = \frac{1+|\rho|}{1-|\rho|},$$

$19$ at $\rho = 0.9$ and $199$ at $\rho = 0.99$, no matter how well the marginals
are scaled. The dense choice $M^{-1} = \Sigma_\pi$ gives $M^{-1}A = I$ and
$\kappa = 1$ exactly: one step size is optimal in every direction at once.

**The kinetic energy and the momentum draw.** Nothing in Sec. 4.4's proof cares
whether $M$ is diagonal, so the algorithm is unchanged in form:

$$K(p) = \tfrac12 p^\top M^{-1}p,\qquad
\dot x = M^{-1}p,\qquad p \sim N(0, M),$$

with acceptance still $\min(1, e^{-\Delta H})$: the drift map
$(x,p)\mapsto(x + \varepsilon M^{-1}p,\, p)$ has Jacobian
$\bigl(\begin{smallmatrix} I & \varepsilon M^{-1}\\ 0 & I\end{smallmatrix}\bigr)$,
determinant 1, for dense $M^{-1}$ exactly as for diagonal.

What *does* change is that the two places $M$ appears now want *different*
matrices. The drift and the kinetic energy want $M^{-1}$, which is the object
warmup estimates (a covariance, Sec. 4.8); the momentum draw wants a square root
of $M$, which is the inverse of what we have. Forming $M = \Sigma^{-1}$ to
factorize it would be both wasteful and needlessly ill-conditioned. Instead
factor the estimate once, $\Sigma \equiv M^{-1} = LL^\top$ (Cholesky, $L$ lower
triangular), and read all three operations off $L$:

| operation | in terms of $L$ | cost |
|---|---|---|
| drift velocity $M^{-1}p$ | $L(L^\top p)$, or one dense mat-vec | $O(d^2)$ |
| kinetic $\tfrac12 p^\top M^{-1}p$ | $\tfrac12\lVert L^\top p\rVert^2$ | $O(d^2)$ |
| momentum $p \sim N(0, M)$ | $p = L^{-\top}z$, $z\sim N(0,I)$ | $O(d^2)$ |

The momentum line is the one worth checking rather than believing:
$\operatorname{Cov}(L^{-\top}z) = L^{-\top}L^{-1} = (LL^\top)^{-1} = \Sigma^{-1}
= M$, as required, and it never forms $M$. Note the kinetic energy uses
$L^\top p$ while the draw uses $L^{-\top}z$: a *multiply* by the factor and a
*solve* against it, which is the usual pair and the usual place to put a sign or
a transpose in the wrong slot. (Both are checked against a direct
$\tfrac12 p^\top \Sigma p$ and against the empirical covariance of a large draw
in `tests/test_metric.py`.)

$L^{-1}$ is built once per metric estimate by forward substitution on the
identity: $O(d^3/3)$, against the $O(2d^3/3)$ a general solve would spend
re-factorizing a matrix already in triangular form (`gp-from-scratch` measured
that exact waste at $5\times$ on its inner loop; here it is once per warmup
window, so the point is tidiness, not speed). Per-iteration the dense metric
costs $O(d^2)$ where the diagonal costs $O(d)$, which is free next to a gradient
in the models here and is the reason Stan defaults to the diagonal at large $d$.

**What this does *not* fix.** A single dense $M$ is one global linear
reparameterization, so it can only whiten a target whose curvature is the same
everywhere. Neal's funnel's curvature *depends on position* (the neck is narrow
in $\eta$ exactly where $\log\tau$ is small), so no constant $M$ helps, and the
prediction is that the funnel measurements of Sec. 4.6 will be unmoved by this
change. That is Riemannian HMC's territory (a position-dependent $M(x)$, whose
Hamiltonian is no longer separable and needs an implicit integrator), which this
repo does not implement.

Implemented in `mcmc/metric.py` (the metric algebra and its three operations,
with the identity case reproducing the current samplers exactly) and wired into
`hmc.py`. Estimating $\Sigma$ from warmup windows is Sec. 4.11 below; `nuts.py`
still carries its own inline diagonal arithmetic and does not take a dense
metric yet.

### 4.11 Estimating the dense metric: the shrinkage, and the loss it is tuned for

Sec. 4.10 is about a metric we are *handed*: $M^{-1} = \Sigma_\pi$ gives
$\kappa = 1$, the best diagonal leaves $\kappa(R)$. Warmup is handed nothing. It
sees a window of $n$ draws and has to produce $\hat\Sigma$, and the gap between
$\Sigma_\pi$ and $\hat\Sigma$ is where a dense metric can give back everything
the algebra won.

**Why the diagonal recipe does not generalize.** Sec. 4.8 estimates $d$
variances from a window of $n$ pooled draws and shrinks them toward a unit
metric with weight $5/(n+5)$, under a percent for any window the schedule
closes, so that "regularization" is a guard against a degenerate window, not a
correction. The dense case estimates $d(d+1)/2$ numbers from the *same* window.
The sample covariance of $n$ centered draws has rank at most $n-1$, so for
$n \le d$ it is singular; and even at $n$ a few multiples of $d$ its extreme
eigenvalues are biased outward (Marchenko–Pastur: at $n/d = 4$ the sample
spectrum of a *white* population already spans $[0.25, 2.25]$, a spread of $9$
where the truth is $1$).

Singular is worse than it sounds, because it does not reliably announce itself.
The Cholesky in `DenseMetric` sees a zero eigenvalue plus roundoff, and the sign
of that roundoff decides what happens. In the case pinned down in
`tests/test_adapt.py` ($n = d = 12$) the smallest eigenvalue lands at
$+2\times10^{-16}$, the factorization succeeds, and the sampler runs with a
metric of condition number $2\times10^{16}$. One draw fewer and the same
eigenvalue is negative and it raises. The positive-definiteness check is a
backstop, not a defense: the reason to regularize is that the unregularized
failure is sometimes *silent*.

**Ledoit–Wolf shrinkage.** Shrink $S$ toward the sphere. Work in the
dimension-normalized inner product $\langle A,B\rangle = \operatorname{tr}(AB^\top)/d$,
with $\lVert A\rVert^2 = \langle A,A\rangle$, and consider

$$\hat\Sigma_\alpha = \alpha\,\mu I + (1-\alpha)\,S, \qquad \mu = \langle \Sigma, I\rangle
= \tfrac{1}{d}\operatorname{tr}\Sigma .$$

$\hat\Sigma_\alpha - \Sigma = \alpha(\mu I - \Sigma) + (1-\alpha)(S - \Sigma)$, and
$\mathbb{E}[S] = \Sigma$ makes the cross term vanish in expectation, so

$$\mathbb{E}\lVert\hat\Sigma_\alpha - \Sigma\rVert^2
= \alpha^2\underbrace{\lVert\mu I - \Sigma\rVert^2}_{\textstyle a^2}
+ (1-\alpha)^2\underbrace{\mathbb{E}\lVert S - \Sigma\rVert^2}_{\textstyle b^2}.$$

A quadratic in $\alpha$: differentiate, set to zero,

$$\boxed{\ \alpha^\star = \frac{b^2}{a^2+b^2} = \frac{b^2}{\delta^2},\qquad
\delta^2 \equiv \mathbb{E}\lVert S - \mu I\rVert^2 = a^2 + b^2\ }$$

(the last identity is the same cross-term cancellation applied to
$S - \mu I = (S-\Sigma) + (\Sigma - \mu I)$), with minimum value
$a^2b^2/\delta^2$, strictly below $b^2$, the sample covariance's own error,
whenever $a^2$ is finite. **Shrinking always helps in this loss**; how much
depends on how spherical $\Sigma$ already is.

None of $\mu, a^2, b^2$ is known, so estimate all three from the window
(Ledoit & Wolf 2004): $m = \langle S, I\rangle$,
$d^2 = \lVert S - mI\rVert^2$,
$\bar b^2 = \frac{1}{n^2}\sum_k \lVert x_kx_k^\top - S\rVert^2$,
$b^2 = \min(\bar b^2, d^2)$, and $\hat\alpha = b^2/d^2$. The cap matters:
$\bar b^2 > d^2$ is a small-sample artifact and without it $\hat\alpha$ could
exceed $1$ and push the estimate out of the PSD cone. The fourth-moment term is
computed from

$$\sum_k \lVert x_kx_k^\top - S\rVert_F^2 = \sum_k \lVert x_k\rVert^4 - n\lVert S\rVert_F^2,$$

which follows by expanding the square and using $\sum_k x_kx_k^\top = nS$ with
$\operatorname{tr}(SS) = \lVert S\rVert_F^2$: one pass, no $(d,d)$ temporary
per draw.

**The loss a sampler pays is not that loss.** $\alpha^\star$ minimizes expected
squared Frobenius error. HMC does not care about squared error; by Sec. 4.10 it
cares about $\kappa(\hat\Sigma\,\Sigma_\pi^{-1})$, the whitened Hessian's
eigenvalue *ratio*. These are different objectives and they rank the estimators
differently, not subtly, but by fourteen orders of magnitude at $n = d$.
Measured on an AR(1) Gaussian, $\rho = 0.95$, $d = 10$
(`experiments/dense_metric_estimation.py`, 40 windows, Frobenius error the
mean and $\kappa$ the median;
$\kappa(R) = 324$ is the best any diagonal can do, $\kappa = 1$ the exact dense):

| $n/d$ | | sample $S$ | Stan ridge | Ledoit–Wolf |
|---|---|---|---|---|
| 0.5 | rel. Frobenius err | **0.56** | 0.63 | 0.71 |
|     | $\kappa$ | $\infty$ | $1.1\times10^3$ | **35** |
| 1 | rel. Frobenius err | **0.43** | 0.48 | 0.54 |
|   | $\kappa$ | $5\times10^{15}$ | 359 | **18** |
| 2 | rel. Frobenius err | **0.31** | 0.37 | 0.42 |
|   | $\kappa$ | 19.7 | 19.1 | **9.8** |
| 20 | rel. Frobenius err | **0.101** | 0.105 | 0.109 |
|    | $\kappa$ | 2.18 | 2.18 | **2.16** |

**The raw sample covariance is the best of the three in Frobenius error at
every window size up to $n/d = 20$ and the worst by any distance as a
metric.** At $n \le d$ it is a matrix with zero eigenvalues; truncating the small directions to zero is a
*good* way to be close in squared error and a catastrophic way to build a
metric, since $\kappa$ divides by the smallest eigenvalue. This is the reason
the two columns exist in the table separately, and it is worth stating as a
rule: an estimator chosen for a sum-of-squares loss is under no obligation to
be good in a ratio-of-eigenvalues loss.

At $n/d \gtrsim 20$ all three agree in $\kappa$ to within 2%, which is why
`dense_shrinkage="stan"` is the default (it is the choice that does not change
a well-sampled window), and Ledoit–Wolf is what to reach for when the window is
short relative to $d$, where it is better by a factor of $20$ and up at
$n \le d$ (and $2\times$ at $n/d = 2$).

**Estimation cost against algebraic gain.** Fix the window at $400$ draws and
grow $d$. The dense metric's achieved $\kappa$ degrades ($1.28$ at $d = 2$ to
$7.2$ at $d = 128$, where $n/d = 3.1$), but $\kappa(R)$ grows faster, from $39$
to $1337$, so the *gain* over the best possible diagonal rises to $\approx 276$
at $d = 32$ and is still $186$ at $d = 128$. On this family the crossover is
not reached in that range: a fixed warmup budget degrades the dense estimate
more slowly than correlation degrades the diagonal. The reason to prefer a
diagonal metric at large $d$ is the $O(d^2)$ per-step cost and the $O(d^2)$
storage, not the estimate falling apart.

**A trap in the end-to-end measurement.** Comparing metrics at a *shared*
trajectory length $L$ understates the dense metric by an order of magnitude,
and the mechanism is Sec. 4.8's own. The optimal $L$ tracks the slowest
direction's period, which scales like $\sqrt{\kappa}$; whitening collapses
every period to one, so a whitened chain decorrelates in a couple of steps and
a shared $L$ charges it for gradients it does not need. Same target as above,
ESS per $1000$ gradients, warmup charged, each metric swept over
$L \in \{1,2,5,10,25,50\}$:

| metric | achieved $\kappa$ | best $L$ | ESS/kgrad at best $L$ | at $L = 25$ |
|---|---|---|---|---|
| identity | 324 | 25 | 16.8 | 16.8 |
| diagonal | 322 | 25 | 15.5 | 15.5 |
| dense (Stan ridge) | 1.35 | 2 | **165.0** | 18.5 |
| dense (Ledoit–Wolf) | 1.37 | 2 | 162.9 | 18.3 |

$9.9\times$ over the identity metric when each gets the $L$ it wants; $1.1\times$
at a shared $L = 25$. The $L$ ratio predicted by $\sqrt{\kappa}$ is
$\sqrt{324/1.35} \approx 15$; the measured one is $25/2 = 12.5$, close
enough on a grid this coarse to say the mechanism is the one named.

The diagonal metric coming in *below* the identity is not noise about zero: the
target's marginals are all unit variance, so there is no scale disparity for a
diagonal to remove, and what is left is warmup spent estimating a metric that
does nothing. That is Sec. 4.10's claim in its least flattering form: a
diagonal metric removes exactly the scale disparity and exactly none of the
correlation, and when there is no scale disparity it removes nothing.

What remains is to spend this on the posterior that motivated it: eight
schools, where Sec. 4.9 measured $14.8\times$ on $\eta_1$ against $2.4\times$
on $\log\tau$ with a diagonal metric, and where the open question is whether
$\kappa(R)$ was the binding constraint.

### 4.12 The funnel: where the dense metric fails too, and why in closed form

Sec. 4.11 ends by pointing at eight schools, and
`experiments/eight_schools_metric.py` answers there: the dense metric buys
$1.06\times$ on the binding coordinate, because the residual is
position-dependent curvature and not a rotation. That is a *measured* null on
one posterior. Neal's funnel turns the same null into an identity, because
every quantity in the argument is available in closed form.

**The rotation available is exactly zero.** From the generative form
$v \sim N(0, \sigma_v^2)$, $x_i \mid v \sim N(0, e^v)$, the tower rule gives

$$\operatorname{Cov}(v, x_i) = E\!\left[v\, E[x_i \mid v]\right] = 0, \qquad
\operatorname{Cov}(x_i, x_j) = E\!\left[E[x_i \mid v]\, E[x_j \mid v]\right] = 0
\ \ (i \neq j),$$

$$\Sigma = \operatorname{diag}\!\left(\sigma_v^2,\ e^{\sigma_v^2/2},\ \dots,\
e^{\sigma_v^2/2}\right), \qquad R = I.$$

Sec. 4.10's closed form then applies with nothing left to estimate: the best
possible diagonal metric leaves $\kappa(R) = 1$, which is what the exact dense
metric leaves. The dense metric's algebraic headroom over the diagonal is
$1.00$, exactly, by the symmetry of the target rather than by a small number
coming back from a reference run. On eight schools that headroom was $1.42$ and
had to be measured; here it is a theorem.

**A single warmup estimate cannot even find that diagonal.**
$\operatorname{Var}(x_i^2) = 3e^{2\sigma_v^2} - e^{\sigma_v^2}$, which is
$e^{18} \approx 6.6\times 10^7$ at $\sigma_v = 3$: the second moment of $x_i$
is carried by the rare draws with large $e^v$, so a warmup window's sample
variance is set by its single largest draw. Measured over 40 independent
$1000$-draw windows, the estimates spread $10$–$54\times$ and their median is
$56$–$58$ against a true $e^{4.5} = 90.0$ (`tests/test_targets.py`). So the
estimated dense metric here is a diagonal it gets wrong by a factor, plus
off-diagonal entries that are pure noise around an exact zero, noise that can
only rotate a target with nothing to rotate.

**The curvature, and where it is not.** Differentiating the gradient once more,
with $s = \sum_i x_i^2$ and $A = -H$ the local precision,

$$A(v, x) = \begin{pmatrix} \sigma_v^{-2} + \tfrac12 e^{-v} s & -e^{-v} x^\top \\
-e^{-v} x & e^{-v} I \end{pmatrix}.$$

Its Schur complement on the $x$ block is
$\sigma_v^{-2} + \tfrac12 e^{-v}s - e^{-v}s = \sigma_v^{-2} - \tfrac12 e^{-v}s$,
so $A \succ 0$ iff $e^{-v}s < 2/\sigma_v^2$. At a draw from the funnel
$x_i = e^{v/2} z_i$ with $z \sim N(0, I)$, so $e^{-v}s$ is *exactly*
$\chi^2_{d-1}$, mean $d-1 = 9$, required to fall below $2/\sigma_v^2 = 0.22$.
The funnel is not log-concave anywhere a sampler goes: 0 of 20 000 draws, where
eight schools had 2%. Sylvester's law of inertia makes this metric-free (a
congruence $L^\top A L$ by a nonsingular $L$ preserves signs), so no positive
definite mass matrix changes it at all, which is why the experiment reports the
fraction once rather than per metric, and why $\kappa$ has to be read off
$|\lambda|$ here (`mcmc/adapt.py`).

**Why no global metric helps, exactly.** The funnel has a scaling symmetry:
under $T_c(v, x) = (v + c,\ e^{c/2} x)$ the combination $e^{-v}s$ is invariant
and each block of $A$ picks up a fixed power of $e^{c/2}$,

$$A(T_c z) = D_c\, A(z)\, D_c, \qquad
D_c = \operatorname{diag}\!\left(1, e^{-c/2}, \dots, e^{-c/2}\right).$$

A congruence by a constant diagonal is precisely what a global metric does:
whitening by $M^{-1} = \Sigma_M$ replaces $A$ with $\Sigma_M^{1/2} A
\Sigma_M^{1/2}$. So *using metric $\Sigma_M$ at $T_c z$ is the same problem as
using metric $D_c \Sigma_M D_c$ at $z$*. Sliding along the funnel's spine and
rescaling the metric are the same operation, and the two cancel only for one
$c$. Concretely, the $x$-block scale a metric would have to carry to whiten $A$
at height $v$ is $e^{v}$; over the central 99% of the $v$-marginal,
$v \in \pm 2.576\,\sigma_v = \pm 7.73$, that is a range of $e^{15.5} \approx
5\times 10^6$. A global metric multiplies every one of those requirements by
the same constant, so it can slide the range but never shrink it. The dense
metric has one more degree of freedom than the diagonal (a rotation), and the
target's off-diagonals are exactly zero, so it has nothing to spend it on.

The same statement in the integrator. Leapfrog on a direction of whitened
curvature $\lambda$ is stable iff $\varepsilon\sqrt{\lambda} < 2$
(Sec. 4.3), so write
$\varepsilon_{\max}(z; \Sigma_M) = 2/\sqrt{\lambda_{\max}
(\Sigma_M^{1/2} A(z) \Sigma_M^{1/2})}$ for the largest step the metric admits
at $z$. The congruence above transfers exactly:

$$\varepsilon_{\max}(T_c z;\ \Sigma_M)
= \varepsilon_{\max}(z;\ D_c \Sigma_M D_c) \qquad \text{for every }
\Sigma_M \text{ and every } c,$$

which is asserted to machine precision in `tests/test_targets.py`. Every metric
faces the same one-parameter family of problems; they differ only in where
along it they sit.

In the neck, where the $x$ block binds, that family has an explicit form:
$\lambda_{\max} \approx e^{-v}\lambda_{\max}(\Sigma_{xx})$ gives
$\varepsilon_{\max}(v) \approx 2e^{v/2}/\sqrt{\lambda_{\max}(\Sigma_{xx})}$,
so the *ratio* between two heights is $e^{(v_2-v_1)/2}$ and the metric sets only
the constant in front. Measured against three metrics (identity, the exact
$\Sigma$, a random dense one) that law holds to 3% down to $v = -5$ and to
0.3% below $v = -7$.

It fails in the *mouth*, and the reason is worth stating rather than hiding:
as $v$ grows the $x$ directions flatten and the binding constraint passes to
$v$ itself, whose curvature $\sigma_v^{-2} + \tfrac12 e^{-v}s$ is invariant
along the orbit, so $\varepsilon_{\max}$ saturates instead of growing without
bound. That rescues nothing. It says the mouth was never the hard end; the
$e^{v/2}$ collapse in the neck is the whole problem, and no choice of
$\Sigma_M$ shifts it, because shifting $\Sigma_M$ is the same as moving along
the orbit.

**What does work, and it is not a metric.** Two fixes exist and they are the
same fix. The non-centered parameterization $x_i = e^{v/2} z_i$ (Sec. 4.6)
makes the target exactly $N(0, \operatorname{diag}(\sigma_v^2, 1, \dots, 1))$,
where the identity metric is optimal, and `experiments/funnel.py` measures it
mixing essentially perfectly. Riemannian HMC (Girolami and Calderhead, 2011)
does it without needing the change of variables to be found by hand: it carries
a position-dependent $M(z)$, typically built from $A(z)$ itself, so the
whitening is redone at every point and the $e^{v}$ span is absorbed by
construction. The price is a non-separable Hamiltonian, hence an implicit
generalized leapfrog with fixed-point iterations at each step, and a metric
that must be positive definite where $A$ is not; SoftAbs exists for exactly
the indefiniteness measured above. Sec. 4.13 derives both, and
`experiments/funnel_rmhmc.py` runs them.

### 4.13 Riemannian HMC: a metric at every point

**The Hamiltonian needs a determinant.** Draw $p \mid z \sim N(0, G(z))$. Its
normalizer now depends on $z$, so the joint $\pi(z)\,N(p; 0, G(z))$ is
$e^{-H}$ up to a constant with

$$H(z, p) = -\log\pi(z) + \tfrac12\log|G(z)| + \tfrac12 p^\top G(z)^{-1} p .$$

Dropping the determinant would leave the $z$-marginal at
$\pi(z)\,|G(z)|^{1/2}$: a sampler that runs and targets the wrong law.

**The integrator.** $\partial H/\partial p = G(z)^{-1}p$ depends on $z$ and
$\partial H/\partial z$ depends on $p$, so the shears of Sec. 4.3 are not
available. The generalized leapfrog composes two adjoint symplectic Euler steps,

$$p_{1/2} = p - \tfrac\varepsilon2 \partial_z H(z, p_{1/2}), \quad
z' = z + \tfrac\varepsilon2\left[G(z)^{-1} + G(z')^{-1}\right]p_{1/2}, \quad
p' = p_{1/2} - \tfrac\varepsilon2 \partial_z H(z', p_{1/2}),$$

which is symplectic, symmetric and second order. With $G$ constant it is the
ordinary leapfrog. The first two stages are implicit and are solved by
fixed-point iteration, so these properties hold for the *solution*, not for a
failed solve. Let $F$ be the computed trajectory followed by a momentum flip.
The argument of Sec. 4.4 needs $F(F(z,p)) = (z,p)$. The code tests that and
rejects when it fails. If $w' = F(w)$ passes, then $F(w') = w$ and
$F(F(w')) = w'$, so $w'$ passes too: the test is symmetric, and rejecting on it
keeps detailed balance (up to the test's tolerance).

**SoftAbs.** With $A = -\nabla^2\log\pi = Q\Lambda Q^\top$ set
$G = Q f(\Lambda) Q^\top$, $f(\lambda) = \lambda\coth(\alpha\lambda) \ge
\max(|\lambda|, 1/\alpha)$. The derivative of a matrix function
(Daleckii-Krein) is

$$\partial_k G = Q\left[J \circ (Q^\top \partial_k A\, Q)\right]Q^\top, \qquad
J_{ij} = \frac{f(\lambda_i) - f(\lambda_j)}{\lambda_i - \lambda_j},\quad
J_{ii} = f'(\lambda_i) .$$

Put $w = f(\Lambda)^{-1}Q^\top p$. Then
$\partial_k\left[\tfrac12\log|G| + \tfrac12 p^\top G^{-1}p\right]
= \operatorname{tr}(M\,\partial_k A)$ with

$$M = Q\left[\tfrac12\operatorname{diag}(f'/f) - \tfrac12\,(ww^\top)\circ J\right]Q^\top,$$

the same $M$ for every $k$. So a target owes the metric one contraction of its
third derivatives, not the whole $d \times d \times d$ array.

**Drawing $p$.** Any root of $G$ gives $p \sim N(0, G)$, but
$Qf(\Lambda)^{1/2}\xi$ depends on the signs of $Q$'s columns, and on the basis
chosen inside a repeated eigenvalue, where linear algebra libraries differ. The code
uses the symmetric root $Qf(\Lambda)^{1/2}Q^\top\xi$, which is unique, so a seed
means the same draw on every machine up to rounding.

**Where sharp SoftAbs breaks.** At $\alpha = 10^6$, $G$ is $|A|$ to rounding, and
where an eigenvalue of $A$ crosses zero $G^{-1}$ reaches $10^6$ and the force
jumps. On the funnel that surface is $e^{-v}s = 2/\sigma_v^2$ (Sec. 4.12). Started
inside it at $\varepsilon = 0.2$, 0 of 4000 trajectories converged. Its interior has
probability $P(\chi^2_9 < 2/9) = 8.9\times10^{-7}$, so a stationary chain never
sees it, and any chain started near the origin starts there.

**The funnel's own metric.** Averaging $A$ over $x \mid v$ removes the
off-diagonal and sends $e^{-v}s$ to $d - 1$:

$$G(v) = E[A \mid v] = \operatorname{diag}\left(\sigma_v^{-2} + \tfrac{d-1}{2},\
e^{-v}, \dots, e^{-v}\right) \succ 0 .$$

Then $\tfrac12\log|G| = \text{const} - \tfrac{d-1}{2}v$ cancels the
$\tfrac{d-1}{2}v$ in $-\log\pi$, and with $G_{vv}$ the constant first entry,

$$H = \frac{v^2}{2\sigma_v^2} + \tfrac12 e^{-v}\lVert x\rVert^2
+ \frac{p_v^2}{2G_{vv}} + \tfrac12 e^{v}\lVert p_x\rVert^2 + \text{const}.$$

Under $T_c(v, x) = (v + c, e^{c/2}x)$ with $p_x \to e^{-c/2}p_x$, every term but
the first is invariant. The integrator inherits the symmetry, so the neck is no
harder than the mouth except through $v^2/2\sigma_v^2$.

**The Fisher metric.** A posterior offers a different average: over the data. If
$y_j \mid z \sim N(m_j(z), \sigma_j^2)$ and $B$ is the Jacobian $\partial m/\partial z$,
then every term of $-\nabla^2\log\pi$ containing $\nabla^2 m_j$ is multiplied by the
residual $y_j - m_j$, which has mean zero given $z$. So

$$G(z) = E_y[-\nabla^2\log\pi \mid z]
= B^\top \operatorname{diag}(\sigma_j^{-2})\, B - \nabla^2\log\pi_0(z),$$

positive definite when $\log\pi_0$ is concave and constrains every direction $B$
does not. For eight schools (Sec. 5.2, non-centered) $m_j = \mu + e^t\eta_j$, row
$j$ of $B$ is $(1, e^t\eta_j, e^t \mathbf{e}_j^\top)$, and the prior term is
$\operatorname{diag}(0, 4be^{-2t}, 1, \dots, 1)$. With $u = G^{-1}p$ the force
is again one contraction,

$$\partial_k\left[\tfrac12\log|G| + \tfrac12 p^\top G^{-1}p\right]
= \operatorname{tr}\left(\tfrac12\left[G^{-1} - uu^\top\right]\partial_k G\right).$$

A metric like this can even out the local conditioning and still not pay: README
§17 measures that on this posterior.

## 5. The models

### 5.1 Conjugate Bayesian linear regression

$y = X\beta + \epsilon$, $\epsilon \sim N(0, \sigma^2 I)$, prior
$\beta \sim N(0, \tau^2 I)$. The log posterior is quadratic in $\beta$;
completing the square:

$$\Sigma_n = \Big(\tfrac{X^\top X}{\sigma^2} + \tfrac{I}{\tau^2}\Big)^{-1}, \qquad
\mu_n = \Sigma_n \tfrac{X^\top y}{\sigma^2}, \qquad
\beta \mid y \sim N(\mu_n, \Sigma_n).$$

Samplers receive only $\log\tilde\pi(\beta) = -\tfrac{\lVert y - X\beta\rVert^2}{2\sigma^2} - \tfrac{\lVert\beta\rVert^2}{2\tau^2}$
and its gradient $\tfrac{X^\top(y - X\beta)}{\sigma^2} - \tfrac{\beta}{\tau^2}$;
the closed form is the answer key.

### 5.2 Eight schools: conjugate conditionals (centered)

Model: $y_j \mid \theta_j \sim N(\theta_j, \sigma_j^2)$ ($\sigma_j$ known),
$\theta_j \mid \mu, \tau^2 \sim N(\mu, \tau^2)$, $p(\mu) \propto 1$,
$\tau^2 \sim \text{InvGamma}(a, b)$.

- $\theta_j$: two Gaussian likelihood terms in $\theta_j$; precision-weighted
  combination gives
  $\theta_j \mid \cdot \sim N\!\Big(\tfrac{y_j/\sigma_j^2 + \mu/\tau^2}{1/\sigma_j^2 + 1/\tau^2},\; \tfrac{1}{1/\sigma_j^2 + 1/\tau^2}\Big)$,
  the same "shrink toward $\mu$ by noise-to-signal" form as classical
  James–Stein estimators.
- $\mu$: flat prior, $J$ Gaussian terms
  $\Rightarrow \mu \mid \cdot \sim N(\bar\theta,\, \tau^2/J)$.
- $\tau^2$: with the InvGamma$(a,b)$ prior,
  $$p(\tau^2 \mid \cdot) \propto (\tau^2)^{-J/2} e^{-\sum_j(\theta_j - \mu)^2 / (2\tau^2)}
  \cdot (\tau^2)^{-(a+1)} e^{-b/\tau^2}
  = \text{InvGamma}\Big(a + \tfrac{J}{2},\; b + \tfrac12\textstyle\sum_j (\theta_j - \mu)^2\Big).$$

### 5.3 Eight schools: non-centered log posterior and gradient (for HMC)

Variables $z = (\mu, t, \eta)$ with $t = \log\tau$, $\theta_j = \mu + e^t \eta_j$.
Transforming the InvGamma prior to $t$: with $u = \tau^2 = e^{2t}$,
$|du/dt| = 2e^{2t}$, so
$\log p(t) = -2at - b e^{-2t} + \text{const}$ (the $+2t$ from the Jacobian
cancels part of the $-(a+1)\cdot 2t$). With $r_j = y_j - \mu - e^t\eta_j$:

$$\mathcal{L}(z) = -\sum_j \frac{r_j^2}{2\sigma_j^2} - \sum_j \frac{\eta_j^2}{2} - 2at - be^{-2t},$$

$$\frac{\partial\mathcal{L}}{\partial\mu} = \sum_j \frac{r_j}{\sigma_j^2}, \qquad
\frac{\partial\mathcal{L}}{\partial t} = e^t \sum_j \frac{r_j}{\sigma_j^2}\eta_j - 2a + 2be^{-2t}, \qquad
\frac{\partial\mathcal{L}}{\partial \eta_j} = \frac{r_j}{\sigma_j^2} e^t - \eta_j.$$

(Each term checked against central finite differences in
`tests/test_models.py`; the $t$-derivative is where a dropped Jacobian shows
up as a systematic bias in $\tau$, which the Gibbs/HMC agreement test would
catch.)

## 6. Diagnostics

### 6.1 Autocorrelation and effective sample size

For a stationary chain with variance $\sigma^2$ and autocorrelations $\rho_k$:

$$\operatorname{Var}(\bar x_N) = \frac{\sigma^2}{N}\Big[1 + 2\sum_{k=1}^{N-1}\big(1 - \tfrac{k}{N}\big)\rho_k\Big]
\;\xrightarrow{N\to\infty}\; \frac{\sigma^2}{N}\,\tau, \qquad
\tau = 1 + 2\sum_{k=1}^{\infty}\rho_k.$$

$\tau$ is the *integrated autocorrelation time*: $N$ correlated draws carry
the information of $N/\tau$ independent ones, so
$\text{ESS} = mN/\tau$ for $m$ chains.

Estimating $\tau$ naively by summing all empirical $\rho_k$ fails (the noise
in the tail has variance that doesn't vanish; the sum random-walks). We use
**Geyer's (1992) initial monotone positive sequence**: for a reversible
chain the pair sums $\Gamma_m = \rho_{2m} + \rho_{2m+1}$ are provably
positive and non-increasing, so we sum $\hat\Gamma_m$ only while positive,
after enforcing monotonicity, an adaptive truncation with no tuning
parameter. The estimator is itself validated against the AR(1) closed form
$\tau = (1+\rho)/(1-\rho)$ in `tests/test_diagnostics.py`.

Autocovariances are computed by FFT (Wiener–Khinchin: the autocovariance is
the inverse transform of the periodogram), zero-padded to $\ge 2n$ to undo
circular wraparound, $O(n\log n)$.

### 6.2 Split-$\hat R$

Run $m$ chains from overdispersed starts, split each in half ($2m$ chains of
length $n$), and compare two variance estimates: the within-chain mean $W$
(too *small* before convergence: no chain has covered $\pi$ yet) and

$$\widehat{\text{var}}^{+} = \frac{n-1}{n}W + \frac{B}{n}, \qquad
B = n \cdot \operatorname{Var}(\text{chain means}),$$

which overestimates under overdispersed initialization.
$\hat R = \sqrt{\widehat{\text{var}}^{+}/W} \to 1$ from above as the chains
forget their starts; we flag $\hat R > 1.01$. Splitting catches the failure
mode where every chain drifts identically (between-chain agreement but
within-chain nonstationarity). $\hat R \approx 1$ is necessary, never
sufficient: the funnel RWMH run reaches $\hat R = 1.04$ while missing the
neck entirely, which is why the exact marginal check matters.

### 6.3 Thinning wastes information

Folklore says: the draws are autocorrelated, so keep every $k$-th and discard
the rest. For *accuracy* this is always a loss. Correlated draws are worth
less than independent ones (that is exactly what $\tau$ measures), but they
are not worth *nothing*, and thinning throws away the value they had.

For AR(1) the cost is exact. With $\rho_j = \rho^j$, $\rho \in [0,1)$, Sec. 6.1
gives $\tau = (1+\rho)/(1-\rho)$ and

$$\operatorname{Var}(\bar x_N) = \frac{\sigma^2}{N}\cdot\frac{1+\rho}{1-\rho}.$$

Now thin by $k$. A Markov chain observed every $k$ steps is still a Markov
chain, and the kept draws are themselves AR(1) with lag-1 correlation
$\rho^k$, of which there are only $N/k$. So

$$\operatorname{Var}(\bar x_{N/k}) = \frac{\sigma^2 k}{N}\cdot\frac{1+\rho^k}{1-\rho^k},
\qquad
R(\rho,k) \;\equiv\; \frac{\operatorname{Var}(\text{thinned mean})}{\operatorname{Var}(\text{full mean})}
\;=\; k\,\frac{(1+\rho^k)(1-\rho)}{(1-\rho^k)(1+\rho)}.$$

**Claim: $R \ge 1$ for every $k \ge 1$, with equality only at $k = 1$.**
Write $\rho = e^{-\lambda}$, $\lambda > 0$. Then
$\frac{1+\rho^k}{1-\rho^k} = \coth(\lambda k/2)$, so

$$R(k) = \frac{k \coth(\lambda k / 2)}{\coth(\lambda / 2)}.$$

It suffices that $u \mapsto u\coth(\lambda u/2)$ is increasing on $u>0$.
Substituting $v = \lambda u/2$, this is $v \mapsto v \coth v$ up to a positive
constant, and

$$\frac{d}{dv}\big(v \coth v\big) = \frac{\sinh v\cosh v - v}{\sinh^2 v}
= \frac{\tfrac12\sinh(2v) - v}{\sinh^2 v} > 0,$$

since $\sinh(2v) > 2v$ for all $v > 0$. Hence $R(k) \ge R(1) = 1$. $\square$

Two limits organize the picture:

| regime | $R$ | reading |
|---|---|---|
| $\rho = 0$ (independent draws) | $R = k$ exactly | pure waste: discard $k-1$ of every $k$ good samples, inflate the variance by exactly $k$ |
| $\rho \to 1$ (very sticky chain) | $R \to 1$ | nearly free: the discarded draws *were* near-duplicates. Still not an improvement. |

So the cost of thinning is **largest exactly where it is least often
proposed** (a fast-mixing chain) and smallest where the chain is so sticky the
draws really were redundant. There is no regime in which it improves accuracy.

Measured (`experiments/thinning.py`, `diagnostics.thinning_variance_ratio`).
Part 1 brute-forces $\operatorname{Var}(\bar x)$ over 4000 independent AR(1)
chains at $\rho = 0.9$ ($\tau = 19$):

| $k$ | draws kept | ESS | $R$ predicted | $R$ measured |
|---|---|---|---|---|
| 1 | 2000 | 440,142 | 1.000 | 1.000 |
| 5 | 400 | 431,103 | 1.022 | 1.025 |
| 10 | 200 | 406,599 | 1.090 | 1.101 |
| 20 | 100 | 328,111 | 1.344 | 1.386 |

Part 2 asks whether the formula survives contact with a *real* sampler. It
should not obviously: a Metropolis chain repeats its state on rejection, so its
autocorrelation is not a clean geometric $\rho^j$ and it is not AR(1). Running
RWMH on the correlated Gaussian (accept 0.485, $\tau = 47.2$, measured lag-1
$\hat\rho = 0.944$) and feeding that $\hat\rho$ to the AR(1) formula:

| $k$ | ESS | $R$ measured | $R$ predicted |
|---|---|---|---|
| 1 | 16,954 | 1.000 | 1.000 |
| 5 | 16,841 | 1.007 | 1.007 |
| 10 | 16,541 | 1.025 | 1.027 |
| 20 | 15,587 | 1.088 | 1.108 |

within a couple of percent throughout. Note the honest magnitude: at
$\rho \approx 0.94$, thinning by 5 costs under 1%. The point is not that
thinning is catastrophic on a sticky chain; it is that the cost is *never
negative*, and it becomes large precisely when the chain mixes well.

**When thinning is legitimate**: when the binding constraint is cost rather
than accuracy: RAM or disk for a long high-dimensional run, or an expensive
per-draw post-processing step (each retained draw seeding a downstream
simulation). Then $R$ is the exchange rate, and you are knowingly buying a
cheaper pipeline with a quantified amount of precision. What is not defensible
is thinning in the belief that it makes the answer better.

### 6.4 Rank-normalized split-$\hat R$

The split-$\hat R$ of Sec. 6.2 is a ratio of variances, and a variance is only a
meaningful summary when the target *has* one. Consider a heavy-tailed posterior:
a Cauchy is the sharp case, with no finite mean or variance at all. The
within-chain estimate

$$W = \frac1{2m}\sum_{\text{halves}} \frac1{n-1}\sum_t (x_{ct}-\bar x_c)^2$$

is then dominated by whichever half happened to catch the largest excursion; it
is enormous and has huge sampling noise. A genuine between-chain location
disagreement $B$ that would set off the alarm on a light-tailed target is, on the
Cauchy, tiny next to that noise, so $\widehat{\text{var}}^+ / W \to 1$ and
$\hat R$ reads a falsely reassuring $\approx 1.00$ on chains that have not mixed.
This is not a rare corner: heavy tails are exactly where a sampler struggles, so
it is precisely when the chains have *not* converged that the variance-based
statistic is least able to say so.

**The fix (Vehtari et al. 2021): work with ranks, which are finite regardless of
the tails.** Pool all $mn$ draws, replace each by its rank $r$ (ties share their
average rank; a Metropolis chain repeats its state on every rejection, so ties
are common and must not bias the transform), and map ranks to normal scores by
the **Blom (1958) rankit transform**

$$z = \Phi^{-1}\!\Big(\frac{r - 3/8}{mn - 1/4}\Big).$$

The offsets $3/8,\,1/4$ make $\mathbb E[z_{(i)}]$ match the expected order
statistics of a standard normal to high accuracy, and (the load-bearing
property) the transform is invariant to any monotone reparameterization of the
target. The scores $z$ are approximately $N(0,1)$ for draws from *any* continuous
distribution, Cauchy included, so they have the finite moments that ordinary
split-$\hat R$ needs. **Bulk-$\hat R$** is split-$\hat R$ applied to $z$. Because
rank-normalization only relabels values by their order, a between-chain *location*
shift survives it intact (the shifted chain's draws still hold the larger ranks),
so bulk-$\hat R$ flags exactly the location non-convergence the raw statistic
missed, and does so without ever forming a variance of the raw draws.

**Folding, for scale.** A location statistic (classic $\hat R$ *and* bulk-$\hat R$
alike) is blind to chains that agree on the centre but differ in spread: their
rank distributions are symmetric about the pooled median either way. Fold the
draws about the pooled median,

$$\zeta_{ct} = |x_{ct} - \operatorname{median}(x)|,$$

and a scale disagreement becomes a *location* disagreement of the absolute
deviations (the wider chain has systematically larger $\zeta$). Rank-normalize
$\zeta$ and take split-$\hat R$ again: this **folded-$\hat R$** catches the scale
failure. The reported statistic is the worst case,

$$\hat R_{\text{rank}} = \max(\hat R_{\text{bulk}},\, \hat R_{\text{fold}}),$$

so convergence must be declared on both the centre and the spread. The
`experiments/rank_rhat.py` cases pin all three behaviours: on mixed $N(0,1)$
chains both statistics sit at $1.00$ (the transform invents nothing); on
Cauchy chains shifted by three IQRs the classic $\hat R = 1.00$ while
$\hat R_{\text{bulk}} = 1.27$; on Cauchy chains with equal medians but scales
$1$ and $6$ the location terms are both $1.00$ and only $\hat R_{\text{fold}}
= 1.18$ fires. The one implementation nicety is that $\Phi^{-1}$ has no
closed form: we use Acklam's rational approximation refined by a single Halley
step against the exact CDF (error $< 10^{-8}$), keeping the package numpy-only.

## 7. Annealed importance sampling: what MCMC throws away

Every sampler above works on an unnormalized density $f$, because the accept
ratio $f(x')/f(x)$ never sees $Z = \int f$. That invariance is the reason MCMC
is usable on posteriors, and it is also why none of these samplers can report
the marginal likelihood, the Bayes factor, or the free energy, all of which
*are* $Z$.

**Importance sampling, and why one proposal is not enough.** For a proposal
$q$ that can be sampled and evaluated,

$$Z = \int f(x)\,dx = \int \frac{f(x)}{q(x)} q(x)\, dx = \mathbb{E}_q\!\left[\frac{f(x)}{q(x)}\right],$$

so $\hat Z = \frac1N \sum_i f(x_i)/q(x_i)$ is unbiased for any $N$. Its
variance is another matter: $\operatorname{Var}_q(f/q)$ is finite only if
$\int f^2/q < \infty$, which fails whenever $q$ has lighter tails than $f$
anywhere that matters. In $d$ dimensions the mismatch compounds: for two
Gaussians differing in scale by a factor $s$ per coordinate, the weight
variance grows like $s^{d}$, so the estimator becomes one draw carrying all
the weight while the sample mean drifts up whenever a rarer draw arrives.

**The annealed construction (Neal 2001).** Interpolate. Fix a ladder
$0 = \beta_0 < \beta_1 < \dots < \beta_T = 1$ and define

$$f_j(x) = f_0(x)^{1-\beta_j} f_T(x)^{\beta_j}, \qquad Z_j = \int f_j,$$

so $f_0$ is a tractable start (samplable, $Z_0$ known) and $f_T$ is the target.
Let $T_j$ be any Markov transition leaving $p_j = f_j / Z_j$ invariant. Draw
$x_0 \sim p_0$, then $x_j \sim T_j(\cdot \mid x_{j-1})$ for $j = 1, \dots, T-1$,
and set

$$w = \prod_{j=1}^{T} \frac{f_j(x_{j-1})}{f_{j-1}(x_{j-1})}.$$

**Claim: $\mathbb{E}[w] = Z_T / Z_0$ exactly**, for every $T$, every ladder, and
every choice of invariant transitions.

*Proof.* Read the whole trajectory as one importance-sampling problem. The
forward process has density

$$q(x_0, \dots, x_{T-1}) = p_0(x_0) \prod_{j=1}^{T-1} T_j(x_j \mid x_{j-1}).$$

Define a *target* on the same space using the reversals of those kernels,

$$p(x_0, \dots, x_{T-1}) = \frac{f_T(x_{T-1})}{Z_T} \prod_{j=1}^{T-1} \tilde T_j(x_{j-1} \mid x_j), \qquad
\tilde T_j(x' \mid x) = T_j(x \mid x') \frac{p_j(x')}{p_j(x)},$$

where $\tilde T_j$ is the reversal of $T_j$ with respect to $p_j$ and is a
normalized transition density precisely because $T_j$ leaves $p_j$ invariant.
Now form the ratio $p/q$. Each reversal contributes
$T_j(x_j \mid x_{j-1}) f_j(x_{j-1}) / f_j(x_j)$, the forward kernels cancel
term by term, and what survives telescopes into

$$\frac{p(x_{0:T-1})}{q(x_{0:T-1})} = \frac{Z_0}{Z_T} \prod_{j=1}^{T} \frac{f_j(x_{j-1})}{f_{j-1}(x_{j-1})} = \frac{Z_0}{Z_T} w .$$

Taking $\mathbb{E}_q$ of both sides gives $\mathbb{E}_q[p/q] = 1$, hence
$\mathbb{E}[w] = Z_T/Z_0$. $\blacksquare$

Two things the proof does *not* need, and it is worth noticing which: the
transitions do not have to be ergodic, and they do not have to mix at all. If
they do nothing, $w$ collapses to the plain importance weight and the estimate
is still unbiased, just as bad-variance as before. Annealing buys variance,
never correctness.

**The geometric path, in the form the code computes.** With
$f_j = f_0^{1-\beta_j} f_T^{\beta_j}$,

$$\log \frac{f_j(x)}{f_{j-1}(x)} = (\beta_j - \beta_{j-1})\,\big[\log f_T(x) - \log f_0(x)\big],$$

so the whole log weight is one running sum of $\Delta\beta$ times a
log-density gap, each evaluated at the state *before* that rung's transition:

$$\log w = \sum_{j=1}^{T} (\beta_j - \beta_{j-1}) \big[\log f_T(x_{j-1}) - \log f_0(x_{j-1})\big].$$

**Unbiased in $Z$, biased in $\log Z$.** Everyone reports $\log Z$, and
$\log \hat Z$ is not unbiased for it. By Jensen,

$$\mathbb{E}[\log \hat Z] \le \log \mathbb{E}[\hat Z] = \log Z,$$

with equality only if $\hat Z$ is constant. The bias is *always downward*, so a
ladder that is too short does not scatter around the truth: it reports too
little evidence. Its size is $O(1/N)$ at leading order, which is what licenses
the leave-one-out jackknife correction in `mcmc/ais.py`; the residual bias is
$O(1/N^2)$, and neither is any use when a single particle holds all the weight.

**The diagnostic.** With normalized weights $\bar w_i$, the effective sample
size $\mathrm{ESS} = (\sum_i w_i)^2 / \sum_i w_i^2$ lies in $[1, N]$ and equals
$N$ exactly when all weights are equal. It is the only warning available when
there is no known $Z$ to check against, and, being a function of the same
weights that produced the estimate, it can be fooled by the same failure: if no
particle ever visited a mode, neither the estimate nor the ESS will mention it.

## 8. Exercises

Five problems over the material above, in rough order of the sections they lean
on. Each is answerable with the definitions already given (no outside results
needed), and each has a check in the repo, so the answer can be *verified*
rather than believed. Solutions are collapsed; the point is to try first.

### Exercise 1. MALA: the Hastings correction, and what it repairs

`mcmc/mala.py` proposes $x' = x + \tfrac{\varepsilon^2}{2}\nabla\log\pi(x) + \varepsilon z$,
$z \sim N(0, I)$, and applies a Metropolis–Hastings accept.

**(a)** Write $q(x' \mid x)$ and show that the $\varepsilon$-dependent Gaussian
normalizer cancels in the Hastings ratio, so only the exponents matter.

**(b)** Show that deleting the drift term recovers the symmetric random walk,
i.e. the ratio collapses to $\pi(x')/\pi(x)$.

**(c)** The *unadjusted* Langevin algorithm (ULA) skips the accept step. Take
$\pi = N(0,1)$ and compute ULA's exact stationary variance as a function of
$\varepsilon$. How large is the bias at $\varepsilon = 0.8$, and what happens as
$\varepsilon \to 0$?

<details>
<summary>Solution</summary>

**(a)** With mean $m(x) = x + \tfrac{\varepsilon^2}{2}\nabla\log\pi(x)$ and
covariance $\varepsilon^2 I$,

$$q(x' \mid x) = (2\pi\varepsilon^2)^{-d/2}\exp\!\Big(-\frac{\lVert x' - m(x)\rVert^2}{2\varepsilon^2}\Big).$$

Both directions of the ratio use the *same* $\varepsilon$, so
$(2\pi\varepsilon^2)^{-d/2}$ appears once in the numerator and once in the
denominator and cancels, which is why `_log_q` returns only the exponent, "up
to the $\varepsilon$ normalizer". What does *not* cancel is $m$: the forward
proposal is centred on $x$ drifted along $\nabla\log\pi(x)$ and the reverse on
$x'$ drifted along $\nabla\log\pi(x')$, two different displacements. Hence

$$\log\alpha = \log\pi(x') - \log\pi(x) - \frac{\lVert x - m(x')\rVert^2}{2\varepsilon^2} + \frac{\lVert x' - m(x)\rVert^2}{2\varepsilon^2}.$$

**(b)** With the drift removed, $m(x) = x$ and $m(x') = x'$, so
$\lVert x - x'\rVert^2 = \lVert x' - x\rVert^2$ and the two quadratic terms
cancel exactly: $\alpha = \min(1, \pi(x')/\pi(x))$, the symmetric Metropolis
rule of Sec. 2. MALA *is* RWMH plus a gradient-informed drift, and the extra
bookkeeping is the price of the asymmetry the drift creates.

**(c)** For $\pi = N(0,1)$, $\nabla\log\pi(x) = -x$, so the ULA update is

$$x_{t+1} = \Big(1 - \tfrac{\varepsilon^2}{2}\Big)x_t + \varepsilon z_t,$$

an AR(1) with coefficient $a = 1 - \varepsilon^2/2$ and innovation variance
$\varepsilon^2$. Its stationary variance is

$$\frac{\varepsilon^2}{1 - a^2} = \frac{\varepsilon^2}{\varepsilon^2 - \varepsilon^4/4}
= \frac{1}{1 - \varepsilon^2/4} \;>\; 1.$$

ULA is systematically **over-dispersed**, by $6.7\%$ at $\varepsilon = 0.5$ and
$19\%$ at $\varepsilon = 0.8$, and the bias vanishes only as
$\varepsilon^2/4 \to 0$, i.e. exactly in the limit where the sampler stops
moving. That trade is what the accept step buys you out of: it makes $\pi$ the
*exact* stationary law at any usable $\varepsilon$. Note the bias is $O(\varepsilon^2)$
in the variance even though Euler–Maruyama's weak error is $O(\varepsilon)$ per
step; the discretization error here happens to enter only through $a^2$.

*Check it:* `tests/test_mala.py::test_unadjusted_langevin_bias_matches_the_closed_form`
simulates both chains at $\varepsilon \in \{0.5, 0.8\}$ and confirms ULA lands on
$1/(1-\varepsilon^2/4)$ while MALA at the same step size stays at $1$.

*Why it matters beyond MCMC:* annealed **unadjusted** Langevin with a *learned*
$\nabla\log\pi$ is how score-based generative models sample. They cannot run the
accept step (no normalized $\pi$ to evaluate), so this bias is a permanent
resident of that setting rather than a bug, one more reason the noise schedule
does so much work there.

</details>

### Exercise 2. A Gibbs sampler for regression with unknown noise

Sec. 5.1 gives conjugate linear regression with $\sigma^2$ **known**. Now put a
prior on it: $y = X\beta + \epsilon$, $\epsilon \sim N(0, \sigma^2 I)$,
$\beta \sim N(0, \tau^2 I)$ with $\tau^2$ fixed, and
$\sigma^2 \sim \text{InvGamma}(a, b)$.

Derive both full conditionals, $p(\beta \mid \sigma^2, y)$ and
$p(\sigma^2 \mid \beta, y)$, and say why the *joint* posterior is no longer the
Gaussian of Sec. 5.1.

<details>
<summary>Solution</summary>

**$\beta$ given $\sigma^2$.** Conditioning on $\sigma^2$ freezes it at a number,
so this is exactly Sec. 5.1: the log density is quadratic in $\beta$, and
completing the square gives

$$\beta \mid \sigma^2, y \sim N(\mu_n, \Sigma_n), \qquad
\Sigma_n = \Big(\frac{X^\top X}{\sigma^2} + \frac{I}{\tau^2}\Big)^{-1}, \qquad
\mu_n = \Sigma_n \frac{X^\top y}{\sigma^2}.$$

**$\sigma^2$ given $\beta$.** Keep only the factors containing $\sigma^2$. The
likelihood contributes $(\sigma^2)^{-n/2}\exp(-\lVert y - X\beta\rVert^2/2\sigma^2)$
(the prior on $\beta$ has no $\sigma^2$ in it; this is where the choice of a
*non*-$g$-prior matters), and the InvGamma$(a,b)$ prior contributes
$(\sigma^2)^{-(a+1)}\exp(-b/\sigma^2)$. Multiplying,

$$p(\sigma^2 \mid \beta, y) \propto (\sigma^2)^{-(a + n/2 + 1)}
\exp\!\Big(-\frac{b + \tfrac12\lVert y - X\beta\rVert^2}{\sigma^2}\Big)
= \text{InvGamma}\Big(a + \frac n2,\; b + \frac12\lVert y - X\beta\rVert^2\Big),$$

the same shape-plus-half-the-sum-of-squares update as $\tau^2$ in Sec. 5.2.

**Why the joint is not Gaussian.** $\Sigma_n$ and $\mu_n$ *depend on*
$\sigma^2$, so marginalizing it out mixes Gaussians of different widths: the
marginal $p(\beta \mid y)$ is a multivariate Student-$t$, not a Gaussian (the
scale mixture of Sec. 4.7's heavy-tailed target, in fact). Each conditional
stays standard while the joint does not, which is precisely the situation
Gibbs sampling exists for, and precisely why the sampler is *not* a way to
avoid knowing the conditionals.

</details>

### Exercise 3. Why Gibbs crawls on a correlated Gaussian

Sec. 3.1 asserts that for the bivariate Gaussian with correlation $\rho$ the
systematic-scan sub-chain in $x_1$ is AR(1) with coefficient $\rho^2$. Prove it,
derive the integrated autocorrelation time, and evaluate it at
$\rho \in \{0.9, 0.99\}$.

<details>
<summary>Solution</summary>

Standardize to unit marginals. The conditionals are
$x_1 \mid x_2 \sim N(\rho x_2,\, 1-\rho^2)$ and symmetrically for $x_2$. One
systematic sweep, with independent $\xi_t, \eta_t \sim N(0,1)$:

$$x_1^{t} = \rho\, x_2^{t-1} + \sqrt{1-\rho^2}\,\xi_t, \qquad
x_2^{t} = \rho\, x_1^{t} + \sqrt{1-\rho^2}\,\eta_t.$$

Substitute the second (at $t-1$) into the first:

$$x_1^{t} = \rho\big(\rho\,x_1^{t-1} + \sqrt{1-\rho^2}\,\eta_{t-1}\big) + \sqrt{1-\rho^2}\,\xi_t
= \rho^2 x_1^{t-1} + \underbrace{\rho\sqrt{1-\rho^2}\,\eta_{t-1} + \sqrt{1-\rho^2}\,\xi_t}_{\text{innovation}}.$$

The innovation is a sum of independent Gaussians with variance
$\rho^2(1-\rho^2) + (1-\rho^2) = 1-\rho^4$, so the stationary variance is
$(1-\rho^4)/(1-\rho^4) = 1$, consistent with the correct marginal, a useful
sanity check that no invariance was lost. For AR(1) with coefficient $a$,
$\text{corr}(x_t, x_{t+k}) = a^{k}$, so

$$\tau = 1 + 2\sum_{k\ge1} a^k = \frac{1+a}{1-a} = \frac{1+\rho^2}{1-\rho^2}.$$

At $\rho = 0.9$: $\tau \approx 9.5$. At $\rho = 0.99$: $\tau \approx 99.5$, a
tenfold collapse in effective sample size for a tenfold approach of $\rho$ to 1.
The geometry behind it: each coordinate update can only move parallel to an
axis, while the target's mass lies along the diagonal, so the chain must
staircase along a ridge whose width is $\sqrt{1-\rho^2}$. HMC (Sec. 4) escapes
this because its trajectories are not axis-aligned, and a mass matrix (Sec. 4.8)
does not fix it either: a diagonal metric rescales axes, it cannot rotate them.

*Check it:* `tests/test_gibbs.py::test_gibbs_mixing_slows_as_correlation_grows`
measures the lag-1 autocorrelation at $\rho \in \{0.5, 0.95\}$ against
$\rho^2$; `experiments/gibbs_scan.py` reports the ESS consequence.

</details>

### Exercise 4. Leapfrog keeps its guarantees under a mass matrix

Sec. 4.8 replaces the kinetic energy with $K(p) = \tfrac12 p^\top M^{-1} p$ for
diagonal $M$, so the leapfrog drift becomes $x \mathrel{+}= \varepsilon\, M^{-1}p$.

**(a)** Show the modified step is still volume-preserving and reversible, so the
accept rule of Sec. 4.4 is unchanged at $\min(1, e^{-\Delta H})$.

**(b)** Show that HMC with mass matrix $M$ on target $\pi(x)$ is the *same
algorithm* as identity-mass HMC on the transformed target obtained by
$y = M^{1/2}x$. What does that say about which $M$ to want?

<details>
<summary>Solution</summary>

**(a)** Nothing structural changed. The drift is still a map
$(x,p)\mapsto(x + \varepsilon M^{-1}p,\; p)$, whose Jacobian is
$\begin{pmatrix} I & \varepsilon M^{-1}\\ 0 & I\end{pmatrix}$, upper triangular
with unit diagonal, determinant 1. The kicks are unchanged and likewise unit
Jacobian, and the composition is still palindromic, so momentum flip still
retraces the trajectory. Volume preservation and involutivity are the *only*
two properties the Sec. 4.4 proof uses, so the acceptance probability keeps its
form, with $H = U(x) + \tfrac12 p^\top M^{-1}p$ and momenta refreshed from
$p \sim N(0, M)$ so the augmented target still factorizes. This is why the
metric can enter *only* through the drift: had it also multiplied the gradient
in the kick, the map would no longer be the same shear composition.

**(b)** Put $y = M^{1/2}x$ and $q = M^{-1/2}p$. Then
$K = \tfrac12 p^\top M^{-1}p = \tfrac12 q^\top q$ and the drift becomes
$y \mathrel{+}= \varepsilon q$: exactly identity-mass leapfrog on the target
$\pi_M(y) \propto \pi(M^{-1/2}y)$. The two runs are in bijection step for step
(the momentum draws correspond because $p\sim N(0,M) \iff q \sim N(0,I)$).

So choosing $M$ *is* choosing a linear reparameterization of the target, and the
ideal $M$ is the one that makes $\pi_M$ isotropic, i.e. $M^{-1} \approx
\text{Cov}_\pi(x)$, which is exactly what warmup estimates. It also says what a
diagonal $M$ cannot do: $M^{1/2}$ diagonal is an axis-wise rescaling, so it can
equalize marginal scales but never rotate a correlated target into isotropy.
The measured consequence is in Sec. 4.8: flat ESS across scale ratios
$r \in \{2..50\}$ on a diagonal target, but only $2.4\times$ on eight schools'
$\log\tau$, whose difficulty is curvature rather than scale.

</details>

### Exercise 5. The replica-exchange acceptance probability

`mcmc/tempering.py` runs $K$ chains at inverse temperatures
$\beta_1 = 1 > \beta_2 > \dots > \beta_K$, targeting the product

$$\Pi(x_1,\dots,x_K) \;\propto\; \prod_{k=1}^{K} \pi(x_k)^{\beta_k},$$

and periodically proposes swapping the states of two adjacent replicas.

**(a)** Derive the acceptance probability of the swap $(x_i, x_j) \to (x_j, x_i)$
and check it against the one line of code that implements it.

**(b)** The proposal is deterministic. Why is that legitimate, and what does it
have in common with the HMC accept step?

**(c)** What does the answer say about how to space the $\beta$ ladder?

<details>
<summary>Solution</summary>

**(a)** The swap changes only replicas $i$ and $j$, so every other factor of
$\Pi$ cancels. With $L_k = \log\pi(x_k)$,

$$\frac{\Pi(\dots x_j \dots x_i \dots)}{\Pi(\dots x_i \dots x_j \dots)}
= \frac{\pi(x_j)^{\beta_i}\pi(x_i)^{\beta_j}}{\pi(x_i)^{\beta_i}\pi(x_j)^{\beta_j}}
= \exp\Big[(\beta_i - \beta_j)\,(L_j - L_i)\Big],$$

so $\alpha = \min\big(1, \exp[(\beta_i-\beta_j)(L_j - L_i)]\big)$. That is
literally `delta = (betas[i] - betas[i+1]) * (lp[i+1] - lp[i])` in
`tempering.py`, with the untempered $\log\pi$ values cached per replica, which
is also why a swap costs **zero** density evaluations. Note the pleasing sign
structure: $\beta_i > \beta_j$ (colder first), so the swap is always accepted
when $L_j > L_i$, i.e. when the hotter replica has wandered somewhere the colder
one likes better. That is the mechanism by which mode-hopping propagates down
the ladder.

**(b)** A swap is a deterministic, *involutive* map on the product state space
(swap twice and you are back), and it is a permutation of coordinates, hence
volume-preserving. Those are precisely the two hypotheses of the Sec. 4.4
argument, so the same detailed-balance proof applies verbatim with $\Pi$ in
place of the augmented HMC target: the trajectory-plus-flip of HMC and the
replica swap are the same theorem used twice. (The alternating even/odd parity
in the code is only there to keep the swapped pairs disjoint within a sweep, so
each is a valid kernel on its own.)

**(c)** The exponent is a product of a ladder-spacing term $(\beta_i - \beta_j)$
and a *data* term $(L_j - L_i)$, whose typical size is set by how much the
distribution of $\log\pi$ differs between the two temperatures, roughly the
spread of $\log\pi$ under each. Rungs too far apart make $|(\beta_i-\beta_j)(L_j-L_i)|$
large and negative most of the time, so swaps are rejected and the ladder is a
chain of disconnected samplers; rungs too close waste compute on replicas that
all sample nearly the same thing. Both failure modes are visible in
`extras['swap_rates']`, which is the diagnostic to tune the geometric ladder
against.

</details>

## References

- Metropolis, Rosenbluth, Rosenbluth, Teller & Teller (1953), *J. Chem. Phys.* 21.
- Hastings (1970), *Biometrika* 57.
- Geman & Geman (1984), *IEEE TPAMI* 6 (Gibbs sampling).
- Duane, Kennedy, Pendleton & Roweth (1987), *Phys. Lett. B* 195 (hybrid Monte Carlo).
- Neal (2011), "MCMC using Hamiltonian dynamics", *Handbook of MCMC*. The canonical HMC reference.
- Neal (2001), "Annealed importance sampling", *Stat. Comput.* 11 (Sec. 7).
- Neal (2003), "Slice sampling", *Ann. Statist.* 31 (the funnel, Sec. 8).
- Hoffman & Gelman (2014), "The No-U-Turn Sampler", *JMLR* 15 (dual averaging, Alg. 5).
- Geyer (1992), "Practical Markov chain Monte Carlo", *Statist. Sci.* 7 (initial sequence estimators).
- Gelman & Rubin (1992), *Statist. Sci.* 7 (original $\hat R$).
- Vehtari, Gelman, Simpson, Carpenter & Bürkner (2021), "Rank-normalization, folding, and localization: an improved $\hat R$", *Bayesian Anal.* 16 (Sec. 6.4 rank-normalized/folded $\hat R$, tail-ESS).
- Blom (1958), *Statistical Estimates and Transformed Beta-Variables* (the $3/8$ rankit offset).
- Roberts, Gelman & Gilks (1997), *Ann. Appl. Probab.* 7 (0.234 optimal scaling).
- Rubin (1981), "Estimation in parallel randomized experiments", *J. Educ. Statist.* 6 (eight schools data).
- Girolami & Calderhead (2011), "Riemann manifold Langevin and Hamiltonian Monte Carlo methods", *J. R. Stat. Soc. B* 73 (Sec. 4.13).
- Betancourt (2013), "A general metric for Riemannian manifold Hamiltonian Monte Carlo", arXiv:1212.4693 (SoftAbs).
- Betancourt (2017), "A conceptual introduction to HMC", arXiv:1701.02434 (typical sets, divergences).
- Ledoit & Wolf (2004), "A well-conditioned estimator for large-dimensional covariance matrices", *J. Multivar. Anal.* 88 (Sec. 4.11 shrinkage).
- Marchenko & Pastur (1967), *Mat. Sb.* 72 (the sample-spectrum spread quoted in Sec. 4.11).
