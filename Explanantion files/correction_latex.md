# Appendix A: revision guide

This guide covers the seven fixes we agreed on, in the order I recommend applying them.
The order matters because some fixes rely on earlier ones: the new proof of Itô's formula (Step 4) uses the new definition of Brownian motion (Step 2) and the reworked quadratic variation section (Step 3).

Each step has four parts:
- **Problem**: what is wrong in the current version.
- **Where**: which part of the appendix to edit.
- **Fix**: the text to add or replace, given in LaTeX.
- **Downstream**: what else must change elsewhere (in the appendix or the main text) as a consequence.

Numbers like "Def A.18" refer to the **current** PDF. They will shift as definitions and theorems are added or removed, so see Step 7 before anything else if your cross-references are typed by hand.

---

## Step 1: Work on [0,T] everywhere and fix the optional stopping theorem

**Problem.**
Definition A.18 and Proposition A.19 index martingales by $t \in \mathbb{R}_+$, while everything else is on $[0,T]$.
On $\mathbb{R}_+$, Theorem A.20 (optional stopping for arbitrary stopping times $\tau \le \tau'$) is **false**.
Your own doubling strategy of Section A.2.1 is a counterexample: it is a martingale, yet $\mathbb{E}[X_\sigma] = x + 1 \ne X_0$, because $\sigma$ is finite but unbounded.
On $[0,T]$ the theorem is true, because every stopping time is bounded by $T$.
In addition, $\mathcal{F}_\tau$ is used in Theorem A.20 but never defined.

**Where.** Section A.2.2, Definition A.18, Proposition A.19 and Theorem A.20.

**Fix.**

1. In Definition A.18 and Proposition A.19, replace $(M_t)_{t \in \mathbb{R}_+}$ with $(M_t)_{t \in [0,T]}$.
2. Just before Theorem A.20, add the definition of $\mathcal{F}_\tau$:

```latex
\begin{definition}[Information at a stopping time]
Let $\tau$ be a stopping time. The $\sigma$-algebra of events prior to $\tau$ is
\[
  \mathcal{F}_\tau := \bigl\{ A \in \mathcal{F} : A \cap \{\tau \le t\} \in \mathcal{F}_t
  \ \text{for all } t \in [0,T] \bigr\}.
\]
It represents the information available at the random time $\tau$.
\end{definition}
```

3. Replace the statement of Theorem A.20 with:

```latex
\begin{theorem}[Optional stopping]
Let $M = (M_t)_{t\in[0,T]}$ be a martingale with right-continuous trajectories, and let
$\tau \le \tau'$ be two stopping times with values in $[0,T]$ (hence bounded by $T$).
Then $M_\tau$ and $M_{\tau'}$ are integrable and $\mathbb{E}[M_{\tau'} \mid \mathcal{F}_\tau] = M_\tau$.
Moreover, the stopped process $M^\tau = (M_{t\wedge\tau})_{t\in[0,T]}$ is a martingale.
\end{theorem}
```

4. Add this remark right after the theorem:

```latex
\begin{remark}
The boundedness of the stopping times is essential. On an infinite horizon, the doubling
strategy of Section~A.2.1 is a martingale $X$ with a finite stopping time $\sigma$ such that
$\mathbb{E}[X_\sigma] = x + 1 \neq X_0$: the theorem fails because $\sigma$ is unbounded.
\end{remark}
```

**Downstream.**
- Search your `.tex` for `\mathbb{R}_+` and `\mathbb{R}^+` used as a **time** index, and replace them with $[0,T]$. Leave $\mathbb{R}^*_+$ alone where it is the **space** variable $x$ (for example in the Black–Scholes PDE).
- Section A.2.1 already announces "bounded stopping times (optional stopping theorem)". It is now consistent, so nothing to change there.

---

## Step 2: Define an F-Brownian motion

**Problem.**
Definition A.32 only requires the increments of $W$ to be independent **of each other**.
But Proposition A.33, the martingale property of $W$, Girsanov's theorem, Lemma A.54 and the new proof of Itô's formula (Step 4) all need the stronger property that $W_t - W_s$ is independent of $\mathcal{F}_s$.
That property does not follow from the current definition when $\mathbb{F}$ contains more information than $W$ alone.

**About your question (natural filtration instead?).**
Restricting to the natural filtration $\mathbb{F}^W$ would work for the Black–Scholes part: there, independence of increments does imply independence from $\mathcal{F}^W_s$.
It breaks down for Heston. The model is driven by **two** Brownian motions, and the filtration must contain the information of both, so neither one has the right filtration on its own.
The definition below covers both cases, and the remark explains that it reduces to your current definition when $\mathbb{F} = \mathbb{F}^W$.
That way you keep the intuition of your current text and gain the generality you need later.

**Where.** Section A.3: Definition A.32 and Proposition A.33.

**Fix.**

1. Replace Definition A.32 with:

```latex
\begin{definition}[Brownian motion]\label{def:bm}
Let $\mathbb{F} = (\mathcal{F}_t)_{t\in[0,T]}$ be a filtration. An $\mathbb{F}$-adapted process
$W = (W_t)_{t\in[0,T]}$ is an \emph{$\mathbb{F}$-Brownian motion} if:
\begin{enumerate}[label=(\roman*)]
  \item $W_0 = 0$, $\mathbb{P}$-a.s.;
  \item the trajectories $t \mapsto W_t(\omega)$ are continuous, $\mathbb{P}$-a.s.;
  \item for all $0 \le s < t \le T$, the increment $W_t - W_s$ is independent of $\mathcal{F}_s$
        and follows the law $\mathcal{N}(0, t-s)$.
\end{enumerate}
\end{definition}
```

2. Replace Proposition A.33 (it is now part of the definition) with this remark:

```latex
\begin{remark}
When $\mathbb{F} = \mathbb{F}^W$ is the natural filtration of $W$, condition (iii) is equivalent
to the classical requirements: $W_t \sim \mathcal{N}(0,t)$ for every $t$, and the increments of $W$
over disjoint intervals are independent. In this work, however, the filtration may contain more
information than the one generated by a single Brownian motion. This is the case of the Heston model,
which is driven by two Brownian motions: Definition~\ref{def:bm} guarantees that each of them is a
Brownian motion with respect to the common filtration.

Condition (iii) also shows that $W$ is an $\mathbb{F}$-martingale:
$\mathbb{E}[W_t - W_s \mid \mathcal{F}_s] = \mathbb{E}[W_t - W_s] = 0$.
\end{remark}
```

3. **Optional, but natural here:** after Definition A.5 (filtration), add one sentence:
   "We assume that $\mathbb{F}$ satisfies the usual conditions: it is complete and right-continuous."
   Several results silently need this, for example the continuous modification in Theorem A.45 being adapted.

**Downstream.**
- Eq. (25) was attached to Proposition A.33. Keep the equation inside the remark, or refer to Definition A.32 (iii) instead.
- The simulation paragraph ("since $W_{t_i} - W_{t_{i-1}}$ is independent of...") is still correct, since it follows from (iii). No change needed.
- **Main text, Girsanov paragraph:** replace "is a standard Brownian motion under $\mathbb{Q}$" with "is an $\mathbb{F}$-Brownian motion under $\mathbb{Q}$".
- **Lemma A.54:** the proof uses "$W^\mathbb{Q}_T - W^\mathbb{Q}_t$ is independent of $\mathcal{F}_t$". This is now justified by (iii).

---

## Step 3: Make Definition A.10 the single definition of quadratic variation

**A note on your recollection.**
Definition A.34 is not the Brownian case. It is the **general** definition, restated at time $T$, with extra properties (uniqueness, continuity, monotonicity) that A.10 does not have.
The Brownian-specific result is **Proposition A.36** ($[W]_t = t$).
So the plan below is:
- keep A.10 as the definition;
- replace A.34 with a reminder that cites A.10, plus an admitted statement for the extra properties;
- make Proposition A.36 explicitly "the Brownian case of Definition A.10".

**Problems.**
1. Quadratic variation is defined twice (A.10 and A.34). The notation differs ($\rho$ vs $t_n$), and A.34 even mixes both: it names the subdivisions $t_n$ but writes their mesh $|\rho_n|$.
2. Eq. (30) is called a "characterization", but it is only a **sufficient condition**. $L^2$ convergence implies convergence in probability; the converse is false.
3. Downstream consequence: Proposition A.36 will now cite A.10, which requires convergence for **every** sequence of subdivisions. The current proof only treats uniform subdivisions, so it must be generalized. Fortunately the change is small.
4. Minor point in the same passage: "Itô introduced the concept of finite quadratic variation" is historically inaccurate. The quadratic variation of Brownian motion is due to Paul Lévy, and Itô's construction rests on the isometry.

**Where.** Section A.4.2: Definition A.34, eq. (30) and Proposition A.36.

**Fix.**

1. Replace the opening sentence of A.4.2 and Definition A.34 with:

```latex
To replace the notion of finite variation, Itô's construction relies on the quadratic variation
introduced in Definition~\ref{def:qv}. For a time horizon $T$, it reads: a process $X$ has quadratic
variation $[X]_T$ at time $T$ if
\begin{equation}\label{eq:qv-T}
  \lim_{n\to+\infty} \sum_{i=1}^{m_n} \bigl| X_{t^n_i} - X_{t^n_{i-1}} \bigr|^2 = [X]_T
  \quad \text{in probability},
\end{equation}
for every sequence of subdivisions $\rho_n = \{0 = t^n_0 < t^n_1 < \dots < t^n_{m_n} = T\}$
of $[0,T]$ whose mesh $|\rho_n| := \max_i (t^n_i - t^n_{i-1})$ tends to $0$.
We admit that every continuous semimartingale $X$ has a quadratic variation, and that
$t \mapsto [X]_t$ is then continuous, non-decreasing, adapted and null at $0$
\citep[for continuous martingales, see][Chapter~1, Section~5; the semimartingale case
follows from $[X] = [M]$]{karatzas1991}.
```

   (Give Definition A.10 the label `\label{def:qv}`. Adapt the `\citep` syntax to your bibliography package.)

2. Replace the sentence introducing eq. (30) ("Another, well known, characterization...") with:

```latex
A sufficient condition for \eqref{eq:qv-T}, often easier to check, is convergence in $L^2$:
\begin{equation}\label{eq:qv-L2}
  \lim_{n\to+\infty} \mathbb{E}\Biggl[ \Bigl| \sum_{i=1}^{m_n}
  \bigl| X_{t^n_i} - X_{t^n_{i-1}} \bigr|^2 - [X]_T \Bigr|^2 \Biggr] = 0 .
\end{equation}
Since convergence in $L^2$ implies convergence in probability (by Chebyshev's inequality),
\eqref{eq:qv-L2} implies \eqref{eq:qv-T}; the converse is false in general.
This is the route followed for Brownian motion in Proposition~\ref{prop:qv-bm}.
```

3. Replace the statement of Proposition A.36 and the sentence that follows it:

```latex
\begin{proposition}[Quadratic variation of Brownian motion]\label{prop:qv-bm}
A Brownian motion $W$ has a quadratic variation in the sense of Definition~\ref{def:qv},
and $[W]_t = t$ for every $t \in [0,T]$.
\end{proposition}

Let $(\rho_n)_{n\ge1}$ be any sequence of subdivisions
$\rho_n = \{0 = t^n_0 < \dots < t^n_{m_n} = T\}$ of $[0,T]$ with $|\rho_n| \to 0$.
We show that the sums of squared increments converge to $T$ in $L^2$, which is
condition~\eqref{eq:qv-L2}.
```

4. In the proof, replace $T/n$ with $\Delta_i t := t^n_i - t^n_{i-1}$ everywhere ($\Delta W_i \sim \mathcal{N}(0, \Delta_i t)$, and $T = \sum_i \Delta_i t$).
   - The computation of $I_2$ is unchanged: each term is still $0$.
   - The computation of $I_1$ becomes $\sum_i 2(\Delta_i t)^2$.
   - Replace the conclusion with:

```latex
\textbf{Conclusion.}
\[
  \mathbb{E}\Biggl[ \Bigl| \sum_{i=1}^{m_n} |\Delta W_i|^2 - T \Bigr|^2 \Biggr]
  = I_1 + I_2 = 2 \sum_{i=1}^{m_n} (\Delta_i t)^2
  \le 2 \, |\rho_n| \sum_{i=1}^{m_n} \Delta_i t = 2T\,|\rho_n|
  \xrightarrow[n\to+\infty]{} 0 .
\]
```

   (With uniform subdivisions, $|\rho_n| = T/n$ and you recover your $2T^2/n$.)

**Downstream.**
- Everything that cited Definition A.34 should now cite Definition A.10. Search the `.tex` for that label or number.
- Proposition A.35 is unchanged. If you want it fully precise, say "the unique **continuous, adapted, non-decreasing** process null at 0 such that...".

---

## Step 4: Rewrite the proof of Itô's formula for Brownian motion

**Problem.**
The current proof of Theorem A.49 claims that $X^{\tau_K}$ "is a bounded continuous martingale after centering its drift".
That is false: a semimartingale $X_0 + M + A$ does not become a martingale by removing a constant, and the orthogonality of the cross terms only holds for the martingale part.
There are two further gaps:
- the convergence of $I_1$ is stated "P-a.s." with a missing reference ("(ref)"), but left Riemann sums converge to the Itô integral in probability, not almost surely;
- the bound "the sum is bounded in $L^2$" is never proved.

**What we do.**
Prove the formula rigorously for $X = W$ (Brownian motion), under the assumption that $F'$ and $F''$ are bounded.
This assumption keeps every integrand in $L^2(W)$, so the proof only uses what the appendix actually constructs.
The general case is stated, and admitted, in Step 5.

**Where.** Section A.5.2: replace the statement and the **whole proof** of Theorem A.49.

**Fix.**

```latex
\begin{theorem}[Itô's formula for Brownian motion]\label{thm:ito-bm}
Let $W$ be an $\mathbb{F}$-Brownian motion and let $F \in C^2(\mathbb{R})$ with $F'$ and $F''$
bounded. Then, almost surely, for all $t \in [0,T]$,
\begin{equation}\label{eq:ito-bm}
  F(W_t) = F(W_0) + \int_0^t F'(W_s)\,dW_s + \frac{1}{2}\int_0^t F''(W_s)\,ds .
\end{equation}
\end{theorem}

\begin{proof}
Fix $t \in (0,T]$ and a sequence of subdivisions
$\rho_n = \{0 = t^n_0 < \dots < t^n_{m_n} = t\}$ of $[0,t]$ with $|\rho_n| \to 0$.
To lighten notation we drop the index $n$ and write $t_i := t^n_i$,
$\Delta_i W := W_{t_i} - W_{t_{i-1}}$ and $\Delta_i t := t_i - t_{i-1}$.

\textbf{Taylor expansion.}
By the Taylor--Lagrange formula, there is a point $\xi_i$ between $W_{t_{i-1}}$ and $W_{t_i}$ such that
$F(W_{t_i}) - F(W_{t_{i-1}}) = F'(W_{t_{i-1}})\,\Delta_i W + \tfrac12 F''(\xi_i)\,(\Delta_i W)^2$.
Since the trajectory of $W$ is continuous, the intermediate value theorem gives a time
$\theta_i \in [t_{i-1}, t_i]$ with $\xi_i = W_{\theta_i}$. Summing these telescoping increments,
\[
  F(W_t) - F(W_0) = I^n_1 + I^n_2 + I^n_3,
\]
where
\[
  I^n_1 := \sum_i F'(W_{t_{i-1}})\,\Delta_i W, \qquad
  I^n_2 := \frac12 \sum_i F''(W_{t_{i-1}})\,(\Delta_i W)^2, \qquad
  I^n_3 := \frac12 \sum_i \bigl(F''(W_{\theta_i}) - F''(W_{t_{i-1}})\bigr)(\Delta_i W)^2 .
\]

\textbf{Convergence of $I^n_1$.}
The process $H^n := \sum_i F'(W_{t_{i-1}})\,\mathbf{1}_{]t_{i-1},t_i]}$ is a simple process
(each coefficient is bounded, since $F'$ is, and $\mathcal{F}_{t_{i-1}}$-measurable), and
$I^n_1 = \int_0^t H^n_s\,dW_s$. The process $F'(W)$ is continuous and adapted, hence predictable
(Proposition~A.15), and bounded, hence in $L^2(W)$. By Itô's isometry, with $[W]_s = s$
(Proposition~\ref{prop:qv-bm}),
\[
  \mathbb{E}\Bigl[ \Bigl| I^n_1 - \int_0^t F'(W_s)\,dW_s \Bigr|^2 \Bigr]
  = \mathbb{E}\Bigl[ \int_0^t \bigl| H^n_s - F'(W_s) \bigr|^2\,ds \Bigr] .
\]
For every $s$, $H^n_s = F'(W_{t_{i-1}})$ where $s \in\, ]t_{i-1}, t_i]$, which converges to $F'(W_s)$
by continuity of $F'$ and of the trajectory. The integrand is bounded by $4\|F'\|_\infty^2$, so by
dominated convergence $I^n_1 \to \int_0^t F'(W_s)\,dW_s$ in $L^2$.

\textbf{Convergence of $I^n_2$.}
We split
\[
  I^n_2 = \underbrace{\frac12 \sum_i F''(W_{t_{i-1}})\,\Delta_i t}_{=:I^n_{21}}
  + \underbrace{\frac12 \sum_i F''(W_{t_{i-1}})\bigl((\Delta_i W)^2 - \Delta_i t\bigr)}_{=:I^n_{22}} .
\]
$I^n_{21}$ is a Riemann sum of the continuous function $s \mapsto F''(W_s)$, so
$I^n_{21} \to \frac12 \int_0^t F''(W_s)\,ds$ almost surely.

For $I^n_{22}$, set $Y_i := F''(W_{t_{i-1}})\bigl((\Delta_i W)^2 - \Delta_i t\bigr)$.
The factor $F''(W_{t_{i-1}})$ is bounded and $\mathcal{F}_{t_{i-1}}$-measurable, while $\Delta_i W$ is
independent of $\mathcal{F}_{t_{i-1}}$ with law $\mathcal{N}(0, \Delta_i t)$
(Definition~\ref{def:bm}~(iii)). Hence
\[
  \mathbb{E}[Y_i \mid \mathcal{F}_{t_{i-1}}]
  = F''(W_{t_{i-1}})\,\mathbb{E}\bigl[(\Delta_i W)^2 - \Delta_i t\bigr] = 0,
  \qquad
  \mathbb{E}[Y_i^2] \le \|F''\|_\infty^2\,\mathbb{E}\bigl[\bigl((\Delta_i W)^2 - \Delta_i t\bigr)^2\bigr]
  = 2\,\|F''\|_\infty^2\,(\Delta_i t)^2,
\]
where the last equality is the computation of the proof of Proposition~\ref{prop:qv-bm}.
For $i < j$, $Y_i$ is $\mathcal{F}_{t_{j-1}}$-measurable, so
$\mathbb{E}[Y_i Y_j] = \mathbb{E}\bigl[Y_i\,\mathbb{E}[Y_j \mid \mathcal{F}_{t_{j-1}}]\bigr] = 0$:
the cross terms vanish. Therefore
\[
  \mathbb{E}\bigl[(I^n_{22})^2\bigr] = \frac14 \sum_i \mathbb{E}[Y_i^2]
  \le \frac12\,\|F''\|_\infty^2 \sum_i (\Delta_i t)^2
  \le \frac12\,\|F''\|_\infty^2\, t\,|\rho_n| \xrightarrow[n\to+\infty]{} 0 .
\]

\textbf{Convergence of $I^n_3$.}
Let $\varepsilon_n := \sup\bigl\{ |F''(W_a) - F''(W_b)| : a, b \in [0,t],\ |a-b| \le |\rho_n| \bigr\}$.
The function $s \mapsto F''(W_s)$ is continuous on the compact set $[0,t]$, hence uniformly continuous,
so $\varepsilon_n \to 0$ almost surely; moreover $\varepsilon_n \le 2\|F''\|_\infty$.
With $Q_n := \sum_i (\Delta_i W)^2$, we have $|I^n_3| \le \frac12\,\varepsilon_n\,Q_n$, and by the
Cauchy--Schwarz inequality
\[
  \mathbb{E}\bigl[|I^n_3|\bigr] \le \frac12\,\mathbb{E}[\varepsilon_n^2]^{1/2}\,\mathbb{E}[Q_n^2]^{1/2}.
\]
By dominated convergence $\mathbb{E}[\varepsilon_n^2] \to 0$, while, by independence of the increments,
$\mathbb{E}[Q_n^2] = \operatorname{Var}(Q_n) + \mathbb{E}[Q_n]^2
= 2\sum_i (\Delta_i t)^2 + t^2 \le 2t\,|\rho_n| + t^2$ stays bounded.
Hence $I^n_3 \to 0$ in $L^1$.

\textbf{Conclusion.}
The left-hand side $F(W_t) - F(W_0)$ does not depend on $n$, while
$I^n_1 + I^n_{21} + I^n_{22} + I^n_3$ converges in probability to
$\int_0^t F'(W_s)\,dW_s + \frac12 \int_0^t F''(W_s)\,ds$.
Limits in probability being almost surely unique, \eqref{eq:ito-bm} holds almost surely for each
fixed $t$, hence simultaneously for all $t \in \mathbb{Q} \cap [0,T]$. Both sides being continuous in $t$
(Theorem~A.45 for the stochastic integral), it holds almost surely for all $t \in [0,T]$.
\end{proof}

\begin{remark}
The boundedness of $F'$ and $F''$ only ensures that all the integrands above are bounded, so that
the construction of Section~A.4.3 applies directly. It can be removed by localization.
The key step is the vanishing of the cross terms in $I^n_{22}$: it relies exactly on the independence
of the Brownian increments from the past, Definition~\ref{def:bm}~(iii).
\end{remark}
```

**Downstream.**
- **Theorem A.50 (integration by parts):** its proof applies Itô's formula to general semimartingales $X$, $Y$ and $X+Y$. Make it cite the general theorem of Step 5 instead (with $d = 1$, $U = \mathbb{R}$, $F(x) = x^2$). The rest of the proof is unchanged.
- Delete the old localization paragraph ($\tau_K$...) entirely. It is no longer needed.

---

## Step 5: Add the general Itô formula (admitted)

**Problem.**
The appendix (even after Step 4) states Itô's formula for $F : \mathbb{R} \to \mathbb{R}$ only: time-independent, one-dimensional and $C^2$ on all of $\mathbb{R}$. But:
- **main text, eq. (6)** applies it to $F = \ln$, which is not $C^2$ on $\mathbb{R}$;
- **main text, PDE derivation (§2.2.1)** applies it to $F(t, S_t)$, which is time-dependent;
- **the Heston section** will need the two-dimensional version, with the cross term $d[S, V]$.

**Where.** Section A.5.2, right after the remark that closes Step 4 and before integration by parts.

**Fix.**

```latex
\begin{theorem}[Itô's formula, general form]\label{thm:ito-general}
Let $X = (X^1, \dots, X^d)$ be a vector of continuous semimartingales, and let
$U \subset \mathbb{R}^d$ be an open set such that, almost surely, $X_t \in U$ for all $t \in [0,T]$.
Let $F \in C^{1,2}([0,T] \times U)$. Then $(F(t, X_t))_{t\in[0,T]}$ is a continuous semimartingale and,
almost surely, for all $t \in [0,T]$,
\begin{equation}\label{eq:ito-general}
  F(t, X_t) = F(0, X_0) + \int_0^t \partial_s F(s, X_s)\,ds
  + \sum_{i=1}^d \int_0^t \partial_{x_i} F(s, X_s)\,dX^i_s
  + \frac12 \sum_{i,j=1}^d \int_0^t \partial^2_{x_i x_j} F(s, X_s)\,d[X^i, X^j]_s .
\end{equation}
\end{theorem}

The proof follows the same strategy as Theorem~\ref{thm:ito-bm} (second-order Taylor expansion and
quadratic variation), combined with a localization argument; we admit it
\citep[see][Section~3.3]{karatzas1991}. The stochastic integrals with respect to the semimartingales
$X^i$ are understood in the extended sense obtained by localization
\citep[Section~3.2]{karatzas1991}.

\begin{remark}[Uses in this work]
\begin{enumerate}
  \item \emph{Logarithm of a positive price} ($d=1$, $U = (0,+\infty)$, $F(x) = \ln x$).
        If $S$ is a positive continuous semimartingale,
        $d\ln S_t = \frac{dS_t}{S_t} - \frac{d[S]_t}{2S_t^2}$.
        This is the computation of equations~(6)--(7) in Section~2.2.1.
  \item \emph{Time-dependent function} ($d=1$, $F \in C^{1,2}$).
        $dF(t, S_t) = \partial_t F\,dt + \partial_x F\,dS_t + \frac12 \partial^2_{xx} F\,d[S]_t$.
        This is the step used to derive the Black--Scholes equation~(19). Since the price function $F$
        is only $C^{1,2}$ on $[0,T) \times \mathbb{R}^*_+$, the formula is applied on $[0,T']$ for every $T' < T$.
  \item \emph{Two-dimensional diffusion} ($d=2$, $X = (S, V)$).
        In the Heston model, the formula contains the cross term
        $\partial^2_{xv} F\, d[S,V]_t$, which is non-zero as soon as the two driving Brownian motions
        are correlated.
\end{enumerate}
\end{remark}
```

**Downstream (main text).**
- **Eq. (6):** cite Theorem `\ref{thm:ito-general}` (item 1) instead of "Itô's formula".
- **PDE derivation, p. 5 ("Using Itô's formula together with..."):** cite the same theorem (item 2) and add "on $[0,T']$ for $T' < T$", or simply note that the computation holds on $[0,T)$.
- **Optional improvement of §2.2.1.** The current text "assumes $S_t > 0$" and then derives the solution, which is a bit circular. A cleaner route: apply the theorem to $f(t, w) = S_0 \exp\bigl((\mu - \sigma^2/2)t + \sigma w\bigr)$, which is $C^{1,2}$ on all of $[0,T] \times \mathbb{R}$, so there is no domain issue. This shows directly that (7) solves (5). Then cite uniqueness for SDEs with Lipschitz coefficients (Karatzas and Shreve, Thm 5.2.5).

---

## Step 6: Restrict the Feynman–Kac reading to the Black–Scholes model

**About your question (we only use it for Black–Scholes).**
Then the paragraph "Reading the theorem backwards" should say so. Currently it claims the reading works "in any diffusion model" and that "no hedging or martingale argument has to be redone". Both claims are too strong:
- Feynman–Kac gives uniqueness and a representation, not existence or regularity (your own Remark 1.1 says this);
- in Heston the market is **incomplete**, so the pricing measure $\mathbb{Q}$ is not unique.

There are two options:
- **A. Restrict the paragraph to Black–Scholes and keep Remark 1.2 as an outlook on Heston**, with one sentence on incompleteness. This is the one I recommend. Your Heston section (2.3.2, "Option pricing") will very likely use the Heston PDE or its characteristic function, so this remark prepares it. It also introduces the idea that $\mathbb{Q}$ must be *chosen*, in practice by calibration, which is exactly where your smile data comes in.
- **B. Restrict the paragraph and delete Remark 1.2.** Choose this if you want the appendix to stay strictly within Black–Scholes.

**Where.** Section A.6.1: the paragraph "Reading the theorem backwards" and Remark 1, item 2.

**Fix (option A).**

1. Replace the paragraph "Reading the theorem backwards" with:

```latex
\paragraph{Reading the theorem backwards.}
Theorem~A.52 goes from the PDE to the expectation. In the Black--Scholes model, it is used the
other way around: the arbitrage-free price~(16) is an expectation of the form~\eqref{...}~(46), with
$k \equiv r$ and $X = S$ following its risk-neutral dynamics. The pricing PDE can then be read
directly from the generator $\mathcal{L}$ of these dynamics, as done in Corollary~A.53, which
recovers the equation obtained in the main text through the hedging and martingale argument.
```

2. Replace Remark 1, item 2 with:

```latex
\item The same reading applies, formally, to stochastic volatility models such as Heston's,
with two important differences. First, $X = (S, V)$ is two-dimensional: the pricing PDE involves
the variables $(t, x, v)$, including a cross-derivative term $\partial^2_{xv}$ coming from the
correlation $\rho$. Moreover, the coefficient $\sqrt{v}$ is not Lipschitz at $v = 0$, so extended
versions of Theorem~A.52 are needed. Second, the variance $V$ is not a traded asset: the market is
incomplete, equivalent martingale measures are no longer unique, and the pricing measure $\mathbb{Q}$
(equivalently, the market price of volatility risk) has to be chosen, in practice by calibration to
observed option prices.
```

**Downstream.**
- Main text p. 6 ("Conversely, the Feynman–Kac theorem... (Theorem A.52)"): this is a Black–Scholes use, so it is consistent. No change.
- **Heston section (to write):** remember to state which $\mathbb{Q}$ you work under, and that its parameters are calibrated. The remark above gives you the justification to cite.

---

## Step 7: Global checks after all edits

1. **Numbering shifts.** These edits change the numbering:
   - one definition is added ($\mathcal{F}_\tau$, Step 1);
   - Proposition A.33 becomes a remark (Step 2);
   - Definition A.34 is removed (Step 3);
   - one theorem is added (Step 5).
   
   The main text currently refers to Lemma A.54, Lemma A.55 and Theorem A.52 by number. If these numbers are typed by hand, they will become wrong. Give every result a `\label{...}` and refer to it with `\ref{...}` (or `\cref{...}` with the `cleveref` package); then LaTeX renumbers everything automatically.
2. **Equation numbers** shift too: same remedy.
3. **Recompile twice** (or use `latexmk`) so that every reference resolves. Then search the PDF for "??", which marks a broken reference.
4. **Search the `.tex`** for these, which are touched by the edits above:
   - `\mathbb{R}_+` used as a time index;
   - "(ref)";
   - "Definition A.34";
   - "Proposition A.33";
   - "Theorem A.49".

---

## Not covered by this guide (from the review, still open)

For reference, these points from the review were not part of this round:

- **Localization of the stochastic integral (review point 4).** Step 5 now cites the extended integral. If you want the appendix self-contained, add a short subsection "Extension by localization" in A.4, stated without proof. Also rewrite condition (38) as two pathwise conditions: $\int |\pi|^2\,d[M] < \infty$ a.s. and $\int |\pi a|\,dt < \infty$ a.s.
- **Missing results used by the main text (review point 6):** Girsanov's theorem, Novikov's condition, the Doléans-Dade exponential, the First Fundamental Theorem of Asset Pricing, and the definition of self-financing portfolios.
- **Theorem A.45 (review point 11):** the existence of the continuous modification and the density of simple processes in $L^2(M)$ should be marked as admitted, with a citation.
- **Riemann vs Riemann–Stieltjes in A.4.1 (review point 12):** consider adding the $\int W\,dW$ example (left vs right endpoints).
- **Figure 5 (review point 14):** plot against time, not step index, and simulate with steps $\sqrt{\Delta t}$.
- **Local martingale heuristic after Definition A.31 (review point 15).**
- **Typos and notation** (minor list of the review), including writing `It\^o` instead of the broken "It¯o".

To overcome this problem and replace the concept of finite variation, Itō introduced the concept of finite quadratic variation as the following: 
\begin{definition}[Finite Quadratic Variation]
    A semi-martingale $X=(X_t)_{t \in [0,T]}$ is said to have finite quadratic variation if there exists a unique, continuous, non-decreasing process $[X] = ([X]_t)_{t \in [0,T]}$ with $[X]_0 = 0$ such that:
    \begin{equation}
        \lim_{n \to +\infty} \sum_{i=1}^{m_n} |X_{t_i^n} - X_{t_{i-1}^n}|^2 = [X]_{T} 
    \end{equation}
    where the limit holds in probability. Here, $(t_n)_{n \ge 1}$ is a sequence of subdivisions (partitions) of $[0,T]$ defined by:
    \begin{equation*}
        t_n = \{0 = t_0^n < t_1^n < \dots < t_{m_n}^n = T\}
    \end{equation*}
    whose mesh size $|\rho_n| := \max_{1 \le i \le m_n} (t_i^n - t_{i-1}^n)$ satisfies:
    \begin{equation*}
        \lim_{n \to +\infty} |\rho_n| = 0
    \end{equation*}
\end{definition}