# General theory of finite-horizon reward shaping

## 1. Reset trajectories and reward objectives

Consider a finite-horizon MDP with horizon $H$, a fixed reset state $s_0$, and a finite set of feasible complete reset trajectories $\mathcal T$. Finite state and action spaces with a fixed transition reward suffice for finiteness. Include elapsed time and any reward-relevant history in the state when needed for the Markov property. Each trajectory $\tau$ ends after $T(\tau)\le H$ transitions, at termination or at a cutoff. The analysis optimizes individual trajectories. In a deterministic MDP a maximizing trajectory can be realized by a policy from reset. In a stochastic MDP the trajectory optimum can exceed the best expected policy return.

Let $r_c=r_0+cF$, with original reward $r_0$, unscaled shaping reward $F$, and coefficient $c\ge 0$. For fixed discount $0<\gamma\le1$, index rewards by action number $t$, with the first reward receiving weight one.

$$
A_\gamma(\tau)=\sum_{t=1}^{T}\gamma^{t-1}r_{0,t},
\qquad B_\gamma(\tau)=\sum_{t=1}^{T}\gamma^{t-1}F_t,
\qquad J_{c,\gamma}(\tau)=A_\gamma(\tau)+c B_\gamma(\tau).
$$

Write $\mathcal O_\gamma(c)=\operatorname{arg\,max}_{\tau\in\mathcal T}J_{c,\gamma}(\tau)$ for the complete set of maximizing trajectories, including ties. In the time-penalized sparse model, the only original reward is paid on successful completion at action $T$. Its amount is $R(1-\beta T/H)$, where $R>0$ is the nominal success reward and $\beta$ is the time-penalty parameter. An unsuccessful trajectory has original return zero. Results that need strictly positive and strictly decreasing success rewards can use $0<\beta<1$.

## 2. Potential differences

Assume the shaping rule is $F_t=\Phi(s_t)-\Phi(s_{t-1})$, with a common reset potential and a consistent endpoint convention. If the reward uses a special potential at termination, interpret $s_T$ as an endpoint copy carrying that potential. At $\gamma=1$, cancellation of adjacent terms gives $B_1(\tau)=\Phi(s_T)-\Phi(s_0)$.

Suppose a success is feasible, the best successful sparse return is positive, and failures have zero sparse return. Assume that all successes have the same endpoint potential $K$ and every unsuccessful endpoint has potential at most $K$. Then for every $c\ge 0$, $\mathcal O_1(c)=\mathcal O_1(0)$. Every success receives the same shift $c(K-\Phi(s_0))$, so every comparison and tie among successes is preserved. Each failure receives a shift at most this large and starts strictly below the best success. Thus a failure cannot enter the optimum. These conditions apply to both termination and cutoff endpoints.

For $0<\gamma<1$, collecting the coefficient of each intermediate potential gives

$$
B_\gamma(\tau)=-\Phi(s_0)+\gamma^{T-1}\Phi(s_T)
 +(1-\gamma)\sum_{t=1}^{T-1}\gamma^{t-1}\Phi(s_t).
$$

Even when all success endpoints have potential zero, intermediate states can change the shift. A common nonzero success endpoint can also give different shifts at different lengths. The undiscounted invariance proof therefore does not imply discounted invariance for this rule. Standard discounted potential-based shaping uses $F_t=\gamma\Phi(s_t)-\Phi(s_{t-1})$. Its discounted sum is $-\Phi(s_0)+\gamma^T\Phi(s_T)$. With zero potential at every evaluated endpoint, that rule gives a common shift for every trajectory.

## 3. Pairwise critical coefficient

For two fixed trajectories $i,j$, use the sign convention $\Delta A_\gamma=A_\gamma(i)-A_\gamma(j)$ and $\Delta B_\gamma=B_\gamma(j)-B_\gamma(i)$. Then $J_{c,\gamma}(j)-J_{c,\gamma}(i)=c\Delta B_\gamma-\Delta A_\gamma$. If $\Delta B_\gamma\ne0$, equality occurs at

$$
c^*(\gamma)=\frac{\Delta A_\gamma}{\Delta B_\gamma}.
$$

A negative intersection lies outside the coefficient domain. With equal slopes, the trajectory with the higher intercept wins everywhere, and equal intercepts give coincident lines. When both differences are positive, $i$ wins below the threshold, $j$ wins above it, and both tie at equality. A pairwise intersection is a global breakpoint only when distinct slopes tie on the optimal value envelope at an interior coefficient.

For two successful trajectories under the time-penalized model at $\gamma=1$, set $\Delta T=T_j-T_i$. Substituting the sparse returns gives

$$
c^*(1)=\frac{R\beta\,\Delta T}{H\,\Delta B_1}.
$$

For a longer trajectory with a positive shaping gain, the threshold increases with the nominal reward, time penalty and extra action count. It decreases with the horizon and the additional shaping return, holding the other inputs fixed. Changing the horizon in an MDP can also change which trajectories are feasible.

## 4. Semantic events

Assume fixed object identities and a fixed match classification for the episode. Define $n_f,n_p$ as the counts of paid first encounters with full and partial matches. Initialize the encounter history with any object already faced at reset, without payment. On later transitions a facing bonus is eligible only for an identity absent from the prior history. Picking up or dropping an object preserves its identity and encounter history. Let $m_p,m_n$ count successful partial-match and nonmatch pickups, and let $d_w$ count successful drops of wrong objects. Pickup and drop counts are event-based and can include repeated manipulation of the same object. All counts exclude events on environment-terminated transitions. A cutoff alone does not suppress the final transition's shaping.

With full and partial encounter bonuses $b_f,b_p$, partial and nonmatch pickup penalty magnitudes $p_p,p_n$, and wrong-object drop bonus $b_d$, the undiscounted shaping return is

$$
B_1=b_f n_f+b_p n_p-p_p m_p-p_n m_n+b_d d_w.
$$

Let each event-count difference be the count on $j$ minus the count on $i$. For two undiscounted successes where $j$ is longer and has a positive net semantic gain, the threshold is

$$
c^*(1)=
\frac{R\beta\,\Delta T}
 {H\bigl(b_f\Delta n_f+b_p\Delta n_p-p_p\Delta m_p-p_n\Delta m_n+b_d\Delta d_w\bigr)}.
$$

If the only event difference is one additional paid full encounter, the denominator is $H b_f$. For one additional paid partial encounter, it is $H b_p$. These cases require a positive corresponding bonus. If the partial encounter comes with an additional partial pickup and wrong-object drop, the net gain is $b_p-p_p+b_d$, so the encounter alone need not determine the threshold.

## 5. Discount sensitivity

For a fixed trajectory, let $E(\tau)$ be its paid semantic events after applying encounter eligibility and terminal suppression. Write $t_e$ for an event's action number and $w_e$ for its signed reward, drawn from $b_f,b_p,-p_p,-p_n,b_d$. Multiple events on one transition contribute separately. Then

$$
B_\gamma(\tau)=\sum_{e\in E(\tau)}w_e\gamma^{t_e-1},
qquad
B_\gamma'(\tau)=\sum_{e\in E(\tau):\,t_e>1}(t_e-1)w_e\gamma^{t_e-2}.
$$

For a success, $A_\gamma(\tau)=R(1-\beta T/H)\gamma^{T-1}$ and $A_\gamma'(\tau)=(T-1)A_\gamma(\tau)/\gamma$. Both are zero for failure. Subtract the corresponding quantities with the sign convention in Section 3. For fixed trajectories on an interval with $\Delta B_\gamma\ne0$, differentiating the pairwise threshold gives

$$
\frac{dc^*}{d\gamma}
=\frac{\Delta A_\gamma'\Delta B_\gamma-\Delta A_\gamma\Delta B_\gamma'}
 {(\Delta B_\gamma)^2}.
$$

Where $c^*(\gamma)>0$, the equivalent logarithmic sensitivity is

$$
\frac{d\log c^*}{d\log\gamma}
=\gamma\left(\frac{\Delta A_\gamma'}{\Delta A_\gamma}
             -\frac{\Delta B_\gamma'}{\Delta B_\gamma}\right).
$$

This is a difference of relative sensitivities. Sparse success timing and signed semantic events both enter, and the formula supplies no universal sign. A fixed pair ceasing to support the global envelope can also change which pair determines a global breakpoint.

## 6. Global coefficient regimes and ties

Fix $\gamma$ and abbreviate $A_\gamma,B_\gamma$ by $A,B$. The finite family of trajectory lines gives $V(c)=\max_{\tau\in\mathcal T}[A(\tau)+cB(\tau)]$. The maximum of finitely many continuous functions is continuous. For any two coefficients and any convex combination of them, each line's value at the combination is bounded above by the same combination of the two maxima. Taking the maximum over lines gives convexity. Between intersections of distinct lines their ordering is constant, so $V$ is affine there. Coincident lines can represent multiple trajectories throughout an interval.

Equivalently, maximize the linear functional with weights $(1,c)$ over the convex hull of attainable return pairs $(A,B)$. For $c>0$, both weights are positive, so an optimal pair is Pareto-optimal and supported by those weights. At $c=0$, sparse-optimal pairs with smaller $B$ can tie. A face of the hull may contain convex combinations that are unattainable by individual trajectories. Pareto-efficient pairs can also lie off the supported envelope.

Extend the same maximum of affine functions to real $c$ to describe its subdifferential. At a coefficient with active slopes, lines strictly below the maximum stay below in a sufficiently small neighborhood by finiteness. Moving left selects the smallest active slope, and moving right selects the largest. The convex subdifferential is the interval between these slopes. A global breakpoint at an interior coefficient has unequal one-sided slopes. Ties between coincident lines do not produce a kink. At $c=0$, the right derivative gives the largest sparse-optimal shaping return and the full tie set can contain smaller slopes.

For $0\le c_i<c_j$, choose any $\tau_i\in\mathcal O_\gamma(c_i)$ and $\tau_j\in\mathcal O_\gamma(c_j)$. Optimality under each coefficient gives

$$
c_i[B(\tau_j)-B(\tau_i)]
\le A(\tau_i)-A(\tau_j)
\le c_j[B(\tau_j)-B(\tau_i)].
$$

The inequalities require $B(\tau_j)\ge B(\tau_i)$, and nonnegativity of $c_i$ then implies $A(\tau_i)\ge A(\tau_j)$. This ordering holds across strictly increasing coefficients for every choice from the two tie sets. At one coefficient, optimal trajectories can have different components. If both optima succeed and sparse return at the fixed discount is strictly decreasing with successful length, then $T_j\ge T_i$. For example, strictly decreasing positive success payments retain this property under $0<\gamma\le1$.

## 7. Task and directed cross-reward regret

At fixed $\gamma$, let $A_\gamma^*=\max_{\tau}A_\gamma(\tau)$. For a shaped optimum $\tau\in\mathcal O_\gamma(c)$, reward-induced task regret is $A_\gamma^*-A_\gamma(\tau)$. Its tie-aware bounds are $A_\gamma^*-\max_{\mathcal O_\gamma(c)}A_\gamma$ and $A_\gamma^*-\min_{\mathcal O_\gamma(c)}A_\gamma$. The interval records extrema, and the achievable regrets may be discrete. If the sparse optimum and the selected shaped optimum are successful at $\gamma=1$ with strictly decreasing time-penalized rewards, this regret is

$$
\mathcal R_{\mathrm{task}}(c;\tau)=\frac{R\beta}{H}(T(\tau)-T_0^*),
$$

where $T_0^*$ is the shortest successful length. A failure incurs the full sparse optimum. Section 6 gives nondecreasing task regret across increasing coefficients for any tie selections when the task comparator uses the optimization discount. Each open affine regime has a single active return pair, so regret is constant there. A breakpoint or the boundary $c=0$ can admit additional values. When evaluating at a different discount, define regret using that discount's sparse optimum and the same selected trajectory. The general monotonicity proof applies directly only to the sparse component used in optimization.

For arbitrary objectives $J_i,J_j$ on a common trajectory set with attained optima, let $V_j^*=\max_{\tau} J_j(\tau)$ and $\mathcal O_i=\operatorname{arg\,max}_{\tau} J_i(\tau)$. For $\tau_i\in\mathcal O_i$, directed regret is

$$
\mathcal R(i\to j;\tau_i)=V_j^*-J_j(\tau_i).
$$

Report ties by the bounds $[V_j^*-\max_{\mathcal O_i}J_j, V_j^*-\min_{\mathcal O_i}J_j]$. The reverse direction uses the other optimum set and objective.

For two coefficients of the same shaping function at the same discount, choose a pair of optimal witnesses $\tau_i,\tau_j$ and use the differences from Section 3. Substitution yields

$$
\begin{aligned}
\mathcal R(i\to j;\tau_i)&=c_j\Delta B_\gamma-\Delta A_\gamma,\\
\mathcal R(j\to i;\tau_j)&=\Delta A_\gamma-c_i\Delta B_\gamma,\\
\mathcal R(i\to j;\tau_i)+\mathcal R(j\to i;\tau_j)&=(c_j-c_i)\Delta B_\gamma.
\end{aligned}
$$

Each direction is nonnegative by optimality. The identity holds for the same chosen witness pair throughout. If either source has ties, the directional bounds can be obtained by varying witnesses over their source optimum sets.

## Experimental applications

The accompanying findings instantiate these propositions with the experiment's parameters, certified trajectories, and learning measurements. [Final findings](final_findings.md)
