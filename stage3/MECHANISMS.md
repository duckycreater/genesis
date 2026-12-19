# Stage 3 mechanisms and novelty review

19 December 2026. Focused literature review at the level of publication records, abstracts and selected sections. The linked work supports the conceptual comparisons. No independent reproduction of those papers, exhaustive priority search or claim of invention. All timings and empirical findings here belong to this repository.

## Predictive equivalence, S01 and S04

For a deterministic process exposed through an observation function y on strings, define the signature of history p by

    R_k(p) = (y(pe) for all suffixes e of length ≤ k).

Equality for every finite continuation is an equivalence relation preserved by appending a symbol. Indeed, R_∞(p)=R_∞(q) implies y(pae)=y(qae) for every e. The classes therefore have well-defined outputs and successor maps. Any deterministic realization needs at least as many reachable states as distinguishable classes. Indistinguishable internal histories need never have different names. A minimal reachable realization is unique up to renaming, while hidden vectors and redundant states are unidentifiable. Finite observed signatures can violate closure or merge distinguishable states.

[Angluin's L*](https://people.eecs.berkeley.edu/~dawnsong/teaching/s10/papers/angluin87.pdf) actively adds prefixes and distinguishing tests using membership and equivalence queries. Our [active control](discovery.py) uses exact breadth-first product equivalence, a privilege unavailable on raw text. [Weiss, Goldberg and Yahav](https://proceedings.mlr.press/v80/weiss18a.html) apply automata learning to recurrent classifiers. [DeepDFA](https://arxiv.org/abs/2408.08622) takes a differentiable probabilistic route to discrete automata. Our passive control uses observed outputs directly. For each candidate depth 0 to 4, form classes for complete rows, choose the most frequent successor per class and input and use self-loops for missing edges. Select by fewest replay errors, then fewest allocated classes, then depth. Matching training observations gives no guarantee on unobserved suffixes.

[Predictive representations of state](https://papers.neurips.cc/paper/1983-predictive-representations-of-state.pdf) use predictions of future tests as state. [Bisimulation metrics](https://arxiv.org/abs/1207.4114) motivate checking future behavior before merging states. Our deterministic equality tests specialize this broad idea. They omit reward metrics, probabilistic coupling and a learned set of core tests. The observed advantage arises when short suffixes distinguish aliases. Complete depth-d trees take 2^(d+1)−1 observations for a binary alphabet. Noise fragments equality classes. The failed 16-state delay case is decisive evidence against unconstrained use.

### Neural state extraction with two alternating partitions

For training endpoint h and final input a, subtract the within-input mean and add the global mean. Cluster the residuals with Euclidean k-means, choosing K in 2…12 by mean silhouette, then compute centers C using the **original** vectors. Let D be cosine nearest-center assignment. With fixed first-layer map F, form the row

    B(i,a) = [D(F_b(F_a(C_i))) for b in the observed alphabet].

Include the actual zero vector as a separate start. Assign a temporary class to each distinct row B. The first transition stores the row ID. The next transition selects its b entry. This is a two-step finite transducer factored by identical successor rows. It permits two different internal codes at alternating positions. The number of intermediate classes is bounded by (K+1)|alphabet|. Comparing all second actions requires (K+1)|alphabet|² evaluations. Clustering and silhouette add distance work, quadratic in sample count for the full silhouette matrix. This partition is sufficient only for the tested second action and chosen decoder. An external assignment of meanings is still needed to report named answers.

The [audit](AUDIT.md) establishes exact recovery on six trained checkpoints. A length-two test was selected after seeing the phase effect. General discovery of a clock period, a reusable program hierarchy or state semantics remains open. Grouping successor rows is established state abstraction. Removing last-input means is a targeted nuisance control that can suppress relevant information when inputs determine state.

## Learned relational memory, S03 and S06

For normalized layer input x_t, a single bias-free projection generates a value v_t, gate g_t and eight logits. Let p_t be their softmax. Soft sets a_t=p_t. Hard uses a one-hot argmax in forward evaluation and the softmax derivative during training. The first address and accumulator are zero. The [memory](memory.py) updates as follows.

    M_t = M_(t−1) + a_(t−1) [v_t,1]ᵀ
    [u_t,c_t] = a_tᵀ M_t
    output_t = v_t + sigmoid(g_t) ⊙ u_t / (1+c_t)

Each value is stored under its predecessor. Expanding M gives weight a_tᵀa_(j−1) on each value v_j through j=t. Including the current token is causal for next-token prediction. The extra denominator unit is a zero-valued prior. Delay is a separate local control, v_t + sigmoid(g_t) ⊙ v_(t−1). Its two-layer receptive field is at most three positions. Exact key overlap is useful for lookup. Commutative accumulation of values makes latest-write semantics difficult within a fixed address. Upper layers can alter addresses based on history. Hard straight-through gradients are biased surrogate gradients.

The closest mechanisms are [fast weight linear attention](https://arxiv.org/abs/2102.11174), [induction heads](https://arxiv.org/abs/2209.11895), [H3](https://arxiv.org/abs/2212.14052), [continuous language caches](https://arxiv.org/abs/1612.04426) and [gated linear attention](https://arxiv.org/abs/2312.06635). Here the key and query functions are tied across adjacent positions, the memory includes its own count and the gate acts on the read. This is a constrained normalized associative memory. No priority is claimed for this combination. The full model uses exactly eight available addresses per layer, so address learning alone cannot establish autonomous cardinality discovery.

For a contiguous valid stream, all writes are known after the projection. Addition is associative and a cumulative sum computes all prefixes. With batch B, length T, dimension d and address width r, the eager training implementation materializes O(BTrd) intermediate elements. Cached inference carries r(d+1)+r numbers per layer and example. The dense implementation still visits all r addresses for Hard. Padding and resets use a serial reference. The timing experiment compares projection fusion, layout, scan, graph capture and routing. Exact-key copying remains a stronger rule on the specialized task. The failure on new key IDs limits claims of reusable relations.

## Continuous uncertainty, S02 and S05

For a symmetric two-state hidden process with flip rate j and independent observation noise e, represent belief by p=P(state=1). Predict p′=j+(1−2j)p. If the observation likelihood under state one is L, update to p′L / [p′L+(1−p′)(1−L)]. For signed observations, the lag-k correlation is (1−2e)²(1−2j)^k for k≥1. Estimate j and e from the first two correlations, assuming positive persistence and e below half. Hard projects at every step, selective projects above .90 confidence and soft retains the posterior. Conditional expectation minimizes squared error. Rounding discards evidence and can lock in an error. The [experiment](stress.py) supplies the process family and tests this established filtering argument. It is neither a learned general-purpose switch nor an identified novel mechanism.

A second control estimates a scalar driven system by least squares before quantizing its state after every update. In a contraction with factor α and no clipping, per-step quantization error bounded by δ gives accumulated error at most δ(1−|α|^t)/(1−|α|). Near-unit retention magnifies small repeated errors. A finite grid can also saturate. A realistic stabilizer should preserve uncertainty and retain the unrounded control in evaluation.

## Other principles screened

| Source and established principle | Explicit computational interpretation and decision |
|---|---|
| [VQ-VAE](https://arxiv.org/abs/1711.00937), discrete representation learning | Choose nearest code vector, update codebook and penalize encoder drift toward the selected vector. We measured conventional k-means quantization and straight-through addresses. No VQ-VAE was trained. Reconstruction geometry can prioritize the last token. |
| [Classical Hopfield attractors](https://pmc.ncbi.nlm.nih.gov/articles/PMC346238/) and [modern Hopfield networks](https://arxiv.org/abs/2008.02217) | For patterns C, the energy ½||h||² − logsumexp(βCh)/β yields a stationary equation h=Cᵀsoftmax(βCh). Iterating it adds retrieval cost. Limitations include spurious or wrong basins. Hard projection was tested, iterative retrieval deferred. |
| [Neural Programmer-Interpreters](https://arxiv.org/abs/1511.06279), [DreamCoder](https://arxiv.org/abs/2006.08381) and [symbolic regression](https://arxiv.org/abs/1905.11481) | Enumerate repeated subprograms, replace only when description length including definitions decreases, and verify against counterexamples. The two-step factorization is far narrower. No library search or autonomous program induction claim. |
| [Slot Attention](https://arxiv.org/abs/2006.15055) and [Kohonen maps](https://doi.org/10.1007/BF00337288) | Normalize assignment across slots, aggregate inputs and refine slots, or move a winning prototype and its neighbors toward each input. Our parallel addresses lack iterative competition and a neighborhood prior. Dynamic graphs exposed weak relational transfer. |
| [Homomorphism AutoEncoder](https://proceedings.mlr.press/v202/keurti23a.html) and [crystal symmetry networks](https://arxiv.org/abs/2211.15420) | Enforce representation composition or project a map onto a known symmetry by averaging transformed inputs and inverse-transformed outputs over a finite group. Unknown operators and many-to-one updates make a prescribed symmetry a poor general assumption. |
| [Chemical reaction network computation](https://arxiv.org/abs/1204.4176) | Abstract updates as x′=x+Sν(x), with nonnegative counts and conserved quantities given by left null vectors of S. Stable discrete outputs in a specified mathematical model offer no guarantee of trainability. No physical implementation attempted. |
| [Mutual information and renormalization](https://arxiv.org/abs/1704.06279) | Compress a block into z by preserving information about a distant context under a rate budget, for example maximize I(z,future)−λI(z,block). Measuring lagged readout is a diagnostic only. Reliable information estimation and multiscale selection remain open. |

**Disposition.** Predictive equivalence survives as a diagnostic, learned address matching as a recall control and posterior preservation as a constraint on future compression. None meets the novelty and generality requirements for a flagship.
