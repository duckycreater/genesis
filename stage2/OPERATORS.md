# What the learned operators preserve

Read with the [decision and experiments](REPORT.md), [original contract](../CONTRACT.md), [model code](../models.py), [new transitions](candidates.py) and [finite dictionaries](dictionary.py). All operator claims below apply to fixed token inputs at the first layer. Later layers receive history-dependent inputs.

## Continuous action

For token g and one four-dimensional block of N, let H(v) = I − 2vvᵀ/(vᵀv) for nonzero v, with H(0) defined as I. Then

    Q_g = H(w_g) H(v_g)
    A_g = ρ_g Q_g                      ρ_g = sigmoid(s_g)
    F_g(h) = A_g h + u_g

HᵀH = I since the normalized outer product is an idempotent projector. Two nonzero normals yield det Q = +1. The orthogonal complement of their span is fixed. A general SO(4) double rotation can move both planes, so a single pair cannot span SO(4). If exactly one normal vanishes the determinant can be negative. Different planes can yield noncommuting products. Even commuting linear factors can have order-sensitive translations.

For tokens i then j, let T(i,j) = j ∘ i in the generator's convention. The exact pair product and the required action law are

    (A_j,u_j) ⋆ (A_i,u_i) = (A_j A_i, A_j u_i + u_j)
    F_j(F_i(h)) = F_T(i,j)(h)

Associativity follows by expanding three factors. It permits parallel scan and guarantees agreement with serial evaluation in exact arithmetic. It gives no equality to the learned map indexed by T(i,j). Identity needs F_e(h)=h, inverse needs F_inv(i)(F_i(h))=h. Multiplication on an augmented vector [h,1] represents this affine semigroup by a matrix with bottom row [0,…,0,1].

**A restriction on N.** For any two trajectories that see the same suffix, their first-layer difference in block b has norm exactly its initial norm times ∏ρ_tb. For a direct sum the largest such product upper-bounds the ratio. If every identity block has scale strictly below one, two distinct points cannot both be fixed by the identity token. The same argument excludes an exact inverse pair on two distinct points for strictly contractive products. Positive recurrent writes can increase total norm while old differences vanish. These statements concern the fixed affine action. Finite precision can round a scale to one. Higher layers and discrete decoders can alter the conclusion for predicted labels.

Let C_i be a representative for state i. Define δ_g(i) = F_g(C_i) − C_T(i,g). With exact token inputs, the deviation follows e_t = A_g e_(t−1) + δ_g(i). Expanding yields the initial error multiplied by the full product plus each action defect multiplied by its remaining suffix. Uniform bounds α < 1 and ε on operator norm and defect give

    ||e_t|| ≤ α^t ||e_0|| + ε (1 − α^t) / (1 − α).

For α=1 the upper bound is ||e_0|| + tε. This is a worst-case bound. Even bounded drift can cross a decision boundary. It does not imply a measured rate of accumulation.

## Discrete repair and its limits

Use cosine-nearest decoding D, with a deterministic first-index tie break. Define M[i,g] = D(F_g(C_i)). If the correct class has strictly higher cosine than every alternative on every transformed prototype, every table cell is correct. Equality of all cells can also be checked directly. Starting from state 0, induction on prefix length proves correctness of repeated lookup for any finite string of these operators. A separate check D(F_g(0))=T(0,g) handles the original zero vector. After each step replacing the state by C_M[i,g] prevents accumulation of within-class drift. This changes the computation and supplies the number and meanings of the states. The proof covers the table decoder alone. Residuals and the remaining neural layer can still misclassify.

The [finite dictionary](dictionary.py) learns one state-to-state matrix per operator. A row distribution evolves as p' = pP_g. A row-softmax parameterization preserves the simplex and is nonexpansive in L1 by the triangle inequality and unit row sums. Products stay stochastic. Row-wise argmax produces deterministic functions whose products are associative under composition. Distinct source rows may collapse to one destination, permitting erasure. Exact inverse laws are appropriate only on the invertible subset. Large confidence or low training loss alone cannot certify any of these tables against ground truth.

## Alternatives, scope and prior art

| Formulation | Implication for this study |
|---|---|
| Group and semigroup actions | Inversion helps reversible tracking. Overwrite is many-to-one, so insisting on a group would exclude the desired action. A transformation monoid with an identity covers both. |
| Lie groups and algebras | For Kᵀ = −K, exp(K)ᵀexp(K)=I and det exp(K)=1. The Cayley transform (I−K)(I+K)⁻¹ is orthogonal but cannot have eigenvalue −1 for finite real skew K. Neither parameterization enforces relationships among token maps. See [Cayley recurrence](https://proceedings.mlr.press/v80/helfrich18a.html) and [exponential parameterization](https://proceedings.mlr.press/v97/lezcano-casado19a.html). |
| Reflections and geometric algebra | In Euclidean geometric algebra, reflection by a unit normal v sends x to −vxv. Two reflections act by the rotor wv and its reverse. This gives the same plane action. [Householder recurrence](https://proceedings.mlr.press/v70/mhammedi17a.html) and [DeltaProduct](https://arxiv.org/abs/2502.10297) already study closely related parameterizations and products. |
| Tensor products | (A⊗B)(C⊗D)=AC⊗BD. Two representations of dimensions m and n can track paired factors in mn coordinates. This can bind roles and values, but growth is multiplicative and deleting a binding needs an update rule. No tensor model was trained here. |
| Typed composition | A monoid is a category with one object. Typed arrows restrict which transformations can compose, and a functor must preserve identity and composition. The experiments use a single state space per task. Cross-type transfer was not tested. |
| Learned action and extraction | [Homomorphism Autoencoder](https://proceedings.mlr.press/v202/keurti23a.html) and [work on representation error](https://proceedings.mlr.press/v282/an26a.html) motivate testing relation defects directly. [Automaton extraction from recurrent networks](https://proceedings.mlr.press/v80/weiss18a/weiss18a.pdf), [DeepDFA](https://ai.sony/publications/deepdfa-automata-learning-through-neural-probabilistic-relaxations) and [neural finite-state models](https://arxiv.org/abs/2609.32447) already address extraction, stochastic relaxation or state separation. Their assumptions and algorithms differ from these probes. |

**Novelty decision.** No mechanism earns a new-architecture claim. This targeted literature review supports comparisons of ideas. It does not establish priority or full implementation equivalence. The empirical result worth replicating is the gap between the continuous trajectory, the decoded action at prototypes and the downstream predictions after state replacement.
