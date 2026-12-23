# 1. Introduction

Many tabular prediction problems in education and medicine are dominated by yes/no indicators: whether a student receives family support, takes paid classes or attends seminars; whether a patient reports weight gain, excessive thirst or blurred vision. A recurring idea is to *fuse* a group of such indicators into a single graded score before classification, on the argument that a graded variable is "richer" than several binary ones. Fatima and Khushal [@fatima2026] recently proposed such a scheme under the name *fuzzy three-valued and four-valued logic*: three (or four) binary features are replaced by one value in $[0,1]$ that depends on how many of them are present, and the result is passed to classical and quantum classifiers. On a 145-student dataset they report that this fusion raises the accuracy of a support vector machine and of a $k$-nearest-neighbour classifier from 0.65 to 0.99, that the combination with quantum machine learning ("FQML") "consistently achieves the highest accuracy", and that the approach shows a "clear quantum advantage". The same construction underlies a line of work on medical data by the same group [@khushal2024; @khushal2025fqml].

Claims of this size deserve scrutiny for three reasons. First, replacing several features by a function of them cannot add information about the outcome; any gain must come from somewhere else. Second, the reported gain was measured with accuracy from a single 70:30 split of 145 observations, a regime in which optimistic bias is well documented [@vabalas2019; @kapoor2023]. Third, quantum kernel classifiers rarely outperform tuned classical baselines on small tabular problems when benchmarked carefully [@bowles2024], so a quantum advantage on 145 rows and four qubits would be remarkable.

This paper asks three questions. *What does count-based fusion compute, mathematically?* *Can the published evidence for it be reproduced?* *If a group of binary indicators is to be fused, what is a principled way to do it, and does it help?* Our answers form the three contributions of the paper.

1. **A capacity-theoretic characterisation (Section 3).** We show that count-based fusion is the Choquet integral with respect to a *symmetric* capacity, that is, an ordered weighted average. The published "three-valued" rule is the OWA operator with weights $(\tfrac14,\tfrac12,\tfrac14)$, a 3-additive capacity whose pairwise interaction index is exactly zero; the "four-valued" rule is the arithmetic mean. Symmetry forces every indicator to have the same Shapley importance and every pair the same interaction index, whatever the data say, and by the data-processing inequality no such rule can raise the information available about the outcome. These results are elementary consequences of classical aggregation theory; their value lies in what they imply for a method presented as a new logic.

2. **A controlled re-evaluation (Section 5).** We trace the data used in [@fatima2026] to a public derivative of the UCI *Higher Education Students Performance Evaluation* dataset and show, row by row, that seven of its columns are exact recodings of *different* variables of the original (for example, the column labelled "Attendance" is the mode of transport to the university) and that its grade scale is reversed. Independently of this, the published accuracies cannot be reproduced: under every reading of the undefined pass/fail target, fusion changes mean hold-out accuracy by between {{rep.gain_min}} and {{rep.gain_max}}, the value 0.99 exceeds the largest accuracy any deterministic function of the fused features can attain on the sample ({{rep.ceiling_max_fused3v}}), and 0.99 is not an attainable accuracy on a 43- or 44-observation test set.

3. **Learned capacity fusion and its honest evaluation (Sections 4 and 6).** We replace the fixed lookup by capacities *learned from data* within a nested hierarchy — symmetric, additive, 2-additive and general — using a formulation in which the 2-additive Choquet integral is a logistic regression with non-negative coefficients on a dictionary of minima and maxima. The model returns Shapley importances and pairwise interaction indices with bootstrap intervals. We evaluate the whole ladder, together with tuned classical baselines and quantum fidelity kernels, on five datasets under repeated nested cross-validation with imbalance-aware metrics and resampling-corrected tests, and then, under a plan fixed in advance, on {{ou.n}} registrations of the Open University Learning Analytics Dataset, where sample size no longer limits what can be detected.

The empirical picture is reported without embellishment. Count-based fusion never improved on the raw indicators and lowered AUROC by up to {{abs.count_loss_max}}; learning the count profile changed nothing; allowing unequal weights restored the performance of plain logistic regression; pairwise interactions gave no detectable gain, and none of {{cap.inter.total}} estimated interaction indices could be distinguished from zero; quantum fidelity kernels, simulated with up to 16 qubits, never outperformed a radial-basis kernel. The large-sample test confirmed these conclusions: there, interactions are detectable, yet they change AUROC by less than 0.001. Learned capacities proved useful as an interpretable test of the equal-importance assumption, not as a route to higher accuracy. We regard this negative result as the main message for practice: on the evidence available, the gains attributed to fuzzy multi-valued fusion and to its quantum extension do not exist.

# 2. Related work

**Capacities and the Choquet integral.** Non-additive measures (capacities, fuzzy measures) and the Choquet integral [@choquet1954; @sugeno1974; @murofushi1989] generalise the weighted mean by assigning a weight to every *coalition* of criteria; see [@grabisch2009book; @beliakov2007; @grabisch2010] for surveys. Ordered weighted averages [@yager1988] are the Choquet integrals with respect to symmetric capacities [@grabisch1996; @fodor1995]. The Shapley value [@shapley1953] and the interaction index of Murofushi and Soneda [@murofushi1993] summarise the importance of single criteria and the synergy or redundancy of pairs [@marichal2000]; $k$-additive capacities [@grabisch1997] restrict interactions to coalitions of at most $k$ criteria and reduce the number of parameters from $2^n-2$ to polynomial.

**Learning capacities for classification.** Choquistic regression [@tehrani2012] replaces the linear predictor of logistic regression by a Choquet integral, with efficient variants for the 2-additive case [@hullermeier2013]. Neural formulations learn hierarchical or layered Choquet integrals by back-propagation [@bresson2020; @islam2020chimp]; recent work uses 2-additive games to parameterise logistic regression [@pelegrina2025], to approximate Shapley explanations [@pelegrina2023] and to weight feature subsets in distance-based learning [@theerens2025]. In education the Choquet integral has been used to aggregate assessment criteria [@shieh2009; @sulku2019], but, to our knowledge, not to study what a published indicator-fusion rule assumes, nor in combination with quantum kernels.

**Quantum kernels and their evaluation.** Quantum feature maps embed data in the state space of a quantum register, and the squared state overlap serves as a kernel for a support vector machine [@havlicek2019; @schuld2019]. Whether such kernels can outperform classical ones depends on the geometry of the data [@huang2021] and on their inductive bias [@kubler2021]; with many qubits kernel values concentrate exponentially [@thanasilp2024], which a bandwidth parameter mitigates [@shaydulin2022; @canatar2023] at the price of making the kernel resemble a classical low-order polynomial kernel [@floreza2025]. Large benchmarks find that classical models generally match or beat quantum ones on small datasets [@bowles2024], and several authors caution against framing progress as "advantage" [@schuld2022; @cerezo2022]. Fuzzy–quantum hybrids include fuzzy-membership quantum support vector machines [@huangqfsvm2023] and quantum-circuit fuzzy neural networks [@hqfnn2025]; applications of quantum learning to educational data have so far reported no accuracy advantage [@ramospulido2025].

**Leakage, small samples and data provenance.** Leakage — the use of information that would not be available at prediction time, including preprocessing or feature selection performed before the train/test split — is a leading cause of irreproducible results in machine-learning-based science [@kaufman2012; @kapoor2023]. With small samples, model selection outside a nested design inflates performance estimates [@varma2006; @cawley2010; @vabalas2019]. Resampled estimates are correlated, which standard tests ignore [@nadeau2003; @bouckaert2004; @benavoli2017]. Under class imbalance, accuracy is uninformative and metrics such as the Matthews correlation coefficient and precision–recall summaries are preferable [@chicco2020; @saito2015]. Finally, benchmark data themselves may be wrong: label errors are pervasive in standard test sets [@northcutt2021], and a recent audit found that two widely used Kaggle health datasets with undocumented provenance underlie 125 published clinical prediction models [@gibson2026], which motivates dataset documentation [@gebru2021]. Our provenance audit adds a documented case from educational data mining [@romero2020].

# 3. Count-based fusion as a Choquet integral

## 3.1 Preliminaries

Let $N=\{1,\dots,n\}$ index a group of indicators. A *capacity* is a set function $\mu:2^N\to[0,1]$ with $\mu(\emptyset)=0$, $\mu(N)=1$ and $\mu(A)\le\mu(B)$ whenever $A\subseteq B$. The *Choquet integral* of $x\in[0,1]^n$ with respect to $\mu$ is

$$C_\mu(x)=\sum_{k=1}^{n}\bigl(x_{(k)}-x_{(k-1)}\bigr)\,\mu\bigl(A_{(k)}\bigr),\qquad x_{(0)}=0,\qquad (1)$$

where $x_{(1)}\le\dots\le x_{(n)}$ is the increasing rearrangement of $x$ and $A_{(k)}=\{(k),\dots,(n)\}$ collects the indices of the $n-k+1$ largest components. The *Möbius transform* $m(A)=\sum_{B\subseteq A}(-1)^{|A\setminus B|}\mu(B)$ gives the equivalent form $C_\mu(x)=\sum_{A\neq\emptyset}m(A)\min_{i\in A}x_i$. A capacity is *additive* if $\mu(A)=\sum_{i\in A}\mu(\{i\})$, *$k$-additive* if $m(A)=0$ for all $|A|>k$ [@grabisch1997], and *symmetric* if $\mu(A)$ depends only on $|A|$. The *Shapley value* of indicator $i$ and the *interaction index* of the pair $\{i,j\}$ are

$$\phi_i=\sum_{A\subseteq N\setminus\{i\}}\frac{(n-|A|-1)!\,|A|!}{n!}\bigl[\mu(A\cup\{i\})-\mu(A)\bigr],\qquad (2)$$

$$I_{ij}=\sum_{A\subseteq N\setminus\{i,j\}}\frac{(n-|A|-2)!\,|A|!}{(n-1)!}\bigl[\mu(A\cup\{i,j\})-\mu(A\cup\{i\})-\mu(A\cup\{j\})+\mu(A)\bigr].\qquad (3)$$

The Shapley values are non-negative and sum to one; $I_{ij}>0$ indicates complementarity (the two indicators matter more together), $I_{ij}<0$ redundancy. An *ordered weighted average* with weights $w\ge 0$, $\sum_k w_k=1$, is $\mathrm{OWA}_w(x)=\sum_k w_k x_{(k)}$ [@yager1988].

**Definition 1 (count-based fusion).** Let $\varphi:\{0,\dots,n\}\to[0,1]$ be non-decreasing with $\varphi(0)=0$ and $\varphi(n)=1$. The count-based fusion of $x\in\{0,1\}^n$ is $F_\varphi(x)=\varphi(|x|)$, where $|x|=\sum_i x_i$.

The "fuzzy three-valued logic" of [@fatima2026] (their Tables 5 and 6) is $F_{\varphi_3}$ with $n=3$ and $\varphi_3=(0,\tfrac14,\tfrac34,1)$; their "fuzzy four-valued logic" (Section 3.5 and Table 8) is $F_{\varphi_4}$ with $n=4$ and $\varphi_4(s)=s/4$.

## 3.2 Results

**Proposition 1 (binary restriction).** For every capacity $\mu$ and every $A\subseteq N$, $C_\mu(\mathbf 1_A)=\mu(A)$. Conversely, every non-decreasing $F:\{0,1\}^n\to[0,1]$ with $F(\mathbf 0)=0$ and $F(\mathbf 1)=1$ coincides on $\{0,1\}^n$ with the Choquet integral with respect to the unique capacity $\mu_F(A)=F(\mathbf 1_A)$.

*Proof.* Let $a=|A|$. The increasing rearrangement of $\mathbf 1_A$ consists of $n-a$ zeros followed by $a$ ones, so the only non-zero increment in (1) occurs at $k=n-a+1$, where it equals one and $A_{(k)}=A$; hence $C_\mu(\mathbf 1_A)=\mu(A)$. For the converse, $\mu_F$ is a capacity because $F$ is monotone and normalised, and $C_{\mu_F}(\mathbf 1_A)=\mu_F(A)=F(\mathbf 1_A)$. If $C_\nu=F$ on the vertices for a capacity $\nu$, then $\nu(A)=C_\nu(\mathbf 1_A)=F(\mathbf 1_A)$, so $\nu=\mu_F$. $\square$

Proposition 1 restates the fact that the Choquet integral is the Lovász extension of its capacity [@lovasz1983]. Its consequence here is that *every* monotone rule for fusing binary indicators is a Choquet integral; rules differ only in the capacity they use.

**Proposition 2 (count-based fusion is a symmetric Choquet integral, i.e. an OWA).** $F_\varphi$ is the restriction to $\{0,1\}^n$ of the Choquet integral with respect to the symmetric capacity $\mu_\varphi(A)=\varphi(|A|)$, and on $[0,1]^n$ this integral is the ordered weighted average with weights

$$w_k=\varphi(n-k+1)-\varphi(n-k),\qquad k=1,\dots,n.\qquad (4)$$

Conversely, a monotone fusion rule on $\{0,1\}^n$ is count-based if and only if its capacity is symmetric.

*Proof.* By Proposition 1, $C_{\mu_\varphi}(\mathbf 1_A)=\varphi(|A|)=F_\varphi(\mathbf 1_A)$. For general $x$, $|A_{(k)}|=n-k+1$, so (1) gives $C_{\mu_\varphi}(x)=\sum_k(x_{(k)}-x_{(k-1)})\varphi(n-k+1)$, and summation by parts with $\varphi(0)=0$ yields $\sum_k x_{(k)}[\varphi(n-k+1)-\varphi(n-k)]$. The converse is immediate from Proposition 1: $F(\mathbf 1_A)$ depends only on $|A|$ exactly when $\mu_F$ does. The equivalence between symmetric capacities and OWA operators is classical [@grabisch1996; @fodor1995]. $\square$

**Proposition 3 (what symmetry rules out).** Let $\mu_\varphi$ be symmetric and write $\Delta^t\varphi(0)=\sum_{j=0}^{t}(-1)^{t-j}\binom{t}{j}\varphi(j)$ for the $t$-th forward difference of $\varphi$ at zero. Then:

(i) $\phi_i=1/n$ for every $i$;

(ii) all pairs share one interaction index, $I_{ij}=\dfrac{w_1-w_n}{n-1}$, with $w$ as in (4);

(iii) $m(T)=\Delta^{|T|}\varphi(0)$ for every $T\neq\emptyset$; consequently $\mu_\varphi$ is $k$-additive if and only if $\varphi$ agrees on $\{0,\dots,n\}$ with a polynomial of degree at most $k$, and the only capacity that is both symmetric and additive is the uniform capacity $\mu(A)=|A|/n$.

*Proof.* (i) Formula (2) is invariant under permutations of $N$ when $\mu$ is symmetric, so all $\phi_i$ are equal, and they sum to $\mu(N)=1$. (ii) In (3) the bracket depends on $A$ only through $s=|A|$ and equals $\Delta^2\varphi(s)=\varphi(s+2)-2\varphi(s+1)+\varphi(s)$. There are $\binom{n-2}{s}$ sets of size $s$, and $\binom{n-2}{s}(n-s-2)!\,s!/(n-1)!=1/(n-1)$, so $I_{ij}=\frac1{n-1}\sum_{s=0}^{n-2}\Delta^2\varphi(s)$, which telescopes to $\frac1{n-1}\{[\varphi(n)-\varphi(n-1)]-[\varphi(1)-\varphi(0)]\}=(w_1-w_n)/(n-1)$. (iii) $m(T)=\sum_{B\subseteq T}(-1)^{|T|-|B|}\varphi(|B|)=\sum_{j}(-1)^{t-j}\binom tj\varphi(j)$ with $t=|T|$. By Newton's forward-difference formula $\varphi(s)=\sum_{t}\binom st\Delta^t\varphi(0)$, so the differences of order greater than $k$ vanish exactly when $\varphi$ is a polynomial of degree at most $k$ on $\{0,\dots,n\}$; for $k=1$ normalisation leaves $\varphi(s)=s/n$. $\square$

**Corollary 1 (the published rules).** (a) The "three-valued" rule $\varphi_3=(0,\tfrac14,\tfrac34,1)$ is the OWA operator with weights $(\tfrac14,\tfrac12,\tfrac14)$. Its Möbius masses are $\tfrac14$ on singletons, $\tfrac14$ on pairs and $-\tfrac12$ on the full set, so it is 3-additive and *not* 2-additive; its Shapley values are $\tfrac13$ each and its interaction index is $I_{ij}=0$ for every pair. (b) The "four-valued" rule $\varphi_4(s)=s/4$ is the arithmetic mean of the four indicators: the uniform, additive capacity, with Shapley values $\tfrac14$ and no interaction. (c) Table 8 of [@fatima2026] as printed assigns 0.75 to the configuration $(1,0,1,0)$, whereas the text assigns 0.5 to every configuration with two indicators present; taken literally, the printed table is a monotone but non-symmetric capacity with Shapley values $(0.271,0.229,0.271,0.229)$.

*Proof.* Apply Propositions 2 and 3: for $\varphi_3$, $\Delta^1\varphi(0)=\tfrac14$, $\Delta^2\varphi(0)=\tfrac34-\tfrac24=\tfrac14$, $\Delta^3\varphi(0)=1-\tfrac94+\tfrac34=-\tfrac12$, and $I_{ij}=(w_1-w_3)/2=0$; for $\varphi_4$ all differences of order two or more vanish. Part (c) is a direct computation. $\square$

The corollary has a practical reading. Under either published rule the three or four fused indicators are *assumed* to be equally important and to have no pairwise interaction on average; the rule has no free parameter, so these assumptions are never confronted with data. The "four-valued logic" is the proportion of indicators present.

**Proposition 4 (fusion cannot add information).** Let $(X,Z,Y)$ be jointly distributed with $X\in\{0,1\}^n$, covariates $Z$ and outcome $Y$, and let $T=g(X)$ for any function $g$. Then $I(T,Z;Y)\le I(X,Z;Y)$, and the Bayes risk for 0–1 loss satisfies $R^*(T,Z)\ge R^*(X,Z)$. Equality holds in the first inequality if and only if $Y$ is conditionally independent of $X$ given $(T,Z)$. The same inequalities hold for the empirical distribution of a sample; in particular the *plug-in ceiling* — the largest accuracy any deterministic function of the given features attains on the sample — cannot increase under fusion.

*Proof.* $Y\to(X,Z)\to(T,Z)$ is a Markov chain, so the first statement is the data-processing inequality [@cover2006]. Every classifier $h(T,Z)=h(g(X),Z)$ is a classifier of $(X,Z)$, so minimising over the smaller class cannot give a smaller risk. Both arguments apply verbatim to the empirical measure. $\square$

Fusion can therefore help only through *estimation*: by reducing the number of cells or parameters it can lower variance at the price of bias. It cannot "extract deeper information" from binary variables, as claimed in [@fatima2026]. Whether the trade is favourable is an empirical question, which Section 6 addresses.

**Proposition 5 (the 2-additive Choquet integral as a non-negative dictionary).** For $x\in[0,1]^n$ let

$$G(x)=\sum_{i}r_i\,x_i+\sum_{i<j}p_{ij}\,(x_i\wedge x_j)+\sum_{i<j}q_{ij}\,(x_i\vee x_j),\qquad r,p,q\ge 0,\qquad (5)$$

with $\gamma=\sum_i r_i+\sum_{i<j}(p_{ij}+q_{ij})>0$. Then $G=\gamma\,C_\mu$ for the 2-additive capacity $\mu$ with Möbius masses

$$m_i=\frac{1}{\gamma}\Bigl(r_i+\sum_{j\neq i}q_{ij}\Bigr),\qquad m_{ij}=\frac{p_{ij}-q_{ij}}{\gamma},\qquad (6)$$

and conversely every 2-additive capacity arises in this way. Its Shapley values and interaction indices are $\phi_i=m_i+\tfrac12\sum_{j\ne i}m_{ij}$ and $I_{ij}=m_{ij}$.

*Proof.* Each atom is the Choquet integral of a capacity: $x_i$ of $\mathbf 1[i\in A]$, $x_i\wedge x_j$ of $\mathbf 1[\{i,j\}\subseteq A]$ and $x_i\vee x_j$ of $\mathbf 1[A\cap\{i,j\}\ne\emptyset]$. The Choquet integral is linear in the capacity, non-negative combinations of monotone set functions are monotone, and $G(\mathbf 1)=\gamma$, so $G/\gamma$ is a Choquet integral; substituting $x_i\vee x_j=x_i+x_j-x_i\wedge x_j$ gives (6), which vanishes on sets of more than two elements. Conversely, a 2-additive set function is monotone if and only if $m_i+\sum_{j\in K}m_{ij}\ge0$ for all $i$ and $K\subseteq N\setminus\{i\}$ [@grabisch1997]; the binding choice of $K$ collects the negative $m_{ij}$, so $r_i=\gamma(m_i-\sum_{j}m_{ij}^-)\ge0$, and with $p_{ij}=\gamma m_{ij}^+$, $q_{ij}=\gamma m_{ij}^-$ the function (5) reproduces $\gamma C_\mu$. The read-out formulas follow from the Möbius forms of (2) and (3). $\square$

The decomposition is due to Grabisch [@grabisch1997]; we use it as an estimation device (Section 4). On binary inputs $x_i\wedge x_j=x_ix_j$, so a 2-additive fusion is a quadratic pseudo-Boolean function with a monotonicity constraint.

**Remark 1 (a hierarchy of fusion rules).** Propositions 1–3 arrange fusion rules in nested classes (Figure 1): the uniform capacity (no parameter); symmetric capacities ($n-1$ parameters; learned OWA); additive capacities ($n-1$ parameters; a weighted mean); 2-additive capacities ($\tfrac{n(n+1)}2-1$ parameters); general capacities ($2^n-2$ parameters). Symmetric and additive capacities intersect only in the uniform one, and by Corollary 1(a) the published three-valued rule lies outside the 2-additive class. A comparison that is fair to the published rule must therefore include a *learned symmetric* class, which contains both published rules, alongside the additive and 2-additive classes.

![**Figure 1.** Fusion rules for binary indicators as classes of capacities. Count-based ("fuzzy multi-valued") fusion occupies the two shaded classes; an arrow means "is contained in". Diagram drawn with plotting code written with the assistance of a generative AI tool (Section 6.3).](figures/fig1_hierarchy.png){width=6.2in}

**Remark 2 (quantum kernels on fused or binary inputs).** The fidelity kernel of a $d$-qubit feature map is $k(x,x')=\operatorname{tr}[\rho(x)\rho(x')]$, an inner product in the real $4^d$-dimensional space of Hermitian operators [@schuld2019]. Fusion is advocated in [@fatima2026] partly because it reduces the number of qubits; in their configuration $d=4$, so the "quantum" kernel is a classical kernel with an explicit 256-dimensional feature map, evaluated on a domain of at most $4\times3\times3\times2=72$ distinct inputs. More generally, binary indicators live on a finite domain, on which any kernel with a non-singular Gram matrix can represent every function; quantum and classical kernels then differ only in inductive bias, not in expressive power. The property that makes fusion attractive for near-term hardware is the same property that rules out a quantum advantage.

All statements of this section were verified numerically, exhaustively on $\{0,1\}^n$ for $n\le7$ and on random capacities and inputs otherwise (script `04_verify_theory.py`; {{theory.n_checks}} of {{theory.n_checks}} checks pass).

# 4. Learned capacity fusion

## 4.1 Model

Let $x\in\{0,1\}^n$ be the indicator group, $z\in\mathbb R^p$ further covariates and $y\in\{0,1\}$ the outcome. We model

$$\operatorname{logit}\Pr(y=1\mid x,z)=\alpha+\gamma\,C_\mu(\tilde x)+\theta^\top z,\qquad \gamma\ge0,\qquad (7)$$

where $\mu$ ranges over one of the classes of Remark 1 and $\tilde x$ is $x$ after *orientation*: indicator $i$ is replaced by $1-x_i$ when its association with $y$ in the training data is negative, so that the monotonicity built into a capacity is not violated by a protective indicator coded as "present". Orientation is estimated on training data only. Writing $M=\gamma\mu$ removes the normalisation constraint and turns every class into a logistic regression with sign constraints on a fixed design:

| Class | Design columns for $\tilde x$ | Constraint | Free parameters of $\mu$ |
|---|---|---|---|
| Uniform (count) | $\tfrac1n\sum_i\tilde x_i$ | $\beta\ge0$ | 0 |
| Symmetric (learned OWA) | $\mathbf 1[\,|\tilde x|\ge s\,]$, $s=1,\dots,n$ | $\beta\ge0$ | $n-1$ |
| Additive | $\tilde x_i$ | $\beta\ge0$ | $n-1$ |
| 2-additive | $\tilde x_i$, $\tilde x_i\wedge\tilde x_j$, $\tilde x_i\vee\tilde x_j$ | $\beta\ge0$ | $\tfrac{n(n+1)}2-1$ |
| General ($n\le5$) | $\mathbf 1[\operatorname{supp}\tilde x=A]$, $A\ne\emptyset$ | $M(A\cup\{i\})\ge M(A)$ | $2^n-2$ |

For the 2-additive class the non-negativity of the coefficients is *equivalent* to monotonicity of the capacity (Proposition 5), so the estimator is a convex, bound-constrained problem. We minimise the class-weighted mean logistic loss plus $\lambda\bigl(\tfrac12\lVert\beta\rVert^2+\tfrac12\lVert\theta\rVert^2+\lVert\beta_{\wedge\vee}\rVert_1\bigr)$, where the lasso term acts on the interaction atoms, yields sparse interactions and resolves the non-uniqueness of $(p,q)$ in (5). Bound-constrained problems are solved with L-BFGS-B and the general class with SLSQP [@virtanen2020]. The fitted model returns the normalised capacity, the *signed* Shapley values $\pm\phi_i$ (negative for indicators that were re-oriented, i.e. protective ones) and the interaction indices $I_{ij}$.

The model is used in two ways: *directly* as a classifier (7), and as a *fusion step* that replaces the $n$ indicators by the scalar $u=C_\mu(\tilde x)\in[0,1]$ for a downstream classifier, which mirrors the pipeline of [@fatima2026] with a learned instead of a fixed rule.

## 4.2 Verification of the estimator

On data simulated from model (7) with a known capacity the estimator is consistent: with $n=4$ indicators the mean maximal error $\max_A|\hat\mu(A)-\mu(A)|$ of the 2-additive fit falls from {{impl.cons_2add_2000}} at 2,000 observations to {{impl.cons_2add_20000}} at 20,000 and {{impl.cons_2add_200000}} at 200,000, while a misspecified symmetric or additive class does not recover a 2-additive capacity. These numbers also quantify a limitation we return to in Section 7: even with four indicators, several thousand observations are needed to estimate a capacity precisely.
