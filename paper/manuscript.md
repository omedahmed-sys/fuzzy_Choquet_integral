---
title: "Fuzzy multi-valued fusion of binary indicators is a symmetric Choquet integral: theory, re-evaluation and learned alternatives"
author: "[First Author]^a,\\*^, [Second Author]^b^"
---

^a^ [Department, University, Street, City, Postcode, Country]

^b^ [Department, University, Street, City, Postcode, Country]

^\*^ Corresponding author. E-mail address: [e-mail address] ([F. Author]).

**Abstract**

Fusing several yes/no indicators into one graded score has been promoted as "fuzzy three-valued and four-valued logic", with reported accuracy gains from 0.65 to 0.99 on a 145-student dataset and a claimed quantum advantage. We analyse what such rules compute, test whether the published evidence is reproducible, and evaluate principled alternatives. *Theory.* Count-based fusion is a Choquet integral with respect to a symmetric capacity, i.e. an ordered weighted average; the published four-valued rule is the arithmetic mean. Symmetry forces equal Shapley importance, and no fusion rule can add information about the outcome. *Re-evaluation.* In the public file behind the original data, seven columns are recodings of other source variables. Under every reading of the undefined target, fusion changes hold-out accuracy by −0.018 to +0.024, and the reported 0.99 exceeds the highest accuracy attainable from the fused features (0.966). *Evaluation.* On five datasets under nested cross-validation, count-based fusion never improved on the raw indicators and reduced the area under the ROC curve (AUROC) by up to 0.14; learned unequal weights restored the performance of logistic regression; 2-additive capacities added no detectable gain; quantum kernels simulated with up to 16 qubits never outperformed a radial-basis kernel. A pre-planned test on 27,522 student registrations confirmed the pattern: interactions became detectable but changed AUROC by less than 0.001, whereas reducing click counts to yes/no indicators cost 0.038 to 0.088. Learned capacities are useful as an interpretable test of the equal-importance assumption, not as a route to higher accuracy.

**Keywords:** Choquet integral; Ordered weighted averaging; Feature fusion; Quantum kernel; Reproducibility; Student performance prediction


# 1. Introduction

Many tabular prediction problems in education and medicine are dominated by yes/no indicators: whether a student receives family support, takes paid classes or attends seminars; whether a patient reports weight gain, excessive thirst or blurred vision. A recurring idea is to *fuse* a group of such indicators into a single graded score before classification, on the argument that a graded variable is "richer" than several binary ones. Fatima and Khushal [@fatima2026] recently proposed such a scheme under the name *fuzzy three-valued and four-valued logic*: three (or four) binary features are replaced by one value in $[0,1]$ that depends on how many of them are present, and the result is passed to classical and quantum classifiers. On a 145-student dataset they report that this fusion raises the accuracy of a support vector machine and of a $k$-nearest-neighbour classifier from 0.65 to 0.99, that the combination with quantum machine learning ("FQML") "consistently achieves the highest accuracy", and that the approach shows a "clear quantum advantage". The same construction underlies a line of work on medical data by the same group [@khushal2024; @khushal2025fqml].

Claims of this size deserve scrutiny for three reasons. First, replacing several features by a function of them cannot add information about the outcome; any gain must come from somewhere else. Second, the reported gain was measured with accuracy from a single 70:30 split of 145 observations, a regime in which optimistic bias is well documented [@vabalas2019; @kapoor2023]. Third, quantum kernel classifiers rarely outperform tuned classical baselines on small tabular problems when benchmarked carefully [@bowles2024], so a quantum advantage on 145 rows and four qubits would be remarkable.

This paper asks three questions. *What does count-based fusion compute, mathematically?* *Can the published evidence for it be reproduced?* *If a group of binary indicators is to be fused, what is a principled way to do it, and does it help?* Our answers form the three contributions of the paper.

1. **A capacity-theoretic characterisation (Section 3).** We show that count-based fusion is the Choquet integral with respect to a *symmetric* capacity, that is, an ordered weighted average. The published "three-valued" rule is the OWA operator with weights $(\tfrac14,\tfrac12,\tfrac14)$, a 3-additive capacity whose pairwise interaction index is exactly zero; the "four-valued" rule is the arithmetic mean. Symmetry forces every indicator to have the same Shapley importance and every pair the same interaction index, whatever the data say, and by the data-processing inequality no such rule can raise the information available about the outcome. These results are elementary consequences of classical aggregation theory; their value lies in what they imply for a method presented as a new logic.

2. **A controlled re-evaluation (Section 5).** We trace the data used in [@fatima2026] to a public derivative of the UCI *Higher Education Students Performance Evaluation* dataset and show, row by row, that seven of its columns are exact recodings of *different* variables of the original (for example, the column labelled "Attendance" is the mode of transport to the university) and that its grade scale is reversed. Independently of this, the published accuracies cannot be reproduced: under every reading of the undefined pass/fail target, fusion changes mean hold-out accuracy by between −0.018 and +0.024, the value 0.99 exceeds the largest accuracy any deterministic function of the fused features can attain on the sample (0.966), and 0.99 is not an attainable accuracy on a 43- or 44-observation test set.

3. **Learned capacity fusion and its honest evaluation (Sections 4 and 6).** We replace the fixed lookup by capacities *learned from data* within a nested hierarchy — symmetric, additive, 2-additive and general — using a formulation in which the 2-additive Choquet integral is a logistic regression with non-negative coefficients on a dictionary of minima and maxima. The model returns Shapley importances and pairwise interaction indices with bootstrap intervals. We evaluate the whole ladder, together with tuned classical baselines and quantum fidelity kernels, on five datasets under repeated nested cross-validation with imbalance-aware metrics and resampling-corrected tests, and then, under a plan fixed in advance, on 27,522 registrations of the Open University Learning Analytics Dataset, where sample size no longer limits what can be detected.

The empirical picture is reported without embellishment. Count-based fusion never improved on the raw indicators and lowered AUROC by up to 0.14; learning the count profile changed nothing; allowing unequal weights restored the performance of plain logistic regression; pairwise interactions gave no detectable gain, and none of 370 estimated interaction indices could be distinguished from zero; quantum fidelity kernels, simulated with up to 16 qubits, never outperformed a radial-basis kernel. The large-sample test confirmed these conclusions: there, interactions are detectable, yet they change AUROC by less than 0.001. Learned capacities proved useful as an interpretable test of the equal-importance assumption, not as a route to higher accuracy. We regard this negative result as the main message for practice: on the evidence available, the gains attributed to fuzzy multi-valued fusion and to its quantum extension do not exist.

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

All statements of this section were verified numerically, exhaustively on $\{0,1\}^n$ for $n\le7$ and on random capacities and inputs otherwise (script `04_verify_theory.py`; 12 of 12 checks pass).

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

On data simulated from model (7) with a known capacity the estimator is consistent: with $n=4$ indicators the mean maximal error $\max_A|\hat\mu(A)-\mu(A)|$ of the 2-additive fit falls from 0.092 at 2,000 observations to 0.031 at 20,000 and 0.011 at 200,000, while a misspecified symmetric or additive class does not recover a 2-additive capacity. These numbers also quantify a limitation we return to in Section 7: even with four indicators, several thousand observations are needed to estimate a capacity precisely.


# 5. Re-evaluation of the published evidence

This section examines the empirical claims of [@fatima2026] on their own terms: the same data file, the same features and encodings, the same classifiers. It uses nothing from Section 4.

## 5.1 Provenance of the data

The paper describes its main dataset as 145 students with 14 input features "extracted from the Kaggle website"; its reference for the file contains no address ("exact dataset URL to be confirmed"). The thirteen feature names in its Figure 1 and the value sets in its Table 1 (for example *Transportation: bus, private*; *Attendance: never, sometimes, always*; *Age: 18, 19–22, 23–27*) coincide with those of a public Kaggle file [@kaggle_student_classification]. That file is in turn a derivative of the UCI *Higher Education Students Performance Evaluation* dataset [@yilmaz2020; @uci856]: it has the same 145 rows in the same order.

We compared every column of the derivative with every variable of the original, using the official UCI documentation of the codes. For a pair of columns we compute the *functional-dependency purity*: the share of rows explained by the best deterministic map from the values of the UCI variable to the values of the derivative's column. A purity of one means that the column is an exact recoding of that variable.

**Table 1.** Provenance of the columns of the file used in [@fatima2026]. *Purity* is the share of the 145 rows explained by the best deterministic recoding of a UCI variable into the column; 1.000 means the column is an exact recoding of that variable. The last column is the 95th percentile of the purity obtained when rows are randomly permuted (chance level).

| Column in the derivative | UCI variable it actually recodes | Purity | UCI variable its name suggests | Purity | Chance (95%) |
| :----------------------- | :------------------------------------ | ---------: | :------------------------------------ | ---------: | ---------: |
| `Transportation` | Do you have a partner (yes/no) | 1.000 | Transportation to the university | 0.641 | 0.621 |
| `Weekly_Study_Hours` | Total salary (five bands) | 1.000 | Weekly study hours | 0.641 | 0.655 |
| `Attendance` | Transportation to the university (bus / private car / bicycle / other) | 1.000 | Attendance to classes | 0.676 | 0.676 |
| `Reading` | Accommodation type (rental / dormitory / with family / other) | 1.000 | Reading frequency | 0.552 | 0.586 |
| `Notes` | Mother's education | 1.000 | Taking notes in classes | 0.545 | 0.579 |
| `Listening_in_Class` | Father's education | 1.000 | Listening in classes | 0.552 | 0.586 |
| `Project_work` | Number of sisters/brothers | 1.000 | Impact of your projects/activities on your success | 0.552 | 0.552 |

Six columns of the derivative carry the variable their name announces (age band, sex, high-school type, scholarship, additional work, sports or artistic activity). The remaining seven are exact recodings of *other* variables (Table 1): each has purity 1.000 with the UCI variable in the same *position* and a purity at chance level with the variable its name suggests. The derivative thus consists of the first thirteen UCI variables under a different list of thirteen names. Two further details confirm this reading. The file contains out-of-vocabulary strings — "3" in `Attendance` and "6" in `Notes` and `Listening_in_Class` — which are precisely the categories of the true variables that the relabelling did not cover: "bicycle" for transport and "Ph.D." for parental education. And the derivative replaces the three documented age bands by individual ages that do not exist in the source (18 for every student in the band 18–21).

The grade scale is also reversed. UCI documents the outcome as 0 = Fail, 1 = DD, …, 7 = AA; the derivative labels code 1 "AA" and code 7 "DD". The UCI coding is corroborated within the data: the grade code correlates positively with the grade-point-average band of the previous semester (Spearman $\rho=0.35$, $p=1.5\times10^{-5}$) and with the expected grade-point average ($\rho=0.27$). The 35 students labelled "AA" in the derivative therefore received the lowest passing grade.

*Consequences.* The three "positive factors" fused in [@fatima2026] — project work, additional work and transport — are, in the source data, having at most two siblings, additional work, and not having a partner. The variable called attendance, which drives the paper's rule base (its Table 7) and is discussed as positively correlated with performance, is the mode of transport to the university (bus = "always", private car or taxi = "sometimes", other = "never"). The fourth factor of the four-valued rule, note-taking, is the mother's education. The six predictors highlighted by the paper's SHAP analysis include transport mode, partner status and number of siblings under the names attendance, transportation and project work. The educational interpretation offered in the paper is therefore unsupported, independently of any modelling issue. The error originates in a third-party upload, but it would have been detected by comparing the file with its documented source — a check that the incomplete data reference indicates was not made. It is a concrete instance of the provenance problem recently documented for health data [@gibson2026].

## 5.2 Can the reported accuracies be reproduced?

The paper does not define its binary "Performance" target, the seed of its single 70:30 split, or any hyper-parameter. We therefore examined *every* monotone reading of the target: "pass" means one of the $j$ best grades as labelled in the file, for $j=1,\dots,7$; $j=7$ is fail versus rest, the reading used in the paper's own SHAP analysis. Features follow the paper's Table 1; the fused variable follows its Tables 5 and 8; the classifiers are a linear support vector machine and $k$-nearest neighbours with default settings. For each reading we drew 2,000 random 70:30 splits.

**Table 2.** Accuracy of the published pipeline on the file used in [@fatima2026], for every reading of the pass/fail target ("pass" = one of the $j$ best grades as labelled in that file; $j=7$ is fail versus rest). Cells give the mean and, in parentheses, the minimum and maximum over 2,000 random 70:30 hold-out splits. *Ceiling*: the largest accuracy any deterministic function of the fused features can reach on all 145 rows. Reported in [@fatima2026]: raw 0.65 (both classifiers); three-valued fusion 0.99 (both); four-valued 0.97 and 0.98.

| Pass = | Pass $n$ | Majority | SVM raw | SVM fused (3V) | KNN raw | KNN fused (3V) | Ceiling 3V | Ceiling 4V |
| :---------------- | --------: | -----------: | --------------------: | --------------------: | --------------------: | --------------------: | ----------: | ----------: |
| 1 best grades | 35 | 0.759 | 0.759 (0.61–0.93) | 0.759 (0.61–0.93) | 0.718 (0.52–0.91) | 0.718 (0.50–0.91) | 0.828 | 0.807 |
| 2 best grades | 59 | 0.593 | 0.566 (0.34–0.80) | 0.560 (0.36–0.77) | 0.571 (0.30–0.77) | 0.548 (0.25–0.80) | 0.731 | 0.738 |
| 3 best grades | 80 | 0.552 | 0.524 (0.30–0.80) | 0.540 (0.30–0.80) | 0.573 (0.34–0.77) | 0.587 (0.34–0.80) | 0.738 | 0.759 |
| 4 best grades | 90 | 0.621 | 0.582 (0.34–0.77) | 0.594 (0.34–0.77) | 0.606 (0.32–0.84) | 0.642 (0.41–0.86) | 0.759 | 0.779 |
| 5 best grades | 107 | 0.738 | 0.734 (0.45–0.91) | 0.735 (0.48–0.91) | 0.711 (0.48–0.89) | 0.716 (0.48–0.91) | 0.807 | 0.835 |
| 6 best grades | 120 | 0.828 | 0.829 (0.64–0.98) | 0.829 (0.64–0.98) | 0.812 (0.61–0.95) | 0.800 (0.59–0.95) | 0.862 | 0.903 |
| 7 best grades | 137 | 0.945 | 0.945 (0.82–1.00) | 0.946 (0.84–1.00) | 0.941 (0.84–1.00) | 0.941 (0.80–1.00) | 0.966 | 0.979 |

**No reading reproduces the published pattern.** Across the seven readings, fusion changes the mean hold-out accuracy by between −0.018 and +0.024 (Table 2, Figure 2). Where raw accuracy is in the region of the published 0.65, fused accuracy is essentially the same, and under the reading closest to it ($j=4$) no split out of 2,000 produced a fused accuracy above 0.89. Fused accuracies of 0.97 or more occur only for fail versus rest (in 24% of splits) — but there raw accuracy already averages 0.943, essentially the majority-class rate of 0.945, because only eight of the 145 students fail.

![**Figure 2.** Hold-out accuracy of the published pipeline on the file used in [@fatima2026], for each reading of the pass/fail target, over 2,000 random 70:30 splits. Vertical lines mark the accuracies reported for raw features (0.65) and for three-valued fusion (0.99). Under no reading is the raw pipeline near 0.65 while the fused pipeline is near 0.99. Plotted from the result files by code written with the assistance of a generative AI tool (Section 6.3).](figures/fig2_replication.png){width=6.5in}

**The reported accuracy exceeds what the features can support.** By Proposition 4 the plug-in ceiling bounds the accuracy of any deterministic classifier on the sample. For the three-valued fused features it is at most 0.966 over all readings (Table 2), below the reported 0.99.

**Several reported values are not attainable.** A 30% hold-out of 145 observations has 43 or 44 members, so an accuracy must equal $k/43$ or $k/44$. The reported values 0.87 and 0.99 correspond to no such fraction under rounding or truncation to two decimals; 0.97 arises only by truncation and 0.98 only by rounding, so the published table cannot come from one convention and one test set.

**Under nested cross-validation the published pipelines are unremarkable.** With 20 × 5-fold nested cross-validation and tuned hyper-parameters, the reading $j=4$ gives accuracies of 0.538 (raw) and 0.574 (three-valued fusion) for the linear SVM, 0.595 and 0.635 for KNN, and 0.601 and 0.631 for the quantum-kernel SVM; no pipeline exceeds 0.643. For fail versus rest every accuracy is at or below the majority rate and the largest Matthews correlation is 0.330. Fusion gives a small gain in ranking quality for some pipelines (AUROC 0.552 to 0.607 for the linear SVM under $j=4$), of the size expected from a reduction in the number of parameters and nowhere near the reported effect.

**A label that is a function of the inputs would explain the numbers.** The paper describes an inference engine that turns the fuzzified inputs into the outputs "fail", "maybe fail", "maybe pass" and "pass" through rules, followed by defuzzification, and its listed rules assign a passing outcome only when attendance is "always". If the label used for evaluation were generated in this way, the classifiers would be scored on recovering a rule from its own inputs. As an illustration, with the label $\mathbf 1[\text{attendance}=\text{always}]$ the fused pipeline reaches a mean accuracy of 1.00 (SVM) and 0.95 (KNN). This is the only mechanism we found that produces near-perfect accuracy on this file. We do not know whether it is what happened; the paper does not contain the information needed to decide.

Finally, several statements in the paper are at odds with its own Table 9: plain fuzzy fusion (0.99) is better than every quantum variant, so "FQML consistently achieves the highest accuracy" does not hold; four-valued fusion is lower than three-valued fusion in three of four pairs, contrary to the abstract; and the quantum $k$-NN falls from 0.97 to 0.77 when fusion is added, which is not discussed.

## 5.3 The two validation datasets

*Student performance predictions* [@kaggle_haseeb] (the paper's Table 10; 1,000 rows). No feature of this file is associated with the final grade: the largest absolute Spearman correlation is 0.049, and gradient-boosted trees predict an above-median grade with a cross-validated AUROC of 0.49 ± 0.04 and the grade itself with an $R^2$ of −0.08. The columns behave like independent draws, and some values are impossible (attendance above 100%, negative study hours). Every recorded final grade lies between 62 and 92, so any pass mark of 60 or below yields a constant label. The reported accuracy of 0.99 for all classical and fuzzy models is thus obtainable only with a degenerate target, and the reported 0.35 for the plain quantum models on a two-class problem indicates a malfunctioning pipeline rather than a property of the data.

*PCOS* [@kaggle_pcos] (the paper's Table 11). The paper fuses "weight gain, irregular activities and skin darkening", adds "hair growth" for the four-valued rule, and reports 0.99 for all fused models. No column corresponds to "irregular activities", and the remaining model inputs are not stated. From weight gain, skin darkening and hair growth alone the plug-in ceiling is 0.837; from all eight yes/no indicators it is 0.887 (majority rate 0.673). The reported figure cannot be assessed without knowing which other variables entered the models.

In summary, the data underlying the main experiment are mislabelled; the central result cannot be reproduced under any reading of the undefined target and exceeds what the features can support; and the validation datasets do not validate the method. The remainder of the paper asks the question the original study intended to ask, with documented data and a protocol that can be checked.


# 6. Evaluation of the fusion hierarchy

## 6.1 Data

Table 3 lists the five tasks. Each has a group of binary indicators fixed *a priori* by a rule that does not look at the outcome, further covariates, and a binary outcome coded so that $y=1$ is the adverse or clinically positive event.

**Table 3.** Tasks. *Profiles*: distinct indicator configurations observed, out of $2^n$ possible.

| Task | $N$ | Indicators $n$ | Covariates | Positive class | Outcome ($y=1$) | Profiles |
| :------------- | --------: | -------------: | -------------: | --------------: | :---------------------- | ----------------: |
| HESP | 145 | 5 | 60 | 43 (29.7%) | grade Fail or DD | 27 of 32 |
| Cortez-Por | 649 | 8 | 35 | 100 (15.4%) | final grade G3 < 10 | 99 of 256 |
| Cortez-Mat | 395 | 8 | 35 | 130 (32.9%) | final grade G3 < 10 | 85 of 256 |
| PCOS | 541 | 8 | 40 | 177 (32.7%) | PCOS diagnosed | 159 of 256 |
| Diabetes | 251 | 14 | 2 | 173 (68.9%) | diabetes positive | 204 of 16,384 |

*HESP* is the original UCI dataset #856 [@yilmaz2020; @uci856] with its official coding — not the derivative examined in Section 5. Its indicator group consists of the items documented as yes/no (additional work, artistic or sports activity, having a partner, attending departmental seminars) together with class attendance, which takes only two values in the data (always, sometimes); the outcome is a final grade of Fail or DD, the two lowest grades (43 of 145 students). *Cortez-Por* and *Cortez-Mat* are the Portuguese and mathematics secondary-school datasets of Cortez and Silva [@cortez2008; @uci320]; the indicators are the eight yes/no questionnaire items (school support, family support, paid classes, activities, nursery, wants higher education, internet, romantic relationship), the outcome is a final grade below the pass mark of 10, and the two earlier period grades are excluded. *PCOS* is the polycystic-ovary-syndrome dataset used as a validation set in [@fatima2026; @kaggle_pcos]; the indicators are the eight columns documented as (Y/N) other than the diagnosis. *Diabetes* is the early-stage diabetes dataset [@islam2020diabetes; @uci529] with fourteen yes/no symptoms. In that file 269 of 520 rows are exact copies of other rows in all sixteen features and the label; because copies on both sides of a split leak the label, the primary analysis keeps one instance of each (251 rows) and the file as distributed is analysed as a sensitivity check.

Each task is studied in two settings. **Setting A** uses the indicators alone, which isolates the aggregation question and keeps the number of qubits small. **Setting B** adds all covariates and is the realistic prediction problem.

## 6.2 Pipelines

*Representations of the indicator group.* RAW: the $n$ indicators. MEAN: their proportion, the uniform capacity with the a-priori coding, which for $n=4$ is exactly the published four-valued rule. MEAN-O: the proportion after data-driven orientation. SYM, ADD, CHO2 and, for $n\le5$, FULL: the fused scalar $C_{\hat\mu}(\tilde x)$ from a learned symmetric, additive, 2-additive or general capacity (Section 4). In Setting B the covariates are appended unchanged to every representation.

*Classifiers.* On every representation: $\ell_2$-penalised logistic regression (LR), a support vector machine with radial-basis kernel (SVM), $k$-nearest neighbours (KNN) and a quantum-kernel support vector machine (QSVM). On RAW only, as strong references: gradient-boosted trees (GBM) and a random forest (RF) [@pedregosa2011]. In addition, the capacity models of Section 4 are evaluated *directly* as classifiers (CLR-SYM, CLR-ADD, CLR-CHO2, CLR-FULL); these fit the capacity and the covariate coefficients jointly. LR, SVM, GBM, RF and the capacity models use balanced class weights.

*Quantum kernel.* QSVM uses the fidelity kernel $k(x,x')=|\langle\psi(x)|\psi(x')\rangle|^2$ of the second-order Pauli-Z feature map of Havlíček et al. [@havlicek2019] with two repetitions and full entanglement, in the convention of Qiskit's ZZ feature map [@javadi2024], one qubit per feature. Features are min–max scaled to $[0,c]$ on the training part; the bandwidth $c\in\{0.25,0.5,1,\pi/2\}$ is tuned like any other hyper-parameter, since kernel bandwidth is known to be decisive [@shaydulin2022; @canatar2023]. Kernels are computed by exact state-vector simulation; our simulator agrees with Qiskit 2.6.2 to within $10^{-11}$ on random inputs. A finite-shot variant (QSVM-1024) re-estimates every kernel entry from 1,024 Bernoulli trials, which is the exact sampling distribution of an overlap test, and projects the training kernel onto the positive semi-definite cone. Its hyper-parameters are those selected with exact kernels, which favours the quantum model. State vectors are simulated on the CPU up to 14 qubits and on a GPU for the single 16-qubit configuration (Diabetes, Setting B, RAW); representations with more features are not run through QSVM.

## 6.3 Protocol and statistical analysis

*Nested cross-validation.* Performance is estimated by 20 repetitions of stratified 5-fold cross-validation (100 train/test partitions per task and setting). Inside each training part a 3-fold inner loop selects all hyper-parameters by mean AUROC: the regularisation of every classifier, the kernel widths, the bandwidth of the quantum kernel and — jointly with the downstream classifier — the regularisation $\lambda\in\{10^{-4},10^{-3},10^{-2},10^{-1}\}$ of a learned fusion. Every data-dependent quantity (imputation of missing values, scaling, orientation of indicators, capacities, kernels) is re-estimated within each training part, so that no test observation influences any fitted quantity [@kaufman2012; @kapoor2023; @cawley2010].

*Metrics.* We report the area under the ROC curve (AUROC) and under the precision–recall curve (AUPRC), the Matthews correlation coefficient (MCC), balanced accuracy and $F_1$ of the positive class [@chicco2020; @saito2015], and plain accuracy only for comparison with the majority-class rate. Metrics are computed within each test fold; summary tables give the mean of the 100 fold-level values, with the standard deviation of the 20 repetition means. (Pooling out-of-fold scores across folds before computing a metric presumes that scores from different folds share one scale, which margin-based classifiers do not guarantee; pooled values are provided in the supplementary files.)

*Inference.* Pre-specified paired comparisons (Table 6) are tested on the 100 fold-level differences with the corrected resampled $t$-test of Nadeau and Bengio [@nadeau2003; @bouckaert2004], which inflates the variance by the factor $1/J+n_{\text{test}}/n_{\text{train}}$ to account for overlapping training sets; $p$-values are adjusted by Holm's method [@holm1979] within each task, setting and metric. Because several of our conclusions are of the form "no difference", we also report the posterior probability that a difference lies within a region of practical equivalence of $\pm0.01$, from the Bayesian correlated $t$-test [@corani2015; @benavoli2017].

*Capacity read-out.* For interpretation, additive and 2-additive capacities are refitted on all observations of a task ($\lambda$ chosen by 5-fold cross-validation) and their Shapley values and interaction indices are given with 95% percentile intervals from 300 stratified bootstrap resamples [@efron1994], holding the orientation of the full fit fixed; the stability of the orientation itself is reported separately. The agreement of the signed Shapley vectors across the 100 outer-fold models is summarised by the mean pairwise Kendall correlation.

*Software.* Python 3.14 with NumPy [@harris2020], SciPy [@virtanen2020], scikit-learn [@pedregosa2011] and Qiskit [@javadi2024]; all code, the exact data files and every intermediate result are provided (see *Data and code availability*).

*Use of generative AI in the research process.* The analysis code (data handling, the capacity estimators, the cross-validation engine, the quantum-kernel simulator, the statistical tests and the figures) was written with the assistance of a generative AI tool, Claude (Anthropic; model Claude Fable 5.2, used through Claude Code in November 2026 [AUTHORS: confirm the model version and dates from your own records]), which was also used to execute the analyses on the authors' computer. All figures are data visualisations produced by that code directly from the result files. Every theoretical statement is checked numerically by a script included in the supplementary material, the quantum-kernel simulator is validated against Qiskit, and each number in this article is inserted from the result files by a build script that fails if a statement in the text contradicts them. [AUTHORS: add, once true, a sentence such as "The authors reviewed the code, re-ran the complete pipeline and verified the reported results."]


## 6.4 Does fusion help? Results for the capacity hierarchy

Tables 4 and 5 give the AUROC of the main pipelines, Table 6 the pre-specified comparisons, and Figure 3 the same information graphically. Four findings stand out.

**Table 4.** AUROC in Setting A (indicators only): mean ± standard deviation over 20 repetitions of 5-fold nested cross-validation. Learned general capacities are fitted only for $n\le5$.

| Pipeline | HESP | Cortez-Por | Cortez-Mat | PCOS | Diabetes |
| :------------------------------ | ----------------: | ----------------: | ----------------: | ----------------: | ----------------: |
| Raw indicators, LR | 0.543 ± 0.034 | 0.655 ± 0.016 | 0.594 ± 0.012 | 0.866 ± 0.004 | 0.937 ± 0.005 |
| Count (a-priori coding), LR | 0.453 ± 0.057 | 0.577 ± 0.001 | 0.454 ± 0.019 | 0.838 ± 0.001 | 0.796 ± 0.005 |
| Count (oriented), LR | 0.524 ± 0.024 | 0.631 ± 0.014 | 0.572 ± 0.016 | 0.837 ± 0.004 | 0.880 ± 0.009 |
| Learned symmetric capacity | 0.523 ± 0.024 | 0.635 ± 0.014 | 0.569 ± 0.015 | 0.837 ± 0.004 | 0.878 ± 0.010 |
| Learned additive capacity | 0.538 ± 0.033 | 0.661 ± 0.013 | 0.593 ± 0.014 | 0.865 ± 0.003 | 0.936 ± 0.005 |
| Learned 2-additive capacity | 0.528 ± 0.033 | 0.658 ± 0.013 | 0.590 ± 0.019 | 0.864 ± 0.003 | 0.938 ± 0.005 |
| Learned general capacity | 0.471 ± 0.042 | – | – | – | – |
| Raw indicators, RBF-SVM | 0.515 ± 0.034 | 0.658 ± 0.015 | 0.599 ± 0.014 | 0.867 ± 0.004 | 0.955 ± 0.007 |
| Raw indicators, KNN | 0.464 ± 0.051 | 0.650 ± 0.014 | 0.579 ± 0.018 | 0.864 ± 0.005 | 0.940 ± 0.006 |
| Raw indicators, GBM | 0.437 ± 0.042 | 0.613 ± 0.014 | 0.588 ± 0.016 | 0.864 ± 0.006 | 0.943 ± 0.011 |
| Raw indicators, RF | 0.463 ± 0.051 | 0.660 ± 0.011 | 0.579 ± 0.016 | 0.869 ± 0.004 | 0.961 ± 0.005 |

**Table 5.** AUROC in Setting B (indicators and covariates): mean ± standard deviation over 20 repetitions of 5-fold nested cross-validation. Learned general capacities are fitted only for $n\le5$.

| Pipeline | HESP | Cortez-Por | Cortez-Mat | PCOS | Diabetes |
| :------------------------------ | ----------------: | ----------------: | ----------------: | ----------------: | ----------------: |
| Raw indicators, LR | 0.686 ± 0.029 | 0.815 ± 0.008 | 0.685 ± 0.014 | 0.949 ± 0.005 | 0.951 ± 0.005 |
| Count (a-priori coding), LR | 0.695 ± 0.029 | 0.809 ± 0.007 | 0.666 ± 0.015 | 0.940 ± 0.006 | 0.849 ± 0.009 |
| Count (oriented), LR | 0.690 ± 0.024 | 0.808 ± 0.009 | 0.676 ± 0.017 | 0.941 ± 0.005 | 0.901 ± 0.007 |
| Learned symmetric capacity | 0.697 ± 0.029 | 0.809 ± 0.009 | 0.674 ± 0.017 | 0.938 ± 0.005 | 0.896 ± 0.008 |
| Learned additive capacity | 0.698 ± 0.029 | 0.812 ± 0.009 | 0.673 ± 0.015 | 0.941 ± 0.005 | 0.950 ± 0.005 |
| Learned 2-additive capacity | 0.695 ± 0.029 | 0.810 ± 0.010 | 0.672 ± 0.016 | 0.941 ± 0.005 | 0.954 ± 0.007 |
| Learned general capacity | 0.696 ± 0.029 | – | – | – | – |
| Raw indicators, RBF-SVM | 0.671 ± 0.036 | 0.827 ± 0.010 | 0.667 ± 0.016 | 0.946 ± 0.004 | 0.973 ± 0.010 |
| Raw indicators, KNN | 0.678 ± 0.042 | 0.772 ± 0.018 | 0.604 ± 0.017 | 0.929 ± 0.005 | 0.956 ± 0.005 |
| Raw indicators, GBM | 0.714 ± 0.025 | 0.799 ± 0.012 | 0.657 ± 0.017 | 0.948 ± 0.004 | 0.958 ± 0.008 |
| Raw indicators, RF | 0.715 ± 0.027 | 0.834 ± 0.007 | 0.686 ± 0.013 | 0.955 ± 0.003 | 0.973 ± 0.005 |

![**Figure 3.** AUROC along the fusion hierarchy (mean of 100 fold-level values; bars: ± one standard deviation of the 20 repetition means). The vertical line marks logistic regression on the raw indicators. Filled markers are learned capacities fitted jointly with the covariates. Horizontal scales differ between panels. Plotted from the result files by code written with the assistance of a generative AI tool (Section 6.3).](figures/fig3_ladder.png){width=6.5in}

**Table 6.** Pre-specified paired comparisons: mean difference in fold-level AUROC (first minus second pipeline). An asterisk marks Holm-adjusted $p<0.05$ in the corrected resampled $t$-test; the number in brackets is the posterior probability that the difference lies within ±0.01 (practical equivalence).

| Setting | Comparison | HESP | Cortez-Por | Cortez-Mat | PCOS | Diabetes |
| :---------- | :------------------------------------ | ----------------: | ----------------: | ------------------: | ------------------: | ------------------: |
| A | Count (a-priori) − raw | −0.089 [0.05] | −0.079 [0.01] | −0.139\* [0.00] | −0.027 [0.06] | −0.141\* [0.00] |
| A | Count (oriented) − raw | −0.019 [0.22] | −0.024 [0.20] | −0.021 [0.22] | −0.028\* [0.02] | −0.058 [0.02] |
| A | Learned symmetric − count (oriented) | −0.001 [0.41] | +0.004 [0.99] | −0.003 [0.90] | −0.001 [1.00] | −0.001 [1.00] |
| A | Learned additive − count (oriented) | +0.014 [0.24] | +0.030 [0.13] | +0.020 [0.24] | +0.027\* [0.02] | +0.056 [0.01] |
| A | 2-additive − additive | −0.011 [0.39] | −0.003 [0.69] | −0.003 [0.52] | −0.001 [1.00] | +0.002 [0.95] |
| A | 2-additive − raw | −0.015 [0.31] | +0.003 [0.55] | −0.004 [0.51] | −0.002 [1.00] | +0.001 [0.90] |
| A | GBM − LR, raw | −0.106 [0.02] | −0.043 [0.09] | −0.006 [0.28] | −0.002 [0.73] | +0.006 [0.58] |
| B | Count (a-priori) − raw | +0.009 [0.33] | −0.007 [0.58] | −0.019 [0.25] | −0.009 [0.56] | −0.102\* [0.00] |
| B | Count (oriented) − raw | +0.004 [0.37] | −0.008 [0.58] | −0.008 [0.53] | −0.008 [0.64] | −0.050 [0.02] |
| B | Learned symmetric − count (oriented) | +0.007 [0.39] | +0.001 [0.95] | −0.002 [0.69] | −0.003 [1.00] | −0.005 [0.80] |
| B | Learned additive − count (oriented) | +0.008 [0.37] | +0.004 [0.83] | −0.004 [0.57] | 0.000 [1.00] | +0.049 [0.01] |
| B | 2-additive − additive | −0.003 [0.70] | −0.001 [0.98] | −0.001 [0.84] | 0.000 [1.00] | +0.004 [0.91] |
| B | 2-additive − raw | +0.009 [0.31] | −0.005 [0.67] | −0.013 [0.38] | −0.008 [0.62] | +0.003 [0.86] |
| B | GBM − LR, raw | +0.028 [0.15] | −0.016 [0.28] | −0.027 [0.17] | −0.001 [0.73] | +0.007 [0.58] |

**(1) Count-based fusion never helps and often hurts.** Replacing the indicators by their count with the a-priori coding — the published four-valued rule and, up to a monotone transformation of four levels, the three-valued one — lowers AUROC in every task of Setting A (differences −0.141 to −0.027; Table 6, first row), significantly after Holm correction in two of five tasks. On the diabetes data, where the indicators are most informative, AUROC falls from 0.937 to 0.796. Orienting the indicators before counting removes part of the loss (differences −0.058 to −0.019), but the count remains below the raw indicators in all five tasks. In Setting B, where the covariates carry most of the signal, the differences are −0.102 to +0.009, and only the diabetes task shows a substantial loss (−0.102). In no task and no setting does a count-based representation improve on the raw indicators by more than 0.009 in AUROC.

**(2) The shape of the count profile is immaterial.** Learning the profile $\varphi$ — the symmetric class, which contains both published rules and every other choice of "membership values" — changes nothing relative to the plain oriented count: the differences are −0.003 to +0.004 in Setting A and −0.005 to +0.007 in Setting B, and the posterior probability of practical equivalence lies between 0.69 and 1.00 in the eight combinations other than HESP (for HESP, 0.41 and 0.39: the estimates are too noisy to conclude either way). Whether one presence counts 0.25 or 0.33 does not matter; the choice of graded values is moot.

**(3) What matters is which indicator is present.** Dropping symmetry while keeping additivity — a weighted mean with learned non-negative weights — recovers the loss: the additive capacity improves on the oriented count by +0.014 to +0.056 in Setting A (by +0.056 for diabetes and +0.027 for PCOS), and its AUROC is within 0.012 of logistic regression on the raw indicators in all ten combinations, as expected, since it *is* that model with a sign constraint.

**(4) Pairwise interactions add nothing detectable.** The 2-additive capacity differs from the additive one by −0.011 to +0.002 (Setting A) and −0.003 to +0.004 (Setting B); the posterior probability that interactions improve AUROC by more than 0.01 never exceeds 0.17, and the 2-additive model differs from logistic regression on the raw indicators by at most 0.015 in absolute value. The general capacity, fitted only for HESP ($n=5$, thirty parameters, 145 students), is lower than the additive one in Setting A (0.471 against 0.538). Flexible classifiers on the raw indicators do extract more than any capacity model on the diabetes data (random forest 0.961, RBF-SVM 0.955, against 0.938 for the 2-additive capacity), which shows that structure beyond monotone pairwise interactions exists there; in the other four tasks of Setting A gradient boosting does not improve on logistic regression (differences −0.106 to −0.002).

Two tasks deserve a comment. On HESP in Setting A every pipeline is close to chance (AUROC 0.44–0.54 over the pipelines of Table 4): the five behavioural yes/no items of this 145-student dataset carry no usable information about a low grade, and with covariates the best AUROC in Table 5 is 0.71. This is the population on which accuracies of 0.99 were reported from mislabelled columns. On Cortez-Mat the a-priori count is *below* chance (0.454) because the eight items point in different directions (school support marks struggling students; wanting higher education is protective), so that counting them cancels signal — a direct illustration of what the equal-weight assumption of Proposition 3 costs.

The thresholded metric tells the same story with larger effects: in Setting A the Matthews correlation of the a-priori count differs from that of the raw indicators by −0.255 to −0.098, while that of the 2-additive capacity is within 0.025 of logistic regression in all five tasks.

## 6.5 What do the learned capacities say?

Where learned capacities do not predict better, they can still describe. Table 7 and Figure 4 summarise the 2-additive capacities fitted to all observations.

**Table 7.** Learned capacities (2-additive model, all observations). *Range*: largest minus smallest Shapley value (0 under a symmetric capacity). *Non-uniform*: indicators whose 95% bootstrap interval excludes $1/n$. *Interactions*: pairs whose interval for $I_{ij}$ excludes zero. *Stability*: mean pairwise Kendall correlation of the signed Shapley vectors across the 100 outer-fold models, for the additive and 2-additive classes. The last column names the most important indicator and its signed Shapley value (negative = protective).

| Task | Setting | $n$ | Range | Non-uniform | Interactions | Stability (additive) | Stability (2-additive) | Most important indicator |
| :------------- | :---------- | --------: | --------: | --------------: | ---------------: | -------------: | ---------------: | :------------------------------------ |
| HESP | A | 5 | 0.29 | 0 of 5 | 0 of 10 | 0.74 | 0.71 | attending seminars (−0.32) |
| HESP | B | 5 | 0.50 | 0 of 5 | 0 of 10 | 0.65 | 0.64 | additional work (+0.50) |
| Cortez-Por | A | 8 | 0.41 | 1 of 8 | 0 of 28 | 0.81 | 0.77 | wanting to take higher education (−0.43) |
| Cortez-Por | B | 8 | 0.47 | 2 of 8 | 0 of 28 | 0.77 | 0.77 | wanting to take higher education (−0.47) |
| Cortez-Mat | A | 8 | 0.25 | 0 of 8 | 0 of 28 | 0.84 | 0.67 | wanting to take higher education (−0.27) |
| Cortez-Mat | B | 8 | 0.09 | 0 of 8 | 0 of 28 | 0.74 | 0.63 | having attended nursery school (+0.16) |
| PCOS | A | 8 | 0.22 | 4 of 8 | 0 of 28 | 0.84 | 0.84 | excess hair growth (+0.23) |
| PCOS | B | 8 | 0.20 | 6 of 8 | 0 of 28 | 0.87 | 0.87 | skin darkening (+0.21) |
| Diabetes | A | 14 | 0.17 | 6 of 14 | 0 of 91 | 0.85 | 0.77 | polyuria (+0.19) |
| Diabetes | B | 14 | 0.19 | 6 of 14 | 0 of 91 | 0.83 | 0.76 | polyuria (+0.20) |

![**Figure 4.** Signed Shapley values of the indicators under the learned 2-additive capacity (Setting B), with 95% bootstrap intervals; negative values denote protective indicators. The orange lines at ±1/n show the equal importance that any count-based rule assumes. Open markers: the direction of the indicator is the same in fewer than 95% of bootstrap resamples. Plotted from the result files by code written with the assistance of a generative AI tool (Section 6.3).](figures/fig4_capacity.png){width=6.5in}

*Importance is clearly non-uniform where there is signal.* For PCOS, six of the eight Shapley values have intervals that exclude $1/n$; the leading indicators are skin darkening (0.21; interval 0.17–0.26), excess hair growth (0.21; interval 0.16–0.26) and weight gain (0.18; interval 0.13–0.22), the recognised clinical signs of the syndrome, while regular exercise, pregnancy and hair loss contribute little. For diabetes, six of the 14 intervals exclude $1/n$ and two symptoms — polyuria (0.20; interval 0.13–0.26) and polydipsia (0.19; interval 0.13–0.26) — together carry 39% of the total importance. For Cortez-Por one indicator dominates: wanting to take higher education, which is protective (Shapley value 0.47; interval 0.26–0.64). The symmetry that count-based fusion imposes is therefore rejected by the data in exactly the tasks in which the indicators matter. For Cortez-Mat and HESP no interval excludes $1/n$ — not because importance is uniform but because nothing is identifiable: for HESP the intervals run from 0 to as much as 1.00.

*No interaction is supported.* Across the ten primary task–setting combinations, none of the 370 pairwise interaction indices has a bootstrap interval that excludes zero. Together with finding (4) this means that, on these data, the non-additive part of the Choquet integral is not needed. Section 6.8 shows what changes with a sample of more than twenty-seven thousand registrations.

*Stability.* The mean pairwise Kendall correlation of the signed Shapley vectors across the 100 outer-fold models ranges from 0.63 to 0.87 for the 2-additive class and exceeds 0.7 in seven of ten combinations; the additive class is at least as stable in ten of ten. The orientation of an indicator is unstable (agreement below 95% across resamples) for 18 of the 43 indicator–task pairs in Setting B; 12 of these have a Shapley value below $1/n$, and the exceptions are additional work (HESP), extra-curricular activities (Cortez-Por), family educational support (Cortez-Mat), extra-curricular activities (Cortez-Mat), having attended nursery school (Cortez-Mat) and itching (Diabetes). The read-out should therefore be interpreted only for indicators whose interval excludes zero and whose direction is stable — in practice the leading indicators of PCOS and Diabetes and the single dominant indicator of Cortez-Por — and not for the rest.

## 6.6 Quantum kernels

**Table 8.** Quantum fidelity kernel versus radial-basis kernel. *Raw*: one qubit per feature (Setting A: the indicators; last row: Setting B of Diabetes, fourteen indicators with age and sex, 16 qubits, simulated on a GPU). *Fused*: the learned 2-additive score in place of the indicators (one qubit in Setting A, three in the last row). Q − RBF is the mean fold-level difference in AUROC, with the posterior probability that the quantum kernel is better by more than 0.01 in brackets. An asterisk marks Holm-adjusted $p<0.05$.

| Task | Qubits (raw) | RBF-SVM raw | QSVM raw | QSVM raw, 1,024 shots | Q − RBF, raw (AUROC) | RBF-SVM fused | QSVM fused | Q − RBF, fused (AUROC) | Q − RBF, fused (MCC) |
| :--------------- | ---------: | ----------: | --------: | --------: | ------------------: | ----------: | --------: | ----------: | -----------: |
| HESP | 5 | 0.515 | 0.518 | 0.516 | +0.003 [0.45] | 0.509 | 0.520 | +0.012 | +0.008 |
| Cortez-Por | 8 | 0.658 | 0.616 | 0.618 | −0.042 [0.04] | 0.657 | 0.664 | +0.006 | +0.009 |
| Cortez-Mat | 8 | 0.599 | 0.541 | 0.534 | −0.057 [0.03] | 0.578 | 0.588 | +0.010 | −0.028 |
| PCOS | 8 | 0.867 | 0.850 | 0.849 | −0.017 [0.01] | 0.859 | 0.861 | +0.002 | −0.281\* |
| Diabetes | 14 | 0.955 | 0.927 | 0.924 | −0.028 [0.02] | 0.937 | 0.937 | 0.000 | −0.495\* |
| Diabetes (B) | 16 | 0.973 | 0.880 | 0.873 | −0.094\* [0.00] | 0.950 | 0.942 | −0.008 | +0.005 |

![**Figure 5.** Left: AUROC of the quantum fidelity kernel and of a radial-basis kernel on the raw indicators and on the fused 2-additive score (Setting A; bars: ± one standard deviation of the repetition means). Right: mean off-diagonal value of the fidelity kernel on the raw indicators as a function of the bandwidth. Plotted from the result files by code written with the assistance of a generative AI tool (Section 6.3).](figures/fig5_quantum.png){width=6.5in}

**The quantum kernel never outperforms the classical one.** On the raw indicators the fidelity kernel is below the radial-basis kernel in four of five tasks (differences in AUROC −0.057 to +0.003; the exception is HESP, where both are at chance), and outside HESP the posterior probability that it is better by more than 0.01 never exceeds 0.04 (Table 8). In Setting A these differences do not reach significance after Holm correction, so the accurate statement is that we found *no evidence of any advantage and consistent point estimates of a disadvantage*. Estimating the kernel from 1,024 shots changes AUROC by at most 0.007 relative to the exact kernel. In the single 16-qubit configuration (Diabetes, Setting B, raw features; simulated on a GPU) the disadvantage is large and significant: the quantum kernel reaches 0.880 against 0.973 for the radial-basis kernel (difference −0.094, Holm-adjusted $p<0.05$), in line with the stronger concentration of larger registers.

**Fusion makes the quantum kernel redundant rather than better.** When the indicators are first fused into the learned 2-additive score, the one-qubit quantum kernel and the radial-basis kernel rank observations almost identically (difference in AUROC 0.000 to +0.012; probability of practical equivalence up to 1.00), and both match logistic regression on that score: the classification has already been done, classically, by the capacity. The quantum kernel on the fused score ranks better than the quantum kernel on the raw indicators in the education tasks (+0.048 and +0.047), which is the only sense in which "fusion helps quantum learning" — it helps by replacing the quantum model's work. At the default decision threshold the one-qubit kernel is in fact much worse than the radial-basis kernel on the same score: its Matthews correlation differs by −0.281 for PCOS and −0.495 for diabetes, because a decision function confined to the three-dimensional operator space of a single qubit (Remark 2) cannot place the boundary freely.

**Diagnostics.** The fidelity kernel on raw indicators is concentrated: its mean off-diagonal value is between 0.02 and 0.15 across tasks and bandwidths, against 0.64–0.73 for the radial-basis kernel (Table 9), and decreases with the number of qubits, as predicted [@thanasilp2024]. Its centred alignment with the labels is lower than that of the radial-basis kernel in the two tasks with strong signal (0.11 against 0.27 for PCOS; 0.14 against 0.31 for diabetes). Because the pairwise phase $2(\pi-x_i)(\pi-x_j)$ changes by about $2\pi c$ when one binary input flips, even the smallest bandwidth in the grid rotates every affected pair phase by $\pi/2$, and reducing the bandwidth does little to de-concentrate the kernel on binary inputs.

**Table 9.** Fidelity kernel on the raw indicators: mean off-diagonal kernel value / centred kernel–target alignment, for each bandwidth $c$, and the same for a radial-basis kernel ($\gamma=1/n$). A mean off-diagonal value near zero indicates concentration.

| Task | Qubits | $c=0.25$ | $c=0.5$ | $c=1$ | $c=\pi/2$ | RBF |
| :------------- | ---------: | ----------------: | ----------------: | ----------------: | ----------------: | ----------------: |
| HESP | 5 | 0.149 / 0.025 | 0.148 / 0.024 | 0.154 / 0.023 | 0.139 / 0.029 | 0.669 / 0.021 |
| Cortez-Por | 8 | 0.126 / 0.014 | 0.142 / 0.013 | 0.090 / 0.016 | 0.076 / 0.016 | 0.731 / 0.027 |
| Cortez-Mat | 8 | 0.112 / 0.015 | 0.119 / 0.012 | 0.075 / 0.015 | 0.069 / 0.016 | 0.710 / 0.016 |
| PCOS | 8 | 0.128 / 0.088 | 0.121 / 0.108 | 0.089 / 0.094 | 0.069 / 0.093 | 0.648 / 0.267 |
| Diabetes | 14 | 0.046 / 0.124 | 0.042 / 0.142 | 0.038 / 0.125 | 0.024 / 0.135 | 0.638 / 0.313 |

**Computation.** Exact simulation of the 14-qubit kernels dominated the cost of the study. Since the kernel between two binary profiles does not depend on the train/test partition, it can be simulated once per task; doing so on a GPU reduced the wall time of the most expensive configuration from 834 s to 32 s. The cached kernels agree with those recomputed in every partition to within $10^{-13}$; all 28 pipelines that do not use the cached block are reproduced bit for bit, and the affected pipeline changes by 0.0009 in AUROC, a consequence of the support-vector solver stopping at a tolerance of $10^{-3}$. Table 10 compares the two back-ends directly. No part of this constitutes a quantum speed-up: all quantum results are classical simulations.

**Table 10.** State-vector kernel simulation: one CPU core versus GPU (NVIDIA GeForce RTX 4060 (8.0 GB), CuPy 14.2.0), 250 inputs, double precision.

| Qubits | Inputs | CPU (s) | GPU (s) | Speed-up | Max. abs. difference |
| ---------: | ---------: | --------: | --------: | -----------: | -------------: |
| 4 | 250 | 0.010 | 0.004 | 2.3× | 1.8e-15 |
| 8 | 250 | 0.008 | 0.005 | 1.8× | 9.1e-15 |
| 12 | 250 | 0.368 | 0.027 | 13.7× | 1.6e-14 |
| 14 | 250 | 1.766 | 0.119 | 14.8× | 3.5e-14 |
| 16 | 250 | 7.644 | 0.525 | 14.6× | 1.6e-13 |

## 6.7 Sensitivity analyses

**Table 11.** Sensitivity analyses (AUROC): alternative outcome definitions for HESP and the diabetes file as distributed, in which more than half of the rows are exact duplicates.

| Task | Setting | $N$ | Positives | Raw, LR | Count (a-priori) | Count (oriented) | Additive | 2-additive | Raw, RF |
| :----------------------------- | :---------- | --------: | ------------: | --------: | -------------: | -------------: | -----------: | -------------: | --------: |
| HESP (Fail only) | A | 145 | 8 | 0.664 | 0.622 | 0.692 | 0.666 | 0.653 | 0.542 |
| HESP (Fail only) | B | 145 | 8 | 0.762 | 0.779 | 0.765 | 0.752 | 0.752 | 0.809 |
| HESP (grade ≤ DC) | A | 145 | 67 | 0.615 | 0.582 | 0.617 | 0.609 | 0.606 | 0.582 |
| HESP (grade ≤ DC) | B | 145 | 67 | 0.845 | 0.825 | 0.837 | 0.843 | 0.845 | 0.835 |
| Diabetes (with duplicates) | A | 520 | 320 | 0.946 | 0.798 | 0.880 | 0.945 | 0.963 | 0.991 |
| Diabetes (with duplicates) | B | 520 | 320 | 0.972 | 0.876 | 0.921 | 0.972 | 0.983 | 0.998 |

*Outcome definition.* With the outcome "Fail only" (eight positives among 145; the outcome used in the SHAP analysis of [@fatima2026]) the HESP estimates are highly uncertain: AUROC ranges from 0.54 to 0.81 across the pipelines of Table 11, with a standard deviation over repetition means of up to 0.07. With "grade at most DC" the pattern of Section 6.4 is reproduced: the a-priori count is below the raw indicators (−0.033 and −0.020) and interactions add nothing (−0.003 and +0.001).

*Duplicate records.* Analysing the diabetes file as distributed, with its 269 duplicate rows, inflates every flexible model: the random forest reaches an AUROC of 0.991 instead of 0.961 in Setting A, and comparisons that are null on the de-duplicated data become "significant" — gradient boosting over logistic regression (+0.033, Holm-adjusted $p<0.05$) and the 2-additive over the additive capacity (+0.011). Likewise ten and seven of 91 interaction indices acquire bootstrap intervals that exclude zero, against none without duplicates. Apparent evidence for interactions and for complex models can thus be manufactured by duplicated records alone, which is a further reason to audit data before modelling.


## 6.8 A large-sample test: the Open University data

The five tasks above are too small to detect weak interactions. To examine the hierarchy where sample size is not the limiting factor, we applied it to the Open University Learning Analytics Dataset [@kuzilek2017; @uci349], following a plan that was written down before any result was seen (file `oulad_plan.md` in the supplementary material). The plan fixed the population, the outcome, the indicators, the protocol and five criteria for saying that learned capacity fusion "works".

*Design.* The unit is one student registration in one module presentation; the prediction is made at the end of day 28 and concerns whether the student will fail or withdraw. Registrations withdrawn by day 28 are excluded, which leaves 27,522 registrations of 24,832 students, 44.1% of them with the adverse outcome. The dataset contains almost no native yes/no items, so the indicators are *constructed*: of the 20 activity types of the virtual learning environment, the five offered in all seven modules (forum, home page, module content, resources, sub-pages) each give the indicator "used at least once up to day 28". Covariates in Setting B are the demographic and registration variables with module and presentation. Because 2,571 students registered more than once, folds are grouped by student in the outer and the inner loop; the protocol is 5 × 5-fold nested cross-validation. Support vector machines, $k$-nearest neighbours and quantum kernels are not run at this size. There are 1,573 training observations per parameter of the 2-additive class, against fewer than twenty in the tasks of Section 6.1, so estimation is no longer the constraint. As an additional reference, written into the analysis script before it was run, the same folds are used to fit models on the logarithm of the click *counts* behind the five indicators.

**Table 12.** Open University data (27,522 registrations; 5 × 5-fold nested cross-validation grouped by student). Upper part: AUROC, mean ± standard deviation of the repetition means. Lower part: paired differences; an asterisk marks Holm-adjusted $p<0.05$, and P(equivalent) is the posterior probability that the difference lies within ±0.01.

| Pipeline | Setting A (indicators only) | Setting B (with covariates) |
| :------------------------------ | ------------------: | ------------------: |
| Yes/no indicators, LR | 0.5952 ± 0.0000 | 0.6972 ± 0.0002 |
| Count of indicators, LR | 0.5943 ± 0.0000 | 0.6962 ± 0.0002 |
| Learned symmetric capacity | 0.5943 ± 0.0000 | 0.6970 ± 0.0002 |
| Learned additive capacity | 0.5953 ± 0.0000 | 0.6972 ± 0.0002 |
| Learned 2-additive capacity | 0.5953 ± 0.0000 | 0.6978 ± 0.0003 |
| Learned general capacity | 0.5951 ± 0.0001 | 0.6978 ± 0.0002 |
| Yes/no indicators, GBM | 0.5951 ± 0.0001 | 0.7027 ± 0.0008 |
| Click counts, LR | 0.6715 ± 0.0001 | 0.7361 ± 0.0001 |
| Click counts, GBM | 0.6833 ± 0.0007 | 0.7408 ± 0.0002 |

| Difference in AUROC | Setting A | P(equivalent) | Setting B | P(equivalent) |
| :-------------------------------- | ------------: | ----------------: | ------------: | ----------------: |
| Count − yes/no indicators | −0.0009\* | 1.00 | −0.0010\* | 1.00 |
| Additive − count | +0.0010\* | 1.00 | +0.0011\* | 1.00 |
| 2-additive − additive | 0.0000 | 1.00 | +0.0006\* | 1.00 |
| General − additive | −0.0002 | 1.00 | +0.0005 | 1.00 |
| 2-additive − LR on indicators | +0.0001 | 1.00 | +0.0006\* | 1.00 |
| GBM − LR on indicators | −0.0001 | 1.00 | +0.0054\* | 1.00 |
| Click counts − yes/no (LR) | +0.0763\* | 0.00 | +0.0389\* | 0.00 |
| Click counts − yes/no (GBM) | +0.0882\* | 0.00 | +0.0381\* | 0.00 |

**All binary representations are equivalent.** Counting, counting after orientation (identical here, because all five indicators turn out to be protective), the learned symmetric, additive, 2-additive and general capacities and logistic regression on the raw indicators differ by at most 0.0011 in AUROC; gradient boosting on the same indicators adds at most 0.0054. Every one of these comparisons lies inside the region of practical equivalence with posterior probability of at least 1.00 (Table 12). Several of these differences are statistically significant — the 2-additive capacity improves on the additive one by +0.0006 in Setting B (95% interval +0.0002 to +0.0010) — which illustrates, with 27,522 observations, the gap between a detectable difference and a relevant one.

**Interactions become detectable and remain irrelevant.** In Setting B three of the ten interaction indices have bootstrap intervals that exclude zero: resources with sub-pages (−0.14; interval −0.23 to −0.06), module content with resources (−0.14; interval −0.17 to −0.05) and the forum with sub-pages (−0.13; interval −0.25 to −0.01). All are negative, that is, they describe redundancy between ways of engaging with the module. These are the only interactions supported anywhere in this study, and they change discrimination by less than one thousandth. In Setting A the lasso term sets every interaction to zero.

**Importance is unequal but not very unequal.** The Shapley values in Setting A range from 0.11 to 0.29 (four of five intervals exclude $1/n$), led by use of the forum (0.29; interval 0.27–0.31); the direction of every indicator is the same in all bootstrap resamples. This explains why counting costs so little here: when the indicators point the same way with broadly similar weights, a symmetric capacity is an adequate approximation. It is the circumstance in which a count-based index is defensible, and the learned capacity is what shows that it holds.

**The costly step is the dichotomy, not the fusion.** Keeping the click counts instead of the yes/no indicators raises AUROC by +0.076 (logistic regression) and +0.088 (gradient boosting) in Setting A, and by +0.039 and +0.038 in Setting B. Far more is lost by reducing engagement to yes/no than can be gained by any way of combining the yes/no values. For data of this kind a method built on binary indicators is therefore the wrong starting point, however the indicators are fused.

**Pre-specified criteria.** Of the five criteria fixed in advance, the test meets three in Setting A and two in Setting B. Importance is unequal (W3) and the 2-additive model is not worse than logistic regression (W5) in both settings; the read-out is stable across folds in Setting A (W4: Kendall correlation 0.77) but not in Setting B (0.63, against 0.93 for the additive class). The two criteria that concern prediction fail in both settings: learning weights improves on counting by only +0.0010 and +0.0011, far below the threshold of 0.01 (W1), and interactions add 0.0000 and +0.0006 (W2). Read together, the large-sample test sharpens the conclusions of Section 6.4 rather than changing them: learned capacities match the simplest reference, describe importance reliably in their additive form, can detect non-additivity when there are enough data — and do not predict better.


# 7. Discussion

## 7.1 What fusing binary indicators amounts to

Every monotone rule that turns a group of yes/no indicators into one score is a Choquet integral, and rules differ only in the capacity they use (Proposition 1). Counting — whatever graded values are attached to the counts — is the choice of a symmetric capacity. It asserts that all indicators are equally important and interchangeable, and it leaves no parameter by which data could contradict that assertion. Our experiments show both sides of this. The assertion is rejected wherever the indicators carry signal: importances differ several-fold for PCOS and diabetes, and for the Portuguese grades one indicator dominates. And its cost is measurable: counting lowered AUROC by up to 0.14, while re-tuning the graded values (the symmetric class) recovered nothing and unequal weights recovered everything. The step that matters is from "how many" to "which", not from "binary" to "graded".

Fusion cannot add information (Proposition 4); its only possible benefit is parsimony. With a handful of indicators and a few hundred observations, logistic regression is already parsimonious enough: the additive capacity, which is that model under a sign constraint, matched it everywhere. Interaction terms were not supported by any of the five datasets, although richer classifiers found additional structure in one of them. We do not conclude that indicators never interact, only that these data cannot show it, and the simulation of Section 4.2 indicates why: precise estimation of even a 2-additive capacity on four indicators takes thousands of observations. The large-sample test of Section 6.8 completes the picture. With 27,522 registrations, three redundancy interactions are detected — and they change AUROC by +0.0006. Non-additivity can be real and still not matter for prediction. The same test shows the other side of the symmetry assumption: where indicators point the same way with similar weights, counting costs almost nothing (−0.0009).

A practical recommendation follows. Before fusing anything, ask whether the indicators should be binary at all: on the Open University data, reducing click counts to yes/no cost 0.038 to 0.088 in AUROC, many times more than any choice of fusion rule could recover. If a single score is then wanted — to communicate a risk index, or to economise on inputs — it should be an additive capacity with learned weights, reported with the Shapley values and their intervals. The symmetric alternative should be used only when the intervals are compatible with equal importance and the application values simplicity over accuracy. The learned capacity is then best seen as a diagnostic: it tests the assumption on which count-based indices silently rest.

## 7.2 On the label "multi-valued logic"

The published scheme is presented as fuzzy three-valued and four-valued logic. It defines no connectives, no truth-functional semantics and no membership functions; the adjectives refer to the number of indicators combined, and the output takes four or five values. Mathematically it is an aggregation function, and a degenerate one. Naming it for what it is matters beyond pedantry, because the aggregation literature already contains the tools — capacities, Shapley values, interaction indices, $k$-additivity — that expose its assumptions in two lines (Corollary 1).

## 7.3 On quantum kernels for small tabular data

Nothing in our results supports a quantum advantage, and Remark 2 explains why none should be expected in this setting. Binary indicators form a finite domain on which every non-degenerate kernel is universal; the quantum kernel therefore competes only through its inductive bias, which on these data was no better aligned with the labels than that of a radial-basis kernel and was concentrated even at the smallest bandwidth. Fusing the indicators first, as the original study advocates, reduces the register to a size at which the kernel has an explicit low-dimensional classical feature map; the quantum step then post-processes a classical score and, at a fixed decision threshold, degrades it. Our quantum results are simulations without hardware noise, which can only flatter the quantum models. Claims of advantage from accuracy tables on such problems should be read with the caution urged in [@bowles2024; @schuld2022].

## 7.4 Lessons for evaluation practice

The re-evaluation required no access to the original code, only checks that any author, reviewer or reader can run in minutes. We suggest them as routine for studies on small tabular data.

1. *Trace the data to its primary source and compare the codebook.* The mislabelled columns of Section 5.1 are visible in a cross-tabulation of the file against the documented original.
2. *State the target, the split and the baseline.* The majority-class rate turns an accuracy of 0.945 from a success into a non-result.
3. *Compute the plug-in ceiling.* For discrete features the largest accuracy attainable by any classifier on the sample is a one-line computation, and a reported accuracy above it signals an error (Proposition 4).
4. *Check that reported accuracies are attainable.* An accuracy must be a multiple of $1/n_{\text{test}}$.
5. *Remove duplicate records before splitting.* More than half of the rows of one public dataset used here were duplicates, and they alone made null comparisons significant (Section 6.7).
6. *Estimate performance by nested resampling and compare models with tests that respect the dependence between folds.*

Three of the datasets involved in this study — the derivative used in the original paper, its first validation set and the diabetes file — turned out to be defective in different ways. Together with the audit of clinical Kaggle datasets in [@gibson2026], this suggests that the reliability of small public datasets deserves the scrutiny usually reserved for models.

## 7.5 Limitations

*Re-evaluation.* We did not have the code of [@fatima2026]. We examined every monotone reading of the undefined target but not arbitrary groupings of grades, and we used default hyper-parameters in the hold-out simulation (the plug-in ceiling does not depend on them). Our statement that a rule-generated label would reproduce the published numbers is an illustration of a possible mechanism, not a finding about what was done.

*Data.* The five primary tasks are small to moderate ($N\le649$) and from two domains; on their own they have little power to detect interactions. The large-sample test removes that limitation but relies on indicators that we constructed from click logs, with one cut-off day and five activity types; other constructions may behave differently. Indicator groups were fixed by rule; other groupings may behave differently. PCOS and Diabetes are themselves public datasets with limited documentation; we use them to compare methods, and the importance rankings in Section 6.5 should not be read as clinical evidence. On HESP no method detects a usable signal, so that task informs the re-evaluation but hardly the comparison of fusion rules.

*Method.* Capacities are monotone, so protective indicators must be re-oriented; the orientation is estimated and is unstable for weak indicators. Non-monotone interactions lie outside the class, which is one reason a random forest can do better. Regularisation was selected from a small grid.

*Quantum kernels.* We studied one feature map with two repetitions and at most 16 qubits, by noiseless simulation. Trainable or problem-specific embeddings might behave differently; our conclusions are limited to the configuration proposed in the work we re-evaluate and its direct generalisation.

*Inference.* The corrected resampled $t$-test is approximate, the region of practical equivalence (±0.01) is a convention, and corrections for multiplicity were applied within, not across, tasks.

# 8. Conclusion

Count-based "fuzzy multi-valued" fusion of binary indicators is an ordered weighted average: a symmetric Choquet integral that presumes equal importance and cannot add information. The evidence published in its favour does not survive examination — the underlying data file mislabels seven of its columns, the reported accuracies cannot be reproduced under any reading of the target, and one of them exceeds what the features can support. In a controlled evaluation on five datasets, counting never helped and sometimes cost a great deal; learning unequal weights restored the performance of ordinary logistic regression; pairwise interactions and quantum kernels brought no detectable benefit. A pre-planned test on 27,522 student registrations confirmed this with ample power: interactions could be detected there, and they left prediction unchanged. The constructive outcome is modest but usable: a convex estimator for additive and 2-additive capacities whose Shapley read-out tests the equal-importance assumption directly, and a short list of checks — provenance, baseline, plug-in ceiling, attainability, duplicates — that would have prevented the claims re-examined here.

# CRediT authorship contribution statement

[AUTHORS: list each author with the roles actually performed, for example "**First Author:** Conceptualization, Methodology, Validation, Writing – review & editing. **Second Author:** Supervision, Writing – review & editing."]

# Declaration of competing interest

[AUTHORS: confirm or replace.] The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

# Funding

[AUTHORS: confirm or replace with the funder and grant number.] This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

# Data availability

All data analysed in this study are public: UCI Machine Learning Repository datasets #856, #320, #529 and #349 [@uci856; @uci320; @uci529; @uci349] and the Kaggle files [@kaggle_student_classification; @kaggle_haseeb; @kaggle_pcos]. The complete code, the download script with file checksums, every intermediate result (out-of-fold predictions for all pipelines, audit reports, bootstrap capacities) and the script that fills each number of this article from those results are available at [AUTHORS: repository name, DOI and link, for example Zenodo or Mendeley Data]. Theoretical statements are verified by `04_verify_theory.py`; the quantum simulator is validated against Qiskit by `05_check_quantum.py`.

# Declaration of generative AI and AI-assisted technologies in the manuscript preparation process

During the preparation of this work the author(s) used Claude (Anthropic) in order to draft and organise the text and to check the manuscript against the reported results. After using this tool, the author(s) reviewed and edited the content as needed and take(s) full responsibility for the content of the published article. The use of the same tool for code development and data analysis is described in Section 6.3. [AUTHORS: this statement may be submitted only after you have reviewed, verified and revised the whole manuscript yourselves; adapt the wording to what you actually did.]

# Acknowledgements

We thank the creators of the public datasets used in this study, in particular N. Yılmaz and B. Şekeroğlu for the documented original of the student dataset.

# References
