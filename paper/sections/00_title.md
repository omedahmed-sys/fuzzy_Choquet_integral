---
title: "Fuzzy multi-valued fusion of binary indicators is a symmetric Choquet integral: theory, re-evaluation and learned alternatives"
author: "[First Author]^a,\\*^, [Second Author]^b^"
---

^a^ [Department, University, Street, City, Postcode, Country]

^b^ [Department, University, Street, City, Postcode, Country]

^\*^ Corresponding author. E-mail address: [e-mail address] ([F. Author]).

**Abstract**

Fusing several yes/no indicators into one graded score has been promoted as "fuzzy three-valued and four-valued logic", with reported accuracy gains from 0.65 to 0.99 on a 145-student dataset and a claimed quantum advantage. We analyse what such rules compute, test whether the published evidence is reproducible, and evaluate principled alternatives. *Theory.* Count-based fusion is a Choquet integral with respect to a symmetric capacity, i.e. an ordered weighted average; the published four-valued rule is the arithmetic mean. Symmetry forces equal Shapley importance, and no fusion rule can add information about the outcome. *Re-evaluation.* In the public file behind the original data, seven columns are recodings of other source variables. Under every reading of the undefined target, fusion changes hold-out accuracy by {{rep.gain_min}} to {{rep.gain_max}}, and the reported 0.99 exceeds the highest accuracy attainable from the fused features ({{rep.ceiling_max_fused3v}}). *Evaluation.* On five datasets under nested cross-validation, count-based fusion never improved on the raw indicators and reduced the area under the ROC curve (AUROC) by up to {{abs.count_loss_max}}; learned unequal weights restored the performance of logistic regression; 2-additive capacities added no detectable gain; quantum kernels simulated with up to 16 qubits never outperformed a radial-basis kernel. A pre-planned test on {{ou.n}} student registrations confirmed the pattern: interactions became detectable but changed AUROC by less than 0.001, whereas reducing click counts to yes/no indicators cost {{ou.counts.min}} to {{ou.counts.max}}. Learned capacities are useful as an interpretable test of the equal-importance assumption, not as a route to higher accuracy.

**Keywords:** Choquet integral; Ordered weighted averaging; Feature fusion; Quantum kernel; Reproducibility; Student performance prediction
