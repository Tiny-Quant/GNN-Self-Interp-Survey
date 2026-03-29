# A Survey of Self-Interpretable Graph Neural
Network Models

## Abstract 

Deep neural networks have demonstrated outstanding performance across a
variety of domains, including computer vision and natural language
processing. However, their effectiveness often relies on massive
architectures with billions of parameters and complex non-linear
relationships, limiting transparency and trust in critical applications
such as healthcare, finance, and criminal justice. Graph Neural Networks
(GNNs) have emerged as a powerful paradigm for learning from structured
relational data, with notable successes in molecular property
prediction, protein classification, and digital pathology. Yet, their
inherent complexity often obscures the reasoning behind their
predictions. Although recent research has extensively explored post-hoc
explanation techniques for GNNs, comparatively little attention has been
devoted to models that are interpretable by design. This imbalance is
problematic, as post-hoc explanations can provide plausible but
misleading accounts of model reasoning. In this survey, we present a
comprehensive and systematic review of self-interpretable GNNs---models
that generate intrinsically understandable predictions without external
explanation methods. We (i) formalize the concept of
self-interpretability and propose evaluation criteria, (ii) introduce a
new taxonomy of methods organized by predictive and interpretative
mechanisms, (iii) unify the mathematical formulations of existing
approaches into a common framework, and (iv) provide a reproducible
benchmarking environment based on PyTorch Geometric. We further conduct
an empirical comparison across overlapping datasets, offering insight
into common patterns, methodological trade-offs, and open challenges for
the development of transparent graph learning models.

## Reproducibility 

All reproducible results can be found in ./repoducibility/reproducibility-check.ipynb. 


