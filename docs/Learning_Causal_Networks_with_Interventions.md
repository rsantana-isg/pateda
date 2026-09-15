The short answer is **yes, absolutely**. In fact, interventions are not just *useful* for learning Bayesian networks; they are **essential** for learning *causal* Bayesian networks (as opposed to merely probabilistic ones). 

However, there is a crucial nuance: **Standard Bayesian network structure learning** (which learns *associational* DAGs) does not require interventions. But **Causal Bayesian network structure learning** (which learns *interventional* DAGs) relies heavily on them.

Here is exactly how interventions fit into BN learning algorithms today:

### 1. The Fundamental Problem Interventions Solve
Standard BN learning from purely observational data can only identify a graph up to a **Markov Equivalence Class** (MEC). This means you cannot distinguish between graphs like \( X \rightarrow Y \) and \( Y \rightarrow X \) because they imply the exact same conditional independencies. 

Interventions break this symmetry. When you intervene on \( X \) (forcing \( X=x \)), you remove its incoming edges. If the conditional distribution of \( Y \) changes *after* you intervene on \( X \), you know definitively that \( X \) causes \( Y \). Therefore, **interventions are the primary tool for orienting edges** (determining arrow direction) that observational data leaves ambiguous.

---

### 2. How Learning Algorithms Incorporate Interventions
Yes, there is a thriving subfield of algorithms specifically designed for this. They are generally called **Active Learning** or **Interventional Structure Learning** algorithms. They fall into three main categories:

- **Constraint-based algorithms with interventional data (e.g., Interventional PC):** 
  These algorithms use statistical tests (like the Chi-square or G-square test) on both observational and interventional datasets. When you intervene on a node \( I \), you create a new "mutilated" probability distribution. The algorithm runs conditional independence (CI) tests on this new distribution. If a CI test that held in the observational data *no longer holds* in the interventional data, the algorithm knows the edge must point into the intervened node.

- **Score-based algorithms with interventional data (e.g., Bayesian Interventional Scoring):**
  Standard score-based algorithms (like Greedy Equivalence Search - GES) search over DAGs to maximize a likelihood score (like BIC). Researchers have developed **interventional likelihood scores** (e.g., the BGe score extended for interventions). The algorithm treats the interventional samples differently from observational ones: it computes the likelihood of the observational data using the full joint distribution, but computes the likelihood of the interventional data *without* including the probability of the intervened variable's parents. The search algorithm then uses this hybrid score to find the best DAG.

- **Active/Sequential Intervention Design (e.g., A* lasso, CIDRE, or Entropy-based methods):**
  These algorithms don't just *use* interventions; they *actively choose* which interventions to perform next. The algorithm learns a preliminary graph from observational data, calculates which remaining edge orientations are most uncertain (have the highest entropy), and then suggests a specific intervention (e.g., "Intervene on Variable 5") that will provide the maximum information to disambiguate the graph. This is heavily used in biology (gene regulatory networks) because lab experiments are expensive.

---

### 3. Real-World Algorithms You Can Look Up
If you are looking for specific, named algorithms that incorporate interventions, here are the most prominent ones:

- **ICP (Invariant Causal Prediction):** Learns the *direct* causes of a specific target variable by using interventions (or environmental changes) to find features whose predictive distribution remains invariant across different experimental conditions.
- **IGSP (Interventional Greedy Equivalence Search):** An extension of the classic GES algorithm that takes both observational and interventional data as input and outputs a complete causal DAG (not just an equivalence class).
- **Bayesian Active Learning for Causal Discovery (e.g., the work by Murphy or Tong & Koller):** Uses a Bayesian posterior over graphs and scores the expected utility of performing a specific intervention before actually doing it.
- **Differentiable Causal Discovery (e.g., DAG-GNN, NOTEARS with interventions):** Recent gradient-based methods have been extended to incorporate interventional data by modifying the loss function to account for the missing incoming edges during interventional samples.

---

### 4. The Crucial Caveat: Sample vs. Structure Interventions
In the literature, there is a major distinction that affects which algorithm you use:

- **Single-vertex interventions (Perfect/Do-interventions):** You force *one* variable to a specific value. Algorithms handle this easily by simply deleting that row from the factorized likelihood.
- **Hard interventions** (you fix \( X \) to \( x \)) vs. **Soft interventions** (you change the conditional distribution \( P(X|Parents) \) without fixing it to a single value, e.g., via a drug that alters the relationship).
- **Targeted interventions** (you know which variable you intervened on) vs. **Unknown interventions** (you only know that *some* intervention happened, but not on which node—a problem tackled by algorithms like *Intervention-Corrected MLE*).

---

### Conclusion
To directly answer your question: **Yes, BN learning algorithms that incorporate interventions are not just theoretical—they are actively used in genomics, pharmacology, and economics.** 

But remember this golden rule: 

- If you only have **observational** data, you learn a *probabilistic* BN (an MEC). 
- If you have **interventional** data, you can learn a *causal* BN (a fully oriented DAG). 

Today, the most cutting-edge algorithms are hybrid: they start with a small amount of observational data to narrow down the possibilities, then use active learning to strategically choose which variables to intervene on to finish the job with the fewest possible experiments.
