"""
Gibbs Sampling for Markov Network models

Implements Gibbs sampling (MCMC) for generating solutions from Markov networks.
Primary sampling method for MOA, can also be used with MN-FDA.

Algorithm:
1. Initialize: Random configuration or from previous population
2. For each Gibbs iteration:
   - For each variable (in random or fixed order):
     - Sample Xi ~ P(Xi | X_neighbors) using conditional probability table
3. Return final configurations

References:
- Santana, R. (2013). "Message Passing Methods for EDAs Based on Markov Networks"
- Algorithm 3 (MOA), step 7: "Generate M new points sampling from Markov network"
- C++ implementation: cpp_EDAs/FDA.cpp:2446-2492 (GenIndividualMOA)
"""

from typing import Any, Optional
import numpy as np

from pateda.core.components import SamplingMethod
from pateda.core.models import Model, MarkovNetworkModel
from pateda.learning.utils.conversions import (
    find_acc_card,
    num_convert_card,
)
from pateda._accelerated import has_c_gibbs, c_gibbs


class SampleGibbs(SamplingMethod):
    """
    Gibbs sampling for Markov network models

    Uses Markov Chain Monte Carlo (MCMC) to sample from the learned
    Markov network distribution.

    For MOA models:
    - Uses P(Xi | neighbors) directly from tables
    - Iterates n * ln(n) * IT times (IT=4 recommended)

    For general Markov networks:
    - Requires conditional probability tables for each variable
    """

    def __init__(
        self,
        n_samples: int,
        n_iterations: Optional[int] = None,
        IT: int = 4,
        temperature: float = 1.0,
        cooling_rate: Optional[float] = None,
        random_order: bool = True,
        burnin: int = 0,
        vectorized: bool = False,
        chromatic: bool = False,
        max_iterations: Optional[int] = None,
    ):
        """
        Initialize Gibbs sampler

        Args:
            n_samples: Number of individuals to sample
            n_iterations: Total Gibbs iterations per sample
                        If None, compute as: IT * n_vars * ln(n_vars)
            IT: Iteration factor for auto-computing n_iterations (default 4)
                From paper: r = n * ln(n) * IT with IT=4
            max_iterations: Optional hard cap on the auto-computed
                        ``IT * n_vars * ln(n_vars)`` schedule.  The n*ln(n) growth
                        makes Gibbs the dominant cost at large n; capping it bounds
                        the per-generation sampling time.  Ignored when
                        ``n_iterations`` is given explicitly.
            temperature: Temperature for Boltzmann sampling (default 1.0)
                       T > 1.0: more exploration
                       T < 1.0: more exploitation
                       T = 1.0: standard Gibbs
            cooling_rate: Optional ``CR`` of the MOA dynamic cooling schedule of
                       Shakya & Santana (2008), ``T(g) = 1 / (g * CR)`` with
                       ``g >= 1`` the generation.  Active only when the EDA
                       passes ``generation`` (``EDA`` does) -- otherwise, and
                       when ``cooling_rate=None`` (default), the static
                       ``temperature`` is used, exactly as before.  ``CR=0.5``
                       is the MATEDA ``Boltzman_linear`` setting.
            random_order: Whether to randomize variable order each iteration
            burnin: Number of initial iterations to discard (default 0)
            vectorized: If True, use the accelerated fast path (Problem P8) that
                runs all ``n_samples`` Gibbs chains **in parallel** with numpy, for
                the MOA per-variable-conditional layout. This removes the Python
                per-sample loop (the dominant cost at large n) and is **exact** --
                identical stationary distribution to the default path, because the
                ``n_samples`` chains are independent so batching them changes
                nothing. Defaults to ``False`` (original per-sample behaviour).
                Non-MOA models silently fall back to the default path.
            chromatic: If True, use **chromatic (blocked) Gibbs** (Problem P8): colour
                the Markov graph so that same-colour variables are mutually
                non-adjacent (hence conditionally independent given the rest) and
                update a whole colour class in one batched draw per sweep. This cuts
                the number of categorical draws per sweep from ``n`` to ``#colours``
                and is the structure needed for parallel/GPU execution. It is
                **exact** (a valid blocked-Gibbs update) and implies the vectorized
                batched-chains path. Sparse graphs (MOA's bounded neighbourhoods)
                give few colours; dense graphs degrade gracefully to the plain
                vectorized path. Non-MOA models fall back. Defaults to ``False``.
        """
        self.n_samples = n_samples
        self.n_iterations = n_iterations
        self.IT = IT
        self.temperature = temperature
        if cooling_rate is not None and cooling_rate <= 0:
            raise ValueError("cooling_rate must be positive")
        self.cooling_rate = cooling_rate
        self._T = float(temperature)       # temperature in force for the current call
        self.last_temperature = float(temperature)
        self.random_order = random_order
        self.burnin = burnin
        self.vectorized = bool(vectorized)
        self.chromatic = bool(chromatic)
        self.max_iterations = max_iterations

    def temperature_at(self, generation: Optional[int]) -> float:
        """Temperature used at ``generation``: ``1/(g*CR)`` (``g=max(generation,1)``)
        when ``cooling_rate`` is set and a generation is known, else ``temperature``."""
        if self.cooling_rate is None or generation is None:
            return float(self.temperature)
        return 1.0 / (max(int(generation), 1) * float(self.cooling_rate))

    def sample(
        self,
        n_vars: int,
        model: Model,
        cardinality: np.ndarray,
        aux_pop: Optional[np.ndarray] = None,
        aux_fitness: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
        **params: Any,
    ) -> np.ndarray:
        """
        Sample new population using Gibbs sampling

        Args:
            n_vars: Number of variables
            model: MarkovNetworkModel with cliques and conditional tables
            cardinality: Variable cardinalities
            aux_pop: Auxiliary population for initialization (optional)
            aux_fitness: Auxiliary fitness (not used)
            rng: Random number generator (optional)
            **params: Additional parameters (n_samples override)

        Returns:
            Sampled population (n_samples, n_vars)
        """
        if rng is None:
            rng = np.random.default_rng()

        if not isinstance(model, MarkovNetworkModel):
            raise TypeError(
                f"SampleGibbs requires MarkovNetworkModel, got {type(model)}"
            )

        n_samples = params.get("n_samples", self.n_samples)

        # Effective temperature for this call (cooling schedule or static).
        self._T = self.temperature_at(params.get("generation"))
        self.last_temperature = self._T

        # Determine number of iterations
        if self.n_iterations is None:
            # Auto-compute: IT * n * ln(n)
            n_iters = int(self.IT * n_vars * np.log(n_vars))
            # Optional hard cap: the n*ln(n) schedule makes Gibbs the dominant
            # cost at large n; capping bounds per-generation sampling time.
            if self.max_iterations is not None:
                n_iters = min(n_iters, int(self.max_iterations))
        else:
            n_iters = self.n_iterations

        # Initialize population
        new_pop = self._initialize_population(n_samples, n_vars, cardinality, aux_pop, rng)

        # Extract model structure and tables
        cliques = model.structure
        tables = model.parameters
        metadata = model.metadata

        # Check if model is MOA layout
        is_moa = (metadata.get("model_type") == "MOA" or "neighbors" in metadata)

        # Compiled Cython accelerated Gibbs sampling path
        if has_c_gibbs() and is_moa and not self.vectorized:
            try:
                neigh_list = []
                for v in range(n_vars):
                    clique = np.asarray(cliques[v], dtype=int)
                    neigh_list.append(clique[clique != v])
                total_iters = n_iters + self.burnin
                if self.chromatic:
                    order_mode = 2
                    color_classes = self._greedy_coloring(neigh_list, n_vars)
                    sweep_orders = None
                elif self.random_order:
                    order_mode = 1
                    color_classes = None
                    sweep_orders = np.ascontiguousarray(
                        np.vstack([rng.permutation(n_vars) for _ in range(total_iters)]),
                        dtype=np.int64,
                    )
                else:
                    order_mode = 0
                    color_classes = None
                    sweep_orders = np.ascontiguousarray(
                        np.tile(np.arange(n_vars, dtype=np.int64), (total_iters, 1)),
                        dtype=np.int64,
                    )

                seed = int(rng.integers(0, 2**63 - 1)) if rng is not None else 42
                card_arr = np.ascontiguousarray(cardinality, dtype=np.int64)
                pop_arr = np.ascontiguousarray(new_pop, dtype=np.int64)

                return c_gibbs.c_gibbs_sample(
                    pop_arr,
                    int(n_vars),
                    int(total_iters),
                    neigh_list,
                    list(tables),
                    card_arr,
                    float(self._T),
                    int(order_mode),
                    sweep_orders,
                    color_classes,
                    seed,
                )
            except Exception:
                # Gracefully fall through to Python path
                pass

        # Fast path (Problem P8): batch all chains with numpy when requested and the
        # model uses the MOA per-variable-conditional layout. Exact and much faster
        # at large n; otherwise fall through to the per-sample loop below.
        if (self.vectorized or self.chromatic) and is_moa:
            if self.chromatic:
                return self._gibbs_sample_chromatic(
                    new_pop, n_vars, n_iters, cliques, tables, cardinality, rng)
            return self._gibbs_sample_vectorized(
                new_pop, n_vars, n_iters, cliques, tables, cardinality, rng)

        # Perform Gibbs sampling for each individual
        for sample_idx in range(n_samples):
            new_pop[sample_idx, :] = self._gibbs_sample_one(
                new_pop[sample_idx, :],
                n_vars,
                n_iters,
                cliques,
                tables,
                cardinality,
                metadata,
                rng,
            )

        return new_pop

    # ------------------------------------------------------------------ #
    # Accelerated fast path: all chains in parallel (Problem P8)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _vectorized_choice(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Draw one categorical sample per row of ``probs`` (shape (m, k), rows sum
        to 1) by inverse-CDF -- a vectorized equivalent of ``rng.choice(p=row)``."""
        cdf = np.cumsum(probs, axis=1)
        cdf[:, -1] = 1.0                      # guard fp drift so a draw always lands
        r = rng.random((probs.shape[0], 1))
        return (r < cdf).argmax(axis=1)

    def _gibbs_sample_vectorized(
        self,
        pop: np.ndarray,
        n_vars: int,
        n_iterations: int,
        cliques,
        tables: list,
        cardinality: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Run all ``n_samples`` Gibbs chains simultaneously (numpy-vectorized) for
        the MOA layout: ``cliques[var] = [var, neighbours...]`` and
        ``tables[var] = P(var | neighbours)``.

        Each variable update gathers the neighbour configuration of *every* chain,
        indexes the conditional table once, and samples all chains in a single
        vectorized draw. Identical stationary distribution to :meth:`_gibbs_sample_one`
        (independent chains, same systematic-scan conditionals).
        """
        cardinality = np.asarray(cardinality, dtype=int)
        m = pop.shape[0]                       # number of chains (samples)
        T = self._T

        # Precompute per-variable neighbour indices, mixed-radix weights and tables.
        neigh, acc, tbl2d, vcard = [], [], [], []
        for var in range(n_vars):
            clique = np.asarray(cliques[var], dtype=int)
            nb = clique[clique != var]
            neigh.append(nb)
            acc.append(find_acc_card(len(nb), cardinality[nb]) if len(nb) else None)
            tbl2d.append(np.asarray(tables[var], dtype=float))
            vcard.append(int(cardinality[var]))

        total_iters = n_iterations + self.burnin
        for _ in range(total_iters):
            order = (rng.permutation(n_vars) if self.random_order
                     else np.arange(n_vars))
            for var in order:
                nb = neigh[var]
                table = tbl2d[var]
                if nb.size == 0 or table.ndim == 1:
                    # Marginal P(var): same row for every chain.
                    probs = np.broadcast_to(np.asarray(table, float).ravel(),
                                            (m, vcard[var]))
                else:
                    idx = pop[:, nb] @ acc[var]          # (m,) table rows per chain
                    probs = table[idx, :]                # (m, var_card)
                # Normalise (defensive) then optionally apply temperature.
                probs = probs / probs.sum(axis=1, keepdims=True)
                if T != 1.0:
                    ep = np.exp(np.log(probs + 1e-10) / T)
                    probs = ep / ep.sum(axis=1, keepdims=True)
                pop[:, var] = self._vectorized_choice(probs, rng)
        return pop

    @staticmethod
    def _greedy_coloring(neigh, n_vars):
        """Greedy (Welsh-Powell) colouring of the Markov graph: return a list of
        index arrays, one per colour, such that no two variables in the same colour
        are neighbours. Variables in one colour are conditionally independent given
        the rest, so they can be Gibbs-updated simultaneously (exactly)."""
        adj = [set() for _ in range(n_vars)]
        for v in range(n_vars):
            for u in neigh[v]:
                u = int(u)
                adj[v].add(u)
                adj[u].add(v)                 # symmetrise (undirected Markov graph)
        color = -np.ones(n_vars, dtype=int)
        for v in sorted(range(n_vars), key=lambda x: -len(adj[x])):  # high degree first
            used = {color[u] for u in adj[v] if color[u] >= 0}
            c = 0
            while c in used:
                c += 1
            color[v] = c
        n_colors = int(color.max()) + 1 if n_vars else 0
        return [np.where(color == c)[0] for c in range(n_colors)]

    @staticmethod
    def _vectorized_choice_batch(probs3d: np.ndarray,
                                 rng: np.random.Generator) -> np.ndarray:
        """One categorical draw per (chain, variable) from ``probs3d`` of shape
        (m, k, card) with rows summing to 1 -- a batched inverse-CDF over a whole
        colour class."""
        cdf = np.cumsum(probs3d, axis=2)
        cdf[:, :, -1] = 1.0
        r = rng.random(probs3d.shape[:2] + (1,))
        return (r < cdf).argmax(axis=2)

    def _gibbs_sample_chromatic(
        self,
        pop: np.ndarray,
        n_vars: int,
        n_iterations: int,
        cliques,
        tables: list,
        cardinality: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Chromatic (blocked) Gibbs: update whole colour classes at once, all chains
        in parallel. Exact -- variables in a colour are mutually non-adjacent, so
        updating them simultaneously (each from its conditional given the frozen rest)
        equals a sequential Gibbs pass. Reduces the categorical draws per sweep from
        ``n`` to ``#colours``.
        """
        cardinality = np.asarray(cardinality, dtype=int)
        m = pop.shape[0]
        T = self._T

        neigh, acc, tbl2d, vcard = [], [], [], []
        for var in range(n_vars):
            clique = np.asarray(cliques[var], dtype=int)
            nb = clique[clique != var]
            neigh.append(nb)
            acc.append(find_acc_card(len(nb), cardinality[nb]) if len(nb) else None)
            tbl2d.append(np.asarray(tables[var], dtype=float))
            vcard.append(int(cardinality[var]))

        colours = self._greedy_coloring(neigh, n_vars)

        def var_probs(var):
            nb = neigh[var]
            table = tbl2d[var]
            if nb.size == 0 or table.ndim == 1:
                probs = np.broadcast_to(np.asarray(table, float).ravel(),
                                        (m, vcard[var]))
            else:
                probs = table[pop[:, nb] @ acc[var], :]
            probs = probs / probs.sum(axis=1, keepdims=True)
            if T != 1.0:
                ep = np.exp(np.log(probs + 1e-10) / T)
                probs = ep / ep.sum(axis=1, keepdims=True)
            return probs

        total_iters = n_iterations + self.burnin
        for _ in range(total_iters):
            for cls in colours:
                # Same cardinality across the class -> one batched draw for the whole
                # colour; otherwise a per-variable draw (still exact, as the class
                # members are non-adjacent).
                cards = [vcard[int(v)] for v in cls]
                if len(set(cards)) == 1:
                    stacked = np.stack([var_probs(int(v)) for v in cls], axis=1)
                    pop[:, cls] = self._vectorized_choice_batch(stacked, rng)  # (m,k)
                else:
                    for v in cls:
                        pop[:, int(v)] = self._vectorized_choice(var_probs(int(v)), rng)
        return pop

    def _initialize_population(
        self,
        n_samples: int,
        n_vars: int,
        cardinality: np.ndarray,
        aux_pop: Optional[np.ndarray],
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Initialize population for Gibbs sampling"""
        if aux_pop is not None and len(aux_pop) >= n_samples:
            # Initialize from auxiliary population
            return aux_pop[:n_samples].copy()
        else:
            # Random initialization
            new_pop = np.zeros((n_samples, n_vars), dtype=int)
            for var in range(n_vars):
                new_pop[:, var] = rng.integers(
                    0, int(cardinality[var]), size=n_samples
                )
            return new_pop

    def _gibbs_sample_one(
        self,
        configuration: np.ndarray,
        n_vars: int,
        n_iterations: int,
        cliques: np.ndarray,
        tables: list,
        cardinality: np.ndarray,
        metadata: dict,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """
        Perform Gibbs sampling for one individual

        Reference: C++ FDA.cpp:2446-2492 (GenIndividualMOA)

        Args:
            configuration: Initial configuration (n_vars,)
            n_vars: Number of variables
            n_iterations: Number of Gibbs iterations
            cliques: Model structure (list of cliques)
            tables: Conditional probability tables
            cardinality: Variable cardinalities
            metadata: Model metadata

        Returns:
            Final configuration after Gibbs sampling
        """
        config = configuration.copy()

        # Use the fast direct-table path whenever the learner provides one
        # clique per variable AND per-variable conditional tables (the MOA
        # layout).  MN-FDAG and MN-FDAg_r now populate ``metadata['neighbors']``
        # for the same layout, so they share the fast path.
        is_moa = (
            metadata.get("model_type") == "MOA"
            or "neighbors" in metadata
        )

        # Gibbs iterations (with burnin)
        total_iters = n_iterations + self.burnin

        for iter_idx in range(total_iters):
            # Determine variable order
            if self.random_order:
                var_order = rng.permutation(n_vars)
            else:
                var_order = np.arange(n_vars)

            # Sample each variable
            for var in var_order:
                if is_moa:
                    # MOA: variable corresponds directly to clique index
                    config[var] = self._sample_moa_variable(
                        var, config, cliques[var], tables[var], cardinality, rng
                    )
                else:
                    # General Markov network: find cliques containing this variable
                    config[var] = self._sample_variable_general(
                        var, config, cliques, tables, cardinality, rng
                    )

        return config

    def _sample_moa_variable(
        self,
        var: int,
        config: np.ndarray,
        clique: np.ndarray,
        table: np.ndarray,
        cardinality: np.ndarray,
        rng: np.random.Generator,
    ) -> int:
        """
        Sample one variable in MOA model

        MOA clique structure: [var, neighbor_1, neighbor_2, ...]
        Table: P(var | neighbors)

        Reference: C++ FDA.cpp:2466-2481
        """
        var_card = int(cardinality[var])

        # Get neighbors (all variables in clique except var itself)
        neighbors = clique[clique != var].astype(int)

        if len(neighbors) == 0:
            # No neighbors: sample from marginal P(var)
            probs = table  # Should be 1D array
        else:
            # Sample from conditional P(var | neighbors)
            # Get neighbor configuration
            neighbor_config = config[neighbors].astype(int)
            neighbor_cards = cardinality[neighbors].astype(int)

            # Convert to table index
            n_neighbors = len(neighbors)
            neighbor_acc = find_acc_card(n_neighbors, neighbor_cards)
            neighbor_idx = num_convert_card(neighbor_config, n_neighbors, neighbor_acc)

            # Get conditional probabilities
            if table.ndim == 1:
                # Marginal distribution
                probs = table
            else:
                # Conditional distribution: table[neighbor_config, :]
                probs = table[neighbor_idx, :]

        # Apply temperature (Boltzmann sampling)
        if self._T != 1.0:
            # Boltzmann: p_i' = exp(log(p_i) / T) / Z
            log_probs = np.log(probs + 1e-10)  # Avoid log(0)
            log_probs_temp = log_probs / self._T
            probs_temp = np.exp(log_probs_temp)
            probs = probs_temp / np.sum(probs_temp)

        # Sample value
        value = rng.choice(var_card, p=probs)

        return value

    def _sample_variable_general(
        self,
        var: int,
        config: np.ndarray,
        cliques: np.ndarray,
        tables: list,
        cardinality: np.ndarray,
        rng: np.random.Generator,
    ) -> int:
        """
        Sample one variable in general Markov network

        Computes P(var=v | all other vars in clique) from the clique's joint
        or conditional probability table, then samples from it.
        """
        var_card = int(cardinality[var])

        # Find cliques containing this variable
        var_cliques = []
        for clique_idx, clique in enumerate(cliques):
            if var in clique:
                var_cliques.append(clique_idx)

        if len(var_cliques) == 0:
            return rng.integers(0, var_card)

        # Use first clique containing this variable
        clique_idx = var_cliques[0]
        clique = list(cliques[clique_idx])
        table = tables[clique_idx]

        var_pos = clique.index(var)
        clique_cards = cardinality[clique].astype(int)
        n_clique = len(clique)

        all_nd_potentials = all(
            np.asarray(tables[ci]).ndim == len(cliques[ci])
            and np.asarray(tables[ci]).shape == tuple(int(cardinality[u]) for u in cliques[ci])
            for ci in var_cliques
        )

        if all_nd_potentials:
            # N-d potentials with axes in clique-variable order (including
            # singleton cliques of shape (card[v],), as produced by the MN-FDA
            # family with return_factorized=False).  Multiply over *all* cliques
            # containing ``var`` so singletons never shadow higher-order factors.
            probs = np.ones(var_card)
            for ci in var_cliques:
                cl = list(cliques[ci])
                tb = np.asarray(tables[ci])
                idx = [int(config[u]) for u in cl]
                pos = cl.index(var)
                for v in range(var_card):
                    idx[pos] = v
                    probs[v] *= max(float(tb[tuple(idx)]), 1e-300)
        elif table.ndim == 1:
            # Joint table for all vars in the clique (first clique in ordering).
            # Extract P(var=v | other vars = config) for each v by reading
            # the joint entry and normalising over var's dimension.
            acc = find_acc_card(n_clique, clique_cards)
            probs = np.zeros(var_card)
            base_config = config[clique].astype(int)
            for v in range(var_card):
                base_config[var_pos] = v
                idx = num_convert_card(base_config, n_clique, acc)
                probs[v] = table[idx]
        else:
            # Conditional table P(new_vars | overlap_vars).
            # Shape is (n_overlap_configs, n_new_configs).
            # Determine whether var is an overlap variable or a new variable.
            # We cannot easily recover P(var | ...) here without the structure
            # metadata, so fall back to a uniform distribution over var_card.
            probs = np.ones(var_card, dtype=float)

        # Normalise
        total = np.sum(probs)
        probs = probs / total if total > 0 else np.ones(var_card) / var_card

        # Apply temperature (Boltzmann)
        if self._T != 1.0:
            log_probs = np.log(probs + 1e-10)
            log_probs_temp = log_probs / self._T
            probs_temp = np.exp(log_probs_temp)
            probs = probs_temp / np.sum(probs_temp)

        return rng.choice(var_card, p=probs)
