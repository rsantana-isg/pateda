"""Control: is order-1's trap5 gain from higher-order detection, or just from
producing smaller cliques (more exploration)? Compare order-1 (k=6) against
order-0 at several clique sizes, all with HC=20."""
import os, sys, time
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import numpy as np
from joblib import Parallel, delayed
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))   # run without installation
from pateda.algorithms.discrete import MNFDA
from pateda.local_optimization.hill_climbing import FirstImprovementHillClimber
from pateda.functions.discrete_binary.toy_functions.trap import trap_n

n=int(sys.argv[1]) if len(sys.argv)>1 else 30
seeds=int(sys.argv[2]) if len(sys.argv)>2 else 10
pop=int(sys.argv[3]) if len(sys.argv)>3 else 600
gen=int(sys.argv[4]) if len(sys.argv)>4 else 15
hc=20
obj=lambda x: trap_n(x,5)
opt=float(obj(np.ones(n,int)))

# configs: (label, order, max_clique_size, max_neighborhood)
configs=[("order0 k=6",0,6,6),
         ("order1 k=6",1,6,6),
         ("order0 k=5",0,5,5),
         ("order0 k=4",0,4,4),
         ("order0 k=3",0,3,3)]

def run(label,order,mcs,mnb,s):
    lo=FirstImprovementHillClimber(subset_fraction=1.0, per_solution_budget=hc)
    alg=MNFDA(n_vars=n,cardinality=2,fitness_func=obj,pop_size=pop,n_gen=gen,
              selection_ratio=0.5,elitism=True,max_clique_size=mcs,
              max_neighborhood=mnb,order=order,random_seed=s,local_opt=lo)
    st,_=alg.run(verbose=False)
    return label,float(st.best_fitness_overall)

tasks=[(l,o,mcs,mnb,s) for (l,o,mcs,mnb) in configs for s in range(111,111+seeds)]
t0=time.perf_counter()
res=Parallel(n_jobs=min(10,os.cpu_count()))(delayed(run)(*t) for t in tasks)
wall=time.perf_counter()-t0
print(f"trap5 n={n} pop={pop} gen={gen} HC={hc} seeds={seeds} (opt={opt}, wall={wall:.0f}s)")
print(f"{'config':<14}{'best mean':>11}{'std':>8}{'success':>9}")
for (l,o,mcs,mnb) in configs:
    b=np.array([f for (lab,f) in res if lab==l])
    print(f"{l:<14}{b.mean():>11.3f}{b.std():>8.3f}{np.mean(np.isclose(b,opt)):>9.2f}")
