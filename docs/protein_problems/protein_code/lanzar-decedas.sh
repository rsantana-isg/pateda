#!/usr/bin/perl


for ($i=4; $i<=30; $i++) 
{ 
 for ($Inf=0; $Inf<=7; $Inf++) 
 {
  for ($Card=2; $Card<=5; $Card++) 
  {
   for ($NN=4; $NN<=4; $NN++) 
    {
     $KDec = $NN;
     system ("qsub newscript-decedas.sh moaprot 6 32 500 20 $NN 50 $KDec $Card $Inf");                  
    }
  }
 }
}
# PARAMETROS
# Experiment mode (5 is MOA, 6 is MN-FDA, both with decimation)
# Number of vars
# Population size
# Number of generations
# Maximum number of neigbors (for MOA) or clique size (for MNEDA) 
# Function identifier
# params[0] 
# params[1]
# Type of inference method (for MOA with inference methods)

