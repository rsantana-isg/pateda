#!/usr/bin/perl


for ($i=1; $i<=30; $i++) 
{ 
 for ($Inf=0; $Inf<=7; $Inf++) 
 {
  for ($Card=2; $Card<=3; $Card++) 
  {
   for ($NN=6; $NN<=6; $NN++) 
    {
     $KDec = 5;
      for ($v=2; $v<=9; $v+=1) 
      {     
       system ("qsub newscript-decedas.sh moaprot $v 29 20 $NN 54 $KDec $Card $Inf");                                             
      }             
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

