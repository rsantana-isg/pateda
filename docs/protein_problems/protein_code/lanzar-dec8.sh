#!/usr/bin/perl

for ($i=1; $i<=30; $i++) 
{ 
 for ($Inf=0; $Inf<=7; $Inf++) 
 {
  for ($Card=2; $Card<=5; $Card++) 
  {
   for ($NN=2; $NN<=2; $NN++) 
    {
     $KDec = 3;
      for ($v=2; $v<=5; $v+=1) 
      {     
       system ("qsub newscript-decedas.sh moaprot $v 30 20 $NN 50 $KDec $Card $Inf");                                             
      }             
    }
  }
 }
}

for ($i=1; $i<=30; $i++) 
{ 
 for ($Inf=0; $Inf<=7; $Inf++) 
 {
  for ($Card=2; $Card<=5; $Card++) 
  {
   for ($NN=3; $NN<=3; $NN++) 
    {
     $KDec = 4;
      for ($v=2; $v<=5; $v+=1) 
      {     
       system ("qsub newscript-decedas.sh moaprot $v 32 20 $NN 50 $KDec $Card $Inf");                                             
      }             
    }
  }
 }
}

for ($i=1; $i<=30; $i++) 
{ 
 for ($Inf=0; $Inf<=7; $Inf++) 
 {
  for ($Card=2; $Card<=5; $Card++) 
  {
   for ($NN=4; $NN<=4; $NN++) 
    {
     $KDec = 5;
      for ($v=2; $v<=5; $v+=1) 
      {     
       system ("qsub newscript-decedas.sh moaprot $v 30 20 $NN 50 $KDec $Card $Inf");                                             
      }             
    }
  }
 }
}



for ($i=1; $i<=30; $i++) 
{ 
 for ($Inf=0; $Inf<=7; $Inf++) 
 {
  for ($Card=2; $Card<=5; $Card++) 
  {
   for ($NN=3; $NN<=3; $NN++) 
    {
     $KDec = 3;
      for ($v=6; $v<=9; $v+=1) 
      {     
       system ("qsub newscript-decedas.sh moaprot $v 30 20 $NN 50 $KDec $Card $Inf");                                             
      }             
    }
  }
 }
}

for ($i=1; $i<=30; $i++) 
{ 
 for ($Inf=0; $Inf<=7; $Inf++) 
 {
  for ($Card=2; $Card<=5; $Card++) 
  {
   for ($NN=4; $NN<=4; $NN++) 
    {
     $KDec = 4;
      for ($v=6; $v<=9; $v+=1) 
      {     
       system ("qsub newscript-decedas.sh moaprot $v 32 20 $NN 50 $KDec $Card $Inf");                                             
      }             
    }
  }
 }
}

for ($i=1; $i<=30; $i++) 
{ 
 for ($Inf=0; $Inf<=7; $Inf++) 
 {
  for ($Card=2; $Card<=5; $Card++) 
  {
   for ($NN=5; $NN<=5; $NN++) 
    {
     $KDec = 5;
      for ($v=6; $v<=9; $v+=1) 
      {     
       system ("qsub newscript-decedas.sh moaprot $v 30 20 $NN 50 $KDec $Card $Inf");                                             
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

