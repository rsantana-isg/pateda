#include <math.h>  
#include <time.h> 
#include <stdio.h> 
#include <string.h> 
#include <stdlib.h> 
#include <iostream.h> 
#include <fstream.h> 
#include "auxfunc.h"  
#include "ProteinClass.h"
#define itoa(a,b,c) sprintf(b, "%d", a) 


int main(){  

  unsigned ta = (unsigned) time(NULL);  
   srand(ta);
 
   //srand(1087942655); 
  cout<<"seed"<<ta<<endl; 

  int sizeProtein;
  // int  IntConf[20] = {0,1,0,1,1,0,0,1,0,1,1,0,1,0,0,1,1,0,1,0}; 
  //int  vector[20] = {0,1,2,1,1,0,0,1,0,1,1,2,1,0,0,1,1,0,2,0}; 
 int  IntConf[64] = {0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,0,1,1,0,0,1,1,0,0,1,1,0,1,1,0,0,1,1,0,0,1,1,0,1,1,0,0,1,1,0,0,1,1,0,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0};
  int i;
 int  auxvector[20] = {0,1,0,0,1,0,2,1,0,1,1,0,1,0,0,1,1,0,1,0}; 
 int  vector[64] = {0,1,2,1,1,0,0,1,0,1,1,2,1,0,0,1,1,0,2,0,0,1,2,1,1,0,0,1,0,1,1,2,1,0,0,1,1,0,2,0,0,1,2,1,1,0,0,1,0,1,1,2,1,0,0,1,1,0,2,0,2,2,2,2}; 
  double eval; 
  sizeProtein = 64;
  double CurrentEval = 0;
  int eval_local = 0;

  HPProtein* FoldingProtein;
  for (i=0;i<sizeProtein;i++)  vector[i] = randomint(3); 
 
  FoldingProtein = new HPProtein(sizeProtein,IntConf);
  //FoldingProtein->FindPos(sizeProtein,vector);
  //FoldingProtein->PrintPos(sizeProtein,FoldingProtein->Pos);
  //FoldingProtein->TranslatePos(sizeProtein,vector);
  for (i=0;i<sizeProtein;i++)
     cout<<vector[i]<<"," ;
  cout<<endl;
  //FoldingProtein->ProteinLocalOptimizer(sizeProtein,vector,CurrentEval,&eval_local); 
  //FoldingProtein->CallBackTracking(vector);
  FoldingProtein->CallRepair(vector);
  FoldingProtein->FindPos(sizeProtein,vector);
  //FoldingProtein->PrintPos(sizeProtein,FoldingProtein->Pos);
  //FoldingProtein->PullMoves(sizeProtein,17,1);
  //FoldingProtein->PrintPos(sizeProtein,FoldingProtein->NewPos);
  //FoldingProtein->AssignPos(sizeProtein,FoldingProtein->NewPos,FoldingProtein->Pos);
  //FoldingProtein->TranslatePos(sizeProtein,vector);
  for (i=0;i<sizeProtein;i++)
     cout<<vector[i]<<"," ;
  cout<<endl;
  eval = FoldingProtein->EvalOnlyVector(sizeProtein,vector);
  cout<<"The value is "<<eval<<endl;
  delete FoldingProtein; 
}      




/*


int Markovinit(double Complexity) //In this case, complexity is the threshold for chi-square 
{  
  int i,fgen;  
  double auxprob;     
  DynFDA* MyMarkovNet;  
   
  InitPopulations(); 
  MyMarkovNet = new DynFDA(vars,CliqMaxLength,MaxNumCliq,Complexity,Prior,LearningType,Cycles);  
  i=0;  fgen = -1;  auxprob =0; BestEval  = Max -1; NPoints=5; 

  Popul* aux_pop;
   aux_pop = new Popul(psize,vars,Elit,Cardinalities);  
 
  while (i<Maxgen && BestEval<Max && NPoints>1)  
  {  
     
      pop->EvaluateAll(func); 
      NPoints = Selection(); 
      MyMarkovNet->SetNPoints(selpop->psize,NPoints,fvect); 
      MyMarkovNet->SetPop(compact_pop);     
      MyMarkovNet->UpdateModel(); 
      FindBestVal(); 
      auxprob = MyMarkovNet->Prob(BestInd);  
     
 
      if(printvals)      cout<<"Gen :"<<i<<" Best:"<<BestEval<<" ProbBest:"<<auxprob<<" DifPoints:"<<NPoints<<" Satisfied:"<<BestEval<<endl; 
 
      if (BestEval==Max)   fgen  = i;	 
      else 
          { 
           if (Tour>0 || (Tour==0 && Elit>TruncMax)) elitpop->SetElit(Elit,pop);             
           else  selpop->SetElit(Elit,pop);             
           MyMarkovNet->GenPop(Elit,pop);  
           i++; 
          }   
     MyMarkovNet->Destroy();     
  }  
  if(printvals)  
  cout<<"Gen :"<<i<<" Best:"<<BestEval<<" ProbBest:"<<auxprob<<" DifPoints:"<<NPoints<<" Satisfied:"<<BestEval<<endl;  
        
  delete aux_pop; 
  DeletePopulations(); 
  delete MyMarkovNet;  
  return fgen;  
}  

*/
