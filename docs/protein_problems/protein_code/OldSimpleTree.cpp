#include "auxfunc.h"
#include "Popul.h"
#include "Treeprob.h"
#include "MixtureTrees.h"
#include <math.h>
#include <time.h>

//int statistics[90][90];
int vars;
int succexp;
double meangen; 
int Max;
void i_user_defined(int a)
{
	
}
void e_user_defined(int* buff, double fv, int b)
{
}

int s_user_defined(double a, double b, int y,  Popul* p)
{
	return 0;
}

double user_defined_function(int* a, int b )
{
	return 0;
}


void probinit()
{
  int psize,i,Tour;
  Popul *pop,*newpop;
  int func,Elit;
  FILE *fprob;

  psize = 64;
  vars = 6;
  Tour = 8;
  func = 3;
  Elit = 0;


  ProbTree *MyTree;
  double fval;
  double probvector[128]={2.741660e-002,2.480756e-002,2.480756e-002,1.114676e-002,2.480756e-002,1.114676e-002,1.114676e-002,3.030003e-002,2.480756e-002,2.244681e-002,2.244681e-002,1.008600e-002,2.244681e-002,1.008600e-002,1.008600e-002,2.741660e-002,2.480756e-002,2.244681e-002,2.244681e-002,1.008600e-002,2.244681e-002,1.008600e-002,1.008600e-002,2.741660e-002,1.114676e-002,1.008600e-002,1.008600e-002,4.531933e-003,1.008600e-002,4.531933e-003,4.531933e-003,1.231907e-002,2.480756e-002,2.244681e-002,2.244681e-002,1.008600e-002,2.244681e-002,1.008600e-002,1.008600e-002,2.741660e-002,1.114676e-002,1.008600e-002,1.008600e-002,4.531933e-003,1.008600e-002,4.531933e-003,4.531933e-003,1.231907e-002,1.114676e-002,1.008600e-002,1.008600e-002,4.531933e-003,1.008600e-002,4.531933e-003,4.531933e-003,1.231907e-002,3.030003e-002,2.741660e-002,2.741660e-002,1.231907e-002,2.741660e-002,1.231907e-002,1.231907e-002,3.348671e-002};

  pop = new Popul(psize,vars,Elit);
  

  pop->ProbInit();
  MyTree = new ProbTree(vars);
  //MyTree->Init(vars);
  MyTree->rootnode = MyTree->RandomRootNode();
  /*
  fprob = fopen( "probmat.txt", "r+" );
  if( fprob == NULL )
      printf( "The file fscanf.out was not opened\n" );
  else
  for(i=0;i<=psize;i++)  
  {
       
     fscanf(fprob,"%e\n",&fval);
	 probvector[i]=fval;
  }
  fclose(fprob);
  */
  MyTree->CalProbFvect(pop,probvector);
  MyTree->CalMutInf();
//  MyTree->PrintMut();
  MyTree->MakeTree(MyTree->rootnode);
  MyTree->GenPop(0,pop); 

  delete MyTree;
  delete pop;
  delete newpop;

  return;
}



void usualinit()
{
  int psize,i,Tour,k,l,TruncMax;
  Popul *pop,*selpop;
  int func,Elit;
  double auxprob,Trunc;   

  
  psize = 2000;
  Tour = 5;
  func = 8;
  Trunc =0.1;
  TruncMax = psize*Trunc;
  Elit = TruncMax; 
  ProbTree *MyTree;
  
  pop = new Popul(psize,vars,Elit);
  selpop = new Popul(TruncMax,vars,Elit);
  MyTree = new ProbTree(vars);
  i=0;
  pop->RandInit();
  auxprob =0;

  while (i<30 && auxprob<1)
  {
 
  pop->InitIndex();
  pop->EvaluateAll(func);
  pop->TruncSel(selpop,TruncMax);

   
  MyTree->rootnode = MyTree->RandomRootNode();
  MyTree->CalProb(selpop); //Debe ir newpop
  /*for(k=0;k<psize;k++) 
  { 
    for(l=0;l<vars;l++) printf("%d ",pop->P[k][l]);
	printf("\n ");
  }*/
  
  MyTree->CalMutInf();
  MyTree->MakeTree(MyTree->rootnode);
   
  auxprob = MyTree->Prob(selpop->P[0]);
//  printf("%d %f %f \n ",i,selpop->Evaluations[0],auxprob);

  if (selpop->Evaluations[0]==Max)
{ succexp++;
  meangen+= i;
  delete pop;
  delete selpop;
  delete MyTree;
  return;
  }

  selpop->SetElit(Elit,pop);
  MyTree->GenPop(Elit,pop); 
  i++;
 }
/*  for(k=0;k<vars;k++) 
	  if(MyTree->Tree[k]>-1) 
	  {
		  if(MyTree->Tree[k]<k) statistics[MyTree->Tree[k]][k]++;
		  else  statistics[k][MyTree->Tree[k]]++;
	  }
*/

//  MyTree->GenPop(pop); 

 if (selpop->Evaluations[0]==Max)
{ succexp++;
  meangen+= i;
}
  delete pop;
  delete selpop;
  delete MyTree;

   return;
}

void InitfromTree()
{
  int psize,Tour;
  int func,Elit,l;
  FILE *fprob;

  psize = 500;
  vars = 10;
  Tour = 8;
  func = 8;
  Elit = 0;
  Popul *pop;
  
  pop = new Popul(psize,vars,Elit);
  ProbTree *MyTree, *OtherTree;

  pop->RandInit();
  MyTree = new ProbTree(vars);
  MyTree->rootnode = 0;//MyTree->RandomRootNode();
  MyTree->CalProb(pop);
  MyTree->SetGenePoolSize(psize);
  MyTree->IndepTestInit();
  MyTree->CalMutInf();
  //MyTree->PrintMut();
  //MyTree->MakeTree(MyTree->rootnode);
  MyTree->MakeTree(0);
  
  MyTree->Tree[0]=-1;
  for(l=1;l<vars;l++) MyTree->Tree[l]=l-1;
  MyTree->GenPop(0,pop); 
  OtherTree = new ProbTree(vars);
  OtherTree->CalProb(pop);
  OtherTree->CalMutInf();
  //MyTree->PrintMut();
  OtherTree->MakeTree(MyTree->rootnode);
  delete pop;
  delete MyTree;
  delete OtherTree;
}

void SetIndexOneVar(int** AllIndex,Popul* pop, int var)
{
	int i;

	// Here it is assummed that there are two trees (ntrees=2)

	AllIndex = new int*[2];
	
	AllIndex[0] = new int[pop->psize];
    AllIndex[1] = new int[pop->psize];
	
	for(i=0; i<pop->psize;i++) 
	{
	  AllIndex[0][i] = pop->P[i][j];	
	  AllIndex[1][i] = 1 - pop->P[i][j];	
    }
}	

void SetIndexNormal(int** AllIndex,Popul* pop, int ntrees)
{
  int i;
  int* auxindex;
  AllIndex = new int*[ntrees];
  
  auxindex = new int[pop->psize];

  for(i=0; i<pop->psize;i++) auxindex[0] = 1;

  for(i=0; i<ntrees;i++)
  {
	  AllIndex[i] = auxindex;
  }

  
  for(i=0; i<pop->NumberTrees;i++) delete[] AllIndex[i];
  
  delete[] AllIndex;

}

void DeleteIndexNormal(int** AllIndex)
{
  delete[] AllIndex[0];
  delete[] AllIndex;
}

void DeleteIndexOneVar(int** AllIndex)
{
  delete[] AllIndex[0];
  delete[] AllIndex[1];
  delete[] AllIndex;
}

void MixturesInit(Popul *pop,Popul *newpop,MixtureTrees *Mixture, int SC1,int SC2,double SC3)
{
  int i;
  
  double auxprob;   
  ProbTree **TreeArray;
  int** AllIndex;

  
  TreeArray = new ProbTree*[Mixture->NumberTrees];
  Mixture->SetPop(pop);

  SetIndexNormal(AllIndex,pop,Mixture->NumberTrees);

  for(i=0; i<Mixture->NumberTrees;i++)
  {
    TreeArray[i] = new ProbTree(pop->vars,AllIndex[i]);
    TreeArray[i]->rootnode = TreeArray[i]->RandomRootNode();
    TreeArray[i]->CalProb(newpop); //Debe ir newpop
    TreeArray[i]->CalMutInf();
    TreeArray[i]->MakeTree(TreeArray[i]->rootnode);
    Mixture->SetTrees(i,TreeArray[i]);
  }
  
  Mixture->SetStopCriteria(SC1,SC2,SC3);
  Mixture->LearningMixture();
  Mixture->SamplingFromMixture(newpop);
  
  
  DeleteIndexNormal();

  for(i=0; i<Mixture->NumberTrees;i++) delete TreeArray[i];
  delete[] TreeArray;
  return;
}

void MixturesAlgorithm()
{
  int psize,i,Tour,k,l,Ntrees;
  Popul *pop,*selpop;
  int *TOrig;
  int func,Elit,TruncMax;
  double auxprob,Trunc;   
  MixtureTrees *Mixture;

  Trunc =0.1;
  psize = 1000;
  Tour = 5;
  func = 8;
  Ntrees = 3;
  TruncMax = psize*Trunc;
  Elit = TruncMax;

 
  pop = new Popul(psize,vars,Elit);
  selpop = new Popul(TruncMax,vars,Elit);
  pop->RandInit();
  selpop->RandInit();
  TOrig = new int[Ntrees];
  for(i=0; i<Ntrees;i++)  TOrig[i]=i;  
  

  Mixture = new MixtureTrees(vars,Ntrees,selpop->psize,0,TOrig,50);

  i=0;
  while (i<15 && selpop->Evaluations[0]<Max)
  {
   pop->InitIndex();
   pop->EvaluateAll(func);
   pop->TruncSel(selpop,TruncMax);
   MixturesInit(selpop,pop,Mixture,0,40,0.5);  
   //printf("%d %f \n ",i,selpop->Evaluations[0]);
   i++;
  }
  if (selpop->Evaluations[0]==Max)
  { 
	  succexp++;
      meangen+= i;
  }

  delete[] TOrig;
  delete Mixture;
  delete pop;
  delete selpop;
  
  return;
}


void main()
{
	int i,k,j;
    int cantexp = 100;

srand((unsigned) time( NULL ) );

vars = 30;
//for(i=0;i<cantexp;i++) usualinit();   
Max = 10;
succexp = 0;
meangen = 0; 


for(i=0;i<cantexp;i++)
{
	MixturesAlgorithm();
	//usualinit();
	printf("%d  %d   %e \n", i+1, succexp,  (meangen) );
}
/*
for(j=0;j<vars;j++) 
	for(k=0;k<vars;k++) 
	  statistics[j][k] = 0;

   for(i=0;i<cantexp;i++) usualinit();   

   for(j=0;j<vars;j++) 
   {
	for(k=0;k<vars;k++) printf("%d ", statistics[j][k]);
    printf("\n ");
   }
  */ 

    return;
}
