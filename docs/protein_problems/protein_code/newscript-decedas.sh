#!/bin/bash


#########################################
## Parametros que le pasamos al script ##
#########################################
# $1 fichero .jar a ejecutar
# $2 string con los parametros para el .jar
# $3 ficheros adicionales necesarios para
#    para ejecutar el .jar (ej. fichero 
#    .arff de datos, etc)
#########################################

#$ -S /bin/bash
#
#######################################
# Usar el directorio de trabajo actual
#######################################
#$ -cwd

# Tiempo de trabajo
#$ -l h_rt=2400:00:00

# juntar la salida estandar y de error en un solo fichero
#$ -j y
###########################
# usar colas indicadas
###########################

#$ -q all.q
#$ -t 1-1:1

#################################
#Nuestro directorio de scratch
##################################
# scratch en kalimero, i2Bask y ATC

scrt=/var/tmp/$USER/$JOB_ID-$SGE_TASK_ID
lastscrt=/home/rsantana/DecimationEDAs/MOA/$JOB_ID


#crear directorio scratch
echo "mkdir -p $scrt"
mkdir -p $scrt
echo "mkdir -p $lastscrt"
mkdir -p $lastscrt

##########################################################################################
#creamos los subdirectorios donde queremos guardar los resultados (si no estan creados)
##########################################################################################
#mkdir -p $SGE_O_WORKDIR/results

#######################################################
#Copiamos los archivos al directorio scratch.
#Usaremos cp -r para copiar tambien subdirectorios.
#Se puede pasar un tercer parametro en el que indicar
#ficheros adicionales a copiar
#######################################################
echo "cp moaprot $scrt"
cp moaprot $scrt

#Nos movemos de directorio
cd $scrt
#########################
#Ejecutamos el programa
#########################

echo Host --> $HOSTNAME
echo Init Time: `date`
echo "./$1 1 $2 1 $3  500 50 $4 1 1000 $5 $6 $7 0 1 1 $8 $9  > DECI.$SGE_TASK_ID.out"
      ./$1 1 $2 1 $3  500 50 $4 1 1000 $5 $6 $7 0 1 1 $8 $9 > DECI.$SGE_TASK_ID.out
   
#   ./moaprot 1  5 1 30 500 50 20 1 1000 $NN 50 $KDec 0 1 $Card $Inf
#   ./moaprot 30 5 1 30 500 15 20 1 1000  2  50   3   0 1  2    1  
#   ./moaprot  1 5 1 30 500 50 20 1 10 3 50 3 2 1 2 1 // An example of calling MOA
rm moaprot
mv  DECI.$SGE_TASK_ID.out $lastscrt
echo End  Time: `date`

# PARAMETROS FOR FDA
# Name of the executable file (moaprot)
# Number of runs
# Experiment mode (5 is Decimation)
# Number of bits used to codify each variable (normally 1)
# Number of vars
# Population size
# Parameter of truncation
# Number of generations
# Best Elitism
# Maximum of the function
# Maximum number of neigbors (for MOA) or clique size (for MNEDA) 
# Function identifier
# params[0] (KDec)
# params[1] (For function 50 and 54 is used as Card)
# params[2] (Solap)
# printvals Whether and how many of the best configurations are printed
# Cardinality of the variables (when all are assumed to have the same cardinality)
# Type of inference method (for MOA with inference methods)

# qstat -g C

