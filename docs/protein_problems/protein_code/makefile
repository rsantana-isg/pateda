# makefile MOABOLT 


GCC = g++

CC_FLAGS = -c -Wall $(OPTIMIZE)
LN_FLAGS = -lm

# Standard include directories
CCINC=-I/home/rsantana/Work/Centro/DecimationEDAs/libdai/include/

# Destination directory of libDAI library
#LIB=lib

# LINKER
# Standard libraries to include
#LIBS=-ldai -lgmpxx -lgmp

INSTALL_INCLUDEDIR = /home/rsantana/Work/Centro/DecimationEDAs/libdai/include
INSTALL_INCLUDEDIR1 = /home/rsantana/Work/Centro/DecimationEDAs/libdai/lib/libdai.a -lgmpxx -lgmp
INCLUDEDIR1 = $(INSTALL_INCLUDEDIR1)
INCLUDES  = -I$(INSTALL_INCLUDEDIR1) 
INSTALL_LIB1 = libdai
LIBDIR = -L$(INSTALL_INCLUDEDIR)  
LIBS = $(INSTALL_INCLUDEDIR1) 


.SUFFIXES: .cpp


.cpp.o:
	$(GCC) $(CCINC) $(CC_FLAGS) $<
 
SRC =    Chi.h Chi.lib Chi.cpp AbstractTree.h  AbstractTree.cpp MixtureTrees.h MixtureTrees.cpp AllFunctions.h AllFunctions.cpp Popul.h Popul.cpp Treeprob.h Treeprob.cpp auxfunc.h auxfunc.cpp ipmpar.cpp cdflib.h dcdflib.cpp TriangSubgraph.h  TriangSubgraph.cpp FDA.h FDA.cpp CNF.h CNF.cpp affinity.h affinity.cpp  mpcmarg.h mpcmarg.cpp  mpcjtree.h mpcjtree.cpp JtreeTable.h JtreeTable.cpp jtPartition.h jtPartition.cpp ProteinClass.h ProteinClass.cpp InitProteins.h InitProteins.cpp FactorGraphMethods.h FactorGraphMethods.cpp moaprot.cpp 

OBJS =  Chi.o AbstractTree.o  MixtureTrees.o  AllFunctions.o  Popul.o Treeprob.o auxfunc.o ipmpar.o dcdflib.o TriangSubgraph.o FDA.o CNF.o IsingModel.o ProteinClass.o affinity.o mpcmarg.o mpcjtree.o JtreeTable.o jtPartition.o  InitProteins.o FactorGraphMethods.o moaprot.o

all: moabolt

moabolt: $(OBJS)
	$(GCC) $(CCINC) $(INCLUDES) $(LN_FLAGS) $(OBJS) $(LIBDIR) $(LIBS) -o moabolt
edit:
	emacs $(SRC) &

tags:
	etags *.h *.cpp

clean:
	rm -f $(OBJS) moabolt








