#!/bin/bash

  #for file in $(qstat | grep "09/10/2012 12:27" | cut -c1-8)
   for file in $(qstat | grep "rsantana     r     09/12/2012 02:" | cut -c1-8)
  {
   qdel ${file:0:7}   
   echo "qdel ${file:0:7}"
  }
