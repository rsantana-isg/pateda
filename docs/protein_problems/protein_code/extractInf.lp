#!/usr/bin/perl
  for ($iter=160342; $iter<=191061; $iter++) {
        #system("qdel $iter"); 
        #system("rm home/rsantana/NewMOA5/$iter/*");
        #system("rmdir home/rsantana/NewMOA5/$iter");
        system("echo $iter ");
        #system("cd $iter");
        #system("ls c*");
        system("grep TypeExp $iter/DECI.1.out >>ARCMOAResultsDecVariants.txt");
        system("grep SUMMA $iter/DECI.1.out >>ARCSUMMASolMOAResultsDecVariants.txt");
        #system("cd ..");

       #       system("echo $iter >> HHeadings.txt");
       #       system("grep Alg /home/rsantana/MOA/$iter/OMOA.1.out >> HHeadings.txt");
	#      system("grep Last /home/rsantana/MOA/$iter/OMOA.1.out >> HHeadings.txt");

       #       system("grep N_fired /home/rsantana/Izhikevich/$iter/OIZHI.1.out >> HHeadings.txt"); 
       #       system("grep TreeStruct: /home/rsantana/Izhikevich/$iter/OIZHI.1.out >> THeadings.txt");
       #       system("rm /home/rsantana/SNPs/EDASNP/BestVals$iter.txt");
       #       system("awk 'NF {print  \$0}' /home/rsantana/Izhikevich/$iter/OIZHI.1.out > SHeadings.txt");

       #        system("awk '{gsub(/Run:/,/" /");print}' /home/rsantana/SNPs/EDASNP/BestVals$iter.txt > AuxFile.txt");
       #        system("awk '{gsub(/Time/,/" /");print}' /home/rsantana/SNPs/EDASNP/AuxFile.txt > NewAuxFile.txt");
       #	      system("rm /home/rsantana/SNPs/EDASNP/BestVals$iter.txt");
       #       system("awk '{gsub(/BestSol:/,/" /");print}' /home/rsantana/SNPs/EDASNP/NewAuxFile.txt > BestVals$iter.txt");
       #        system("rm /home/rsantana/SNPs/EDASNP/AuxFile.txt");
       #      system("rm /home/rsantana/SNPs/EDASNP/NewAuxFile.txt");
       #      system("awk '/Run:/ {print}' /home/rsantana/SNPs/EDASNP/$iter/OSNP.1.out > BestVals$iter.txt");
        
       #     system("awk '/best chromosome/ {print \$4}' $iter/aff.1.out > BestChrom$iter");
       #    print "rm /home/rsantana/ecga-prot/$iter/protein \n";
       #    system("ls ");
       #    system("rm protein");
       #    system("cd ..");
       #   system ("grep MaxConf: Manager.log >> NewExpAllConfs");
       #   system ("grep value: Manager.log >> NewExpVals");
       #   system ("cp Wrk01.log  ExpWrk_$iter-$ncomp.log");

}
