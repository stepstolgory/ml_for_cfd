 set size square
 set key off
 unset xtics
 unset ytics
 set title "r_{width} =  25, b_{width} =  25, r_{loc} =  75, b_{loc} =  50, re = -0.20 " 
 set xrange [  -4: 165]
 set yrange [  -4: 165]
 plot "colourmap_mpi.dat" w rgbimage, "velocity_mpi.dat" u 1:2:( 5*0.75*$3/sqrt($3**2+$4**2)):( 5*0.75*$4/sqrt($3**2+$4**2)) with vectors  lc rgb "#ffffff"
