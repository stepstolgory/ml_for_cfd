 set size square
 set key off
 unset xtics
 unset ytics
 set title "r_{width} =  20, b_{width} =  40, r_{loc} =  60, b_{loc} =  40, re =  0.25 " 
 set xrange [  -3: 132]
 set yrange [  -3: 132]
 plot "colourmap_ser.dat" w rgbimage, "velocity_ser.dat" u 1:2:( 4*0.75*$3/sqrt($3**2+$4**2)):( 4*0.75*$4/sqrt($3**2+$4**2)) with vectors  lc rgb "#ffffff"
