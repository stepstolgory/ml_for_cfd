MF=	Makefile

FC=	gfortran
FFLAGS=	-g
LFLAGS=

BUILDDIR= build

EXE=	$(BUILDDIR)/cfd.exe

SRC= \
	boundary_ser.f90 \
	cfd_ser.f90 \
	cfdio_ser.f90 \
	jacobi_ser.f90

#
# No need to edit below this line
#

OBJ=	$(addprefix $(BUILDDIR)/, $(SRC:.f90=.o))

$(BUILDDIR)/%.o: %.f90 | $(BUILDDIR)
	$(FC) $(FFLAGS) -J$(BUILDDIR) -I$(BUILDDIR) -c $< -o $@

all:	$(EXE)

$(EXE):	$(OBJ)
	$(FC) $(FFLAGS) -o $@ $(OBJ) $(LFLAGS)

$(OBJ):	$(MF)

$(BUILDDIR):
	mkdir -p $(BUILDDIR)

$(BUILDDIR)/cfd_ser.o:	$(BUILDDIR)/boundary_ser.o $(BUILDDIR)/jacobi_ser.o $(BUILDDIR)/cfdio_ser.o

tar:
	tar cvf cfd.tar $(MF) $(INC) $(SRC)

clean:
	rm -f $(OBJ) $(EXE) $(BUILDDIR)/*.mod velocity_ser.dat colourmap_ser.dat cfd_ser.plt core