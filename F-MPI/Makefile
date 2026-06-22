MF=	Makefile

FC=	mpif90
FFLAGS=	-g
LFLAGS=

BUILDDIR= build

EXE=	$(BUILDDIR)/cfd.exe

SRC= \
	boundary_mpi.f90 \
	cfd_mpi.f90 \
	cfdio_mpi.f90 \
	jacobi_mpi.f90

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

$(BUILDDIR)/cfd_mpi.o:	$(BUILDDIR)/boundary_mpi.o $(BUILDDIR)/jacobi_mpi.o $(BUILDDIR)/cfdio_mpi.o

tar:
	tar cvf cfd.tar $(MF) $(INC) $(SRC)

clean:
	rm -f $(OBJ) $(EXE) $(BUILDDIR)/*.mod velocity_mpi.dat colourmap_mpi.dat cfd_mpi.plt core