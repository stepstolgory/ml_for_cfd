MF=	Makefile
MAKEFLAGS += --no-builtin-rules
.SUFFIXES:
FC= mpif90	
# default build is double; "make PREC=single" builds single
ifeq ($(PREC),single)
  PPFLAGS= -DSINGLE
endif
FFLAGS=	-g  $(PPFLAGS)
LFLAGS=

BUILDDIR= build

EXE=	$(BUILDDIR)/cfd.exe

SRC= \
	precision_mpi.F90 \
	boundary_mpi.f90 \
	cfd_mpi.f90 \
	cfdio_mpi.f90 \
	jacobi_mpi.f90

#
# No need to edit below this line
#

OBJ= $(addprefix $(BUILDDIR)/, $(patsubst %.f90,%.o,$(patsubst %.F90,%.o,$(SRC))))

$(BUILDDIR)/%.o: %.f90 | $(BUILDDIR)
	$(FC) $(FFLAGS) -J$(BUILDDIR) -I$(BUILDDIR) -c $< -o $@

$(BUILDDIR)/%.o: %.F90 | $(BUILDDIR)
	$(FC) $(FFLAGS) -J$(BUILDDIR) -I$(BUILDDIR) -c $< -o $@
all:	$(EXE)

$(EXE):	$(OBJ)
	$(FC) $(FFLAGS) -o $@ $(OBJ) $(LFLAGS)

$(OBJ):	$(MF)

$(BUILDDIR):
	mkdir -p $(BUILDDIR)

$(BUILDDIR)/boundary_mpi.o $(BUILDDIR)/jacobi_mpi.o $(BUILDDIR)/cfdio_mpi.o $(BUILDDIR)/cfd_mpi.o: $(BUILDDIR)/precision_mpi.o
$(BUILDDIR)/cfd_mpi.o:	$(BUILDDIR)/boundary_mpi.o $(BUILDDIR)/jacobi_mpi.o $(BUILDDIR)/cfdio_mpi.o

tar:
	tar cvf cfd.tar $(MF) $(INC) $(SRC)

clean:
	rm -f $(OBJ) $(EXE) $(BUILDDIR)/*.mod velocity_mpi.dat colourmap_mpi.dat cfd_mpi.plt psi_mpi.dat core
