MF=	Makefile
MAKEFLAGS += --no-builtin-rules
.SUFFIXES:
FC=	gfortran
# default build is double; "make PREC=single" builds single and
# "make PREC=half" builds IEEE half (16-bit; needs CCE ftn -- see precision_ser.f90)
#
# NOTE: make does not know PREC changed between invocations (it is a command
# variable, not a file dependency), so switching PREC WITHOUT "make clean"
# first silently relinks the previous precision's stale .o files. Always
# clean before rebuilding at a different PREC.
PREC ?= double
ifeq ($(filter $(PREC),double single half),)
  $(error Unrecognised PREC=$(PREC); expected one of: double, single, half)
endif
ifeq ($(PREC),single)
  PPFLAGS= -DSINGLE
endif
ifeq ($(PREC),half)
  PPFLAGS= -DHALF
endif
# -ffree-line-length-none matches F-MPI: several write statements here run past
# the 132-column free-form limit, which gfortran treats as an error by default.
# -cpp is needed on top (unlike F-MPI, whose precision_mpi.F90 preprocesses by
# virtue of its capital .F90 suffix).
FFLAGS=	-g -cpp -ffree-line-length-none $(PPFLAGS)
LFLAGS=

BUILDDIR= build

EXE=	$(BUILDDIR)/cfd.exe

SRC= \
	precision_ser.f90 \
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

$(BUILDDIR)/boundary_ser.o $(BUILDDIR)/jacobi_ser.o $(BUILDDIR)/cfdio_ser.o $(BUILDDIR)/cfd_ser.o: $(BUILDDIR)/precision_ser.o
$(BUILDDIR)/cfd_ser.o:	$(BUILDDIR)/boundary_ser.o $(BUILDDIR)/jacobi_ser.o $(BUILDDIR)/cfdio_ser.o

tar:
	tar cvf cfd.tar $(MF) $(INC) $(SRC)

clean:
	rm -f $(OBJ) $(EXE) $(BUILDDIR)/*.mod velocity_ser.dat colourmap_ser.dat cfd_ser.plt psi_ser.dat core
