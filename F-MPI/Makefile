MF=	Makefile
MAKEFLAGS += --no-builtin-rules
.SUFFIXES:
# ARCHER2 default is CCE ftn (PrgEnv-cray) -- build with: make FC=ftn
# WSL / PrgEnv-gnu: plain `make` (FC defaults to mpif90 = gfortran).
# (Unconditional '=' so it beats make's built-in FC=f77 default; a command-line
# FC=ftn still overrides it.)
FC = mpif90

# default build is double; "make PREC=single" builds single and
# "make PREC=half" builds IEEE half (16-bit; needs CCE ftn -- see precision_mpi.F90)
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
# Compiler-specific flags, DETECTED rather than assumed. CCE ftn needs none of these
# and rejects them; gfortran needs both and fails hard without them, so the test has to
# be on the compiler, not on the machine.
#
#   -ffree-line-length-none    eight lines in cfd_mpi.f90 and cfdio_mpi.f90 run to
#                              139-183 columns. The comment at the top of this file used
#                              to claim the source stayed inside the 132-column free-form
#                              standard; it did not, and -Werror=line-truncation made that
#                              fatal, so F-MPI could not be built locally AT ALL. That is
#                              part of why four solver parameters (TOLS, windowsize,
#                              v_infill, convergence mode) drifted between this repo and
#                              the ARCHER2 build unnoticed -- nothing here could be
#                              compile-tested before it was rsynced. Rewrapping the eight
#                              lines was the alternative and was rejected: editing solver
#                              text to satisfy a build flag is the wrong risk to take.
#   -fallow-argument-mismatch  gfortran >= 10 errors on the legacy MPI type-punning in
#                              cfdio_mpi.f90 (INTEGER rgb and REAL buf passed to the same
#                              mpi_recv / mpi_ssend), which CCE accepts.
#
# `make -C F-MPI` now works in WSL, so a solver change can be built before it is shipped.
FC_IS_GNU := $(findstring GNU Fortran,$(shell $(FC) --version 2>/dev/null))
ifneq ($(FC_IS_GNU),)
  GNUFLAGS= -ffree-line-length-none -fallow-argument-mismatch
endif
FFLAGS=	-g $(PPFLAGS) $(GNUFLAGS)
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
