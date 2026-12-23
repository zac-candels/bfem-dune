"""3D droplet on a wall: Allen-Cahn phase field + Navier-Stokes (projection
method) with DUNE-FEM. The initial droplet is spherical and rests on z=0.
Velocity and pressure are solved with PETSc (works in parallel); phi and mu
are advanced explicitly with a lumped mass matrix.

Run:  python nsfem_clean.py   or   mpirun -np N python nsfem_clean.py
"""
import os
os.environ["DUNE_LOG_LEVEL"] = "ERROR"

import numpy as np
import ufl
import dune
import dune.fem
import dune.grid
import dune.alugrid
from dune.ufl import DirichletBC
from dune.common import comm
from petsc4py import PETSc

if comm.rank == 0:
    print("Imports completed", flush=True)


#%% Parameters

R0 = 2
A = 0.5
kappa = 0.02
interfaceThickness = np.sqrt(kappa/A)
M_tilde = 1
theta_deg = 30
theta = theta_deg * np.pi / 180
nu = 0.1

Tfinal = 1500
L_x = 16
L_y = 16
L_z = 4
xc, yc, zc = L_x/2, L_y/2, R0 - 0.6*R0

useAMR = True
if useAMR:
    Nx, Ny, Nz, maxLevel = 10, 10, 5, 3
else:
    Nx, Ny, Nz, maxLevel = 120, 120, 40, 0

# Re-adapt the mesh to the moving interface every adaptEvery steps
# (0 = static mesh, refined only around the initial interface).
# Adapting PETSc-storage functions is lightly tested: after the first
# adaptation, max|u| in the log should not jump.
adaptEvery = 100
outEvery = 1

outDirName = os.path.join(os.getcwd(), "test")
os.makedirs(outDirName, exist_ok=True)


def phi_init(xx):
    """Initial tanh profile of the droplet, for spatial coordinate xx."""
    radius = ufl.sqrt(pow(xx[0] - xc, 2)
                      + pow(xx[1] - yc, 2)
                      + pow(xx[2] - zc, 2))
    return -ufl.tanh((radius - R0)
                     / (ufl.sqrt(2)*interfaceThickness))


def adapt_to_interface(phi, functions):
    marker = dune.fem.GridMarker(
        1 - phi**2,
        refineTolerance=0.2,
        coarsenTolerance=0.1,
        minLevel=0,
        maxLevel=maxLevel)
    dune.fem.gridAdapt(marker, functions)


#%% Mesh

domain = dune.grid.cartesianDomain(
    [0.0, 0.0, 0.0], [L_x, L_y, L_z], [Nx, Ny, Nz])
mesh = dune.fem.view.adaptiveLeafGridView(
    dune.alugrid.aluConformGrid(domain, lbMethod=9))
mesh.hierarchicalGrid.loadBalance()


if comm.rank == 0:
    print("Mesh created and load balanced", flush=True)

# longest edge of the coarse mesh (before refinement)
if comm.rank == 0:
    print("Starting h_min calculation", flush=True)
h_min = np.inf
for element in mesh.elements:
    corners = np.asarray(element.geometry.corners)
    h_element = max(np.linalg.norm(a - b)
                    for i, a in enumerate(corners)
                    for b in corners[i + 1:])
    h_min = min(h_min, h_element)
h_min = comm.min(float(h_min))

if comm.rank == 0:
    print(f"h_min calculated: {h_min}", flush=True)
    
if maxLevel > 0:
    if comm.rank == 0:
        print("Creating temporary space", flush=True)

    tmpSpace = dune.fem.space.lagrange(mesh, order=1)

    if comm.rank == 0:
        print("Creating initial phase field", flush=True)

    xt = ufl.SpatialCoordinate(tmpSpace)
    phi_t = tmpSpace.interpolate(phi_init(xt), name="phi_t")

    if comm.rank == 0:
        print("Starting initial refinement", flush=True)

    for level in range(maxLevel):
        if comm.rank == 0:
            print(f"Refinement level {level + 1}/{maxLevel}", flush=True)

        adapt_to_interface(phi_t, [phi_t])
        if comm.rank == 0:
            print(f"Adaptation {level + 1} completed", flush=True)

        phi_t.interpolate(phi_init(xt))

if comm.rank == 0:
    print("Initial mesh refinement completed", flush=True)


# time step tied to the finest mesh size (the explicit phi/mu stage needs it)
if useAMR:
    h_min = h_min / 2**3
    dt = 0.1 * h_min
else:
    dt = 0.1
beta_mass_diff = 0.01*dt
numSteps = int(Tfinal/dt)


local_elements = sum(1 for _ in mesh.elements)
global_elements = comm.sum(local_elements)

if comm.rank == 0:
    print(f"Global number of elements: {global_elements}", flush=True)
#%% Function spaces
# velocity and pressure on PETSc storage (parallel linear solves);
# phi, mu on default storage so that .as_numpy keeps working

velFnSpace = dune.fem.space.lagrange(mesh, order=2, dimRange=3, storage="petsc")
presFnSpace = dune.fem.space.lagrange(mesh, order=1, storage="petsc")
phiFnSpace = dune.fem.space.lagrange(mesh, order=1)

velTrialFn = ufl.TrialFunction(velFnSpace)
velTestFn = ufl.TestFunction(velFnSpace)
presTrialFn = ufl.TrialFunction(presFnSpace)
presTestFn = ufl.TestFunction(presFnSpace)
phiTrialFn = ufl.TrialFunction(phiFnSpace)
phiTestFn = ufl.TestFunction(phiFnSpace)

V_vec3 = dune.fem.space.lagrange(mesh, order=1, dimRange=3)
vel3 = V_vec3.interpolate(dune.ufl.Constant((0, 0, 0)), name="vel")

if comm.rank == 0:
    print("Function spaces created", flush=True)
#%% Discrete functions

x = ufl.SpatialCoordinate(phiFnSpace)

vel_n = velFnSpace.interpolate((0.0, 0.0, 0.0), "vel_n")
vel_star = vel_n.copy(name="vel_star")
vel_nP1 = vel_n.copy(name="vel_nP1")
pres_star = presFnSpace.interpolate(0, "pres_star")

phi_n = phiFnSpace.interpolate(phi_init(x), name="phi_n")
phi_nP1 = phi_n.copy(name="phi_nP1")
mu_n = phiFnSpace.interpolate(0, "mu_n")

zeroVelFn = velFnSpace.zero.copy()
zeroPresFn = presFnSpace.zero.copy()
zeroFn = phiFnSpace.zero.copy()

rhsFnTentVel = velFnSpace.zero.copy()
rhsFnPresStep = presFnSpace.zero.copy()
rhsFnVelCorrection = velFnSpace.zero.copy()
rhs_AC_fn = phiFnSpace.zero.copy()
rhs_Mu_fn = phiFnSpace.zero.copy()

# everything that has to survive (or be re-zeroed) if the mesh is re-adapted
all_fns = [vel_n, vel_star, vel_nP1, pres_star,
           phi_n, phi_nP1, mu_n,
           zeroVelFn, zeroPresFn, zeroFn,
           rhsFnTentVel, rhsFnVelCorrection, rhsFnPresStep,
           rhs_AC_fn, rhs_Mu_fn]

# mass-conservation correction: current deviation of the phase-field mass
mass_init = dune.fem.integrate((phi_n + 1) / 2)
mass_diff = dune.ufl.Constant(1e-9)

if comm.rank == 0:
    print("Discrete functions created", flush=True)
#%% Boundary conditions (no-slip on all four walls)

zeroVelocity = ufl.as_vector([0.0, 0.0, 0.0])
bcVel = [
    DirichletBC(velFnSpace, zeroVelocity, x[0] <= 1e-8),          # x-min
    DirichletBC(velFnSpace, zeroVelocity, L_x - x[0] <= 1e-8),    # x-max
    DirichletBC(velFnSpace, zeroVelocity, x[1] <= 1e-8),          # y-min
    DirichletBC(velFnSpace, zeroVelocity, L_y - x[1] <= 1e-8),    # y-max
    DirichletBC(velFnSpace, zeroVelocity, x[2] <= 1e-8),          # bottom
    DirichletBC(velFnSpace, zeroVelocity, L_z - x[2] <= 1e-8),    # top
]
# The pressure problem is pure Neumann: its constant null space is handled
# in the solver (see make_pressure_ksp), not with a pinned DOF.

if comm.rank == 0:
    print("Boundary conditions created", flush=True)
#%% Bilinear and linear forms

tentVelBilinForm = ufl.dot(velTrialFn, velTestFn)*ufl.dx \
    + dt*nu*ufl.inner(ufl.grad(velTrialFn), ufl.grad(velTestFn))*ufl.dx

tentVelLinForm = ufl.dot(vel_n, velTestFn)*ufl.dx \
    - dt*ufl.dot(ufl.dot(vel_n, ufl.nabla_grad(vel_n)), velTestFn)*ufl.dx \
    - dt*phi_n*ufl.dot(ufl.grad(mu_n), velTestFn)*ufl.dx

presStepBilinForm = ufl.inner(ufl.grad(presTrialFn), ufl.grad(presTestFn))*ufl.dx
presStepLinForm = -(1/dt)*ufl.div(vel_star)*presTestFn*ufl.dx

velCorrectionBilinForm = ufl.dot(velTrialFn, velTestFn)*ufl.dx
velCorrectionLinForm = ufl.dot(vel_star, velTestFn)*ufl.dx \
    - dt*ufl.dot(ufl.grad(pres_star), velTestFn)*ufl.dx

# Increment only: phi_n is added back after the lumped-mass division.
lin_form_AC = - dt*phiTestFn*ufl.dot(vel_n, ufl.grad(phi_n))*ufl.dx \
    - dt*M_tilde*phiTestFn*mu_n*ufl.dx \
    - (beta_mass_diff/dt)*mass_diff*ufl.sqrt(ufl.dot(ufl.grad(phi_n), ufl.grad(phi_n)))*phiTestFn*ufl.dx \
    - 0.5*dt**2*ufl.dot(vel_n, ufl.grad(phiTestFn))*ufl.dot(vel_n, ufl.grad(phi_n))*ufl.dx

lin_form_mu = A*phi_n*(phi_n**2 - 1)*phiTestFn*ufl.dx \
    + kappa*ufl.dot(ufl.grad(phi_n), ufl.grad(phiTestFn))*ufl.dx\
    + kappa/(np.sqrt(2)*interfaceThickness)*np.cos(theta)*(phi_n**2 - 1)*phiTestFn*ufl.ds(5)

if comm.rank == 0:
    print("Variational forms created", flush=True)
#%% Operators (right-hand sides; the BCs make the constrained rows 0)

tentVelOp = dune.fem.operator.galerkin(
    [tentVelLinForm - ufl.dot(velTrialFn, velTestFn)*ufl.dx] + bcVel)
presStepOp = dune.fem.operator.galerkin(
    presStepLinForm - presTrialFn*presTestFn*ufl.dx)
velCorrectionOp = dune.fem.operator.galerkin(
    [velCorrectionLinForm - ufl.dot(velTrialFn, velTestFn)*ufl.dx] + bcVel)

phi_form_op = dune.fem.operator.galerkin(
    lin_form_AC - phiTrialFn*phiTestFn*ufl.dx)
mu_form_op = dune.fem.operator.galerkin(
    lin_form_mu - phiTrialFn*phiTestFn*ufl.dx)

lumpOp = dune.fem.operator.galerkin(
    1.0*phiTestFn*ufl.dx - phiTrialFn*phiTestFn*ufl.dx)

if comm.rank == 0:
    print("Operators created", flush=True)
#%% Linear solvers and lumped mass

def build_lumped_mass():
    lumpVec = phiFnSpace.zero.copy()
    lumpOp(zeroFn, lumpVec)
    return lumpVec.as_numpy.copy()


def make_velocity_ksp(petscMat):
    ksp = PETSc.KSP().create(comm=PETSc.COMM_WORLD)
    ksp.setOperators(petscMat)
    if PETSc.COMM_WORLD.size == 1:
        ksp.setType("preonly")              # direct solve (PETSc LU)
        ksp.getPC().setType("lu")
    else:
        ksp.setType("gmres")
        ksp.setTolerances(rtol=1e-10)
        ksp.setInitialGuessNonzero(True)
        ksp.getPC().setType("bjacobi")
    ksp.setErrorIfNotConverged(True)        # fail loudly, never pass NaN on
    ksp.setFromOptions()                    # allows e.g. -ksp_monitor
    ksp.setUp()
    return ksp


def make_pressure_ksp(petscMat):
    nsp = PETSc.NullSpace().create(constant=True, comm=PETSc.COMM_WORLD)
    petscMat.setNullSpace(nsp)
    petscMat.setTransposeNullSpace(nsp)
    ksp = PETSc.KSP().create(comm=PETSc.COMM_WORLD)
    ksp.setOperators(petscMat)
    ksp.setType("cg")
    ksp.setTolerances(rtol=1e-10)
    ksp.setInitialGuessNonzero(True)
    ksp.getPC().setType("gamg")
    ksp.setErrorIfNotConverged(True)
    ksp.setFromOptions()
    ksp.setUp()
    return ksp, nsp


_matrices = {}   # the KSPs reference these matrices; keep them alive


def rebuild_solvers():
    """(Re)assemble matrices and solvers; returns the lumped mass vector."""
    global tentVelKSP, presStepKSP, velCorrectionKSP, presNullSpace

    if comm.rank == 0:
        print("Assembling tentative velocity matrix...", flush=True)

    #_matrices["tent"] = dune.fem.assemble([tentVelBilinForm] + bcVel)
    
    _matrices["tent"] = dune.fem.assemble(
    [tentVelBilinForm] + bcVel
    )

    if comm.rank == 0:
        print("Tentative velocity matrix assembled!", flush=True)

    if comm.rank == 0:
        print("Assembling pressure matrix...", flush=True)

    _matrices["pres"] = dune.fem.assemble(presStepBilinForm)

    if comm.rank == 0:
        print("Assembling velocity correction matrix...", flush=True)

    _matrices["corr"] = dune.fem.assemble([velCorrectionBilinForm] + bcVel)

    if comm.rank == 0:
        print("Creating tentative velocity solver...", flush=True)

    tentVelKSP = make_velocity_ksp(_matrices["tent"].as_petsc)

    if comm.rank == 0:
        print("Creating velocity correction solver...", flush=True)

    velCorrectionKSP = make_velocity_ksp(_matrices["corr"].as_petsc)

    if comm.rank == 0:
        print("Creating pressure solver...", flush=True)

    presStepKSP, presNullSpace = make_pressure_ksp(_matrices["pres"].as_petsc)

    if comm.rank == 0:
        print("Building lumped mass...", flush=True)

    lump = build_lumped_mass()

    if comm.rank == 0:
        print("Lumped mass built; solver rebuild completed.", flush=True)
    
    return lump


def sync(df):
    """Refresh ghost entries after writing into a function through PETSc.

    KSP.solve only writes the entries a rank owns; without this, shared DOFs
    on the other ranks stay stale. Not needed on a single rank.
    """
    if PETSc.COMM_WORLD.size > 1:
        df.as_petsc.ghostUpdate()


def contact_radius():
    """Estimate the footprint radius from local phi=0 crossings."""

    xs = phiFnSpace.interpolate(x[0], name="x_dof").as_numpy
    ys = phiFnSpace.interpolate(x[1], name="y_dof").as_numpy
    zs = phiFnSpace.interpolate(x[2], name="z_dof").as_numpy

    wall = np.abs(zs) < 1e-8
    radii = np.sqrt((xs[wall] - xc)**2 + (ys[wall] - yc)**2)
    values = phi_n.as_numpy[wall]

    # No crossing found locally: use -inf as the reduction sentinel.
    local_radius = -np.inf

    if len(radii) >= 2:
        order = np.argsort(radii)
        radii = radii[order]
        values = values[order]

        crossings = np.where(values[:-1] * values[1:] < 0)[0]

        if len(crossings):
            k = crossings[-1]
            local_radius = float(
                radii[k] - values[k] *
                (radii[k+1] - radii[k]) /
                (values[k+1] - values[k])
            )

    # IMPORTANT: every MPI rank must execute this collective.
    global_radius = comm.max(local_radius)

    if not np.isfinite(global_radius):
        return np.nan

    return global_radius


mass_diag_local = rebuild_solvers()

if comm.rank == 0:
    print(f"dt = {dt}, steps = {numSteps}", flush=True)


#%% Time marching

t = 0.0
for n in range(numSteps):
    t += dt

    if comm.rank == 0:
        print(f"Starting step {n}", flush=True)

    # right-hand sides for phi, mu
    phi_form_op(zeroFn, rhs_AC_fn)
    mu_form_op(zeroFn, rhs_Mu_fn)

    if comm.rank == 0:
        print("  Phase-field RHS assembled", flush=True)

    # tentative velocity
    tentVelOp(zeroVelFn, rhsFnTentVel)

    if comm.rank == 0:
        print("  Tentative velocity RHS assembled", flush=True)

    tentVelKSP.solve(rhsFnTentVel.as_petsc, vel_star.as_petsc)
    sync(vel_star)

    if comm.rank == 0:
        print("  Tentative velocity solve completed", flush=True)

    # pressure
    presStepOp(zeroPresFn, rhsFnPresStep)
    presNullSpace.remove(rhsFnPresStep.as_petsc)
    presStepKSP.solve(rhsFnPresStep.as_petsc, pres_star.as_petsc)
    sync(pres_star)

    if comm.rank == 0:
        print("  Pressure solve completed", flush=True)

    # velocity correction
    velCorrectionOp(zeroVelFn, rhsFnVelCorrection)
    velCorrectionKSP.solve(
        rhsFnVelCorrection.as_petsc, vel_nP1.as_petsc
    )
    sync(vel_nP1)

    if comm.rank == 0:
        print("  Velocity correction completed", flush=True)

    # phi, mu
    phi_nP1.as_numpy[:] = (
        rhs_AC_fn.as_numpy / mass_diag_local + phi_n.as_numpy
    )
    mu_n.as_numpy[:] = rhs_Mu_fn.as_numpy / mass_diag_local

    phi_n.assign(phi_nP1)
    vel_n.assign(vel_nP1)

    if comm.rank == 0:
        print("  Phase field and velocity updated", flush=True)

    mass_n = dune.fem.integrate((phi_n + 1) / 2)

    if comm.rank == 0:
        print("  Mass calculated", flush=True)

    if not np.isfinite(mass_n):
        raise RuntimeError(f"non-finite phase-field mass at step {n}")

    mass_diff.assign(float(mass_n - mass_init))

    if adaptEvery and (n + 1) % adaptEvery == 0:
        adapt_to_interface(phi_n, all_fns)
        mass_diag_local = rebuild_solvers()
        
    if n % outEvery == 0:
    
        if comm.rank == 0:
            print("Starting velocity interpolation", flush=True)
    
        vel3.interpolate(
            ufl.as_vector([vel_n[0], vel_n[1], vel_n[2]])
        )
    
        if comm.rank == 0:
            print("Velocity interpolation completed", flush=True)
            print("Starting phi VTK output", flush=True)
    
        mesh.writeVTK(
            os.path.join(outDirName, f"phi_{n:06d}"),
            pointdata=[phi_n]
        )
    
        if comm.rank == 0:
            print("Phi VTK output completed", flush=True)
            print("Starting velocity VTK output", flush=True)
    
        mesh.writeVTK(
            os.path.join(outDirName, f"vel_{n:06d}"),
            pointdata=[vel_n]
        )
    
        if comm.rank == 0:
            print("Velocity VTK output completed", flush=True)
            print("Starting contact radius calculation", flush=True)
    
        footprint_radius = contact_radius()
    
        if comm.rank == 0:
            print("Contact radius calculation completed", flush=True)
            print(
                f"n={n} t={t:.4f} "
                f"mass_diff={mass_n - mass_init:.3e} "
                f"footprint_radius={footprint_radius:.3f}",
                flush=True
            )

    # if n % outEvery == 0:
    #     if comm.rank == 0:
    #         print("  Starting output diagnostics", flush=True)

    #     vel3.interpolate(ufl.as_vector([vel_n[0], vel_n[1], vel_n[2]]))
    #     vel_mag = np.linalg.norm(
    #         vel3.as_numpy.reshape(-1, 3), axis=1
    #     )
    #     vmax = comm.max(float(vel_mag.max()))
    #     phimin = comm.min(float(phi_n.as_numpy.min()))
    #     phimax = comm.max(float(phi_n.as_numpy.max()))

    #     footprint_radius = contact_radius()

    #     if comm.rank == 0:
    #         print(
    #             f"n={n} t={t:.4f} max|u|={vmax:.3e} "
    #             f"mass_diff={mass_n - mass_init:.3e} "
    #             f"phi=[{phimin:.3f},{phimax:.3f}] "
    #             f"footprint_radius={footprint_radius:.3f}",
    #             flush=True
    #         )

    #     mesh.writeVTK(
    #         os.path.join(outDirName, f"vel_{n:06d}"),
    #         pointdata=[vel3]
    #     )
    #     mesh.writeVTK(
    #         os.path.join(outDirName, f"phi_{n:06d}"),
    #         pointdata=[phi_n]
    #     )

    #     if comm.rank == 0:
    #         print("  VTK output completed", flush=True)