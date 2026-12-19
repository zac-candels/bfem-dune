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
L_y = 4
xc, yc = L_x/2, R0 - 0.6*R0

useAMR = True
if useAMR:
    Nx, Ny, maxLevel = 40, 10, 5      # coarse base mesh, refined at the interface
else:
    Nx, Ny, maxLevel = 120, 40, 0
adaptEvery = 10
outEvery = 200

WORKDIR = os.getcwd()
outDirName = os.path.join(WORKDIR, "test")
os.makedirs(outDirName, exist_ok=True)


#%% Mesh

domain = dune.grid.cartesianDomain([0.0, 0.0], [L_x, L_y], [Nx, Ny])

mesh = dune.fem.view.adaptiveLeafGridView(
    dune.alugrid.aluConformGrid(domain, lbMethod=9))
mesh.hierarchicalGrid.loadBalance()

h_min = np.inf
for element in mesh.elements:
    corners = np.asarray(element.geometry.corners)
    h_element = max(
        np.linalg.norm(a - b)
        for i, a in enumerate(corners)
        for b in corners[i + 1:]
    )
    h_min = min(h_min, h_element)
h_min = comm.min(float(h_min))

# time step tied to the finest mesh size (the explicit phi/mu stage needs it)
if useAMR:
    h_min = h_min * (1/2**3)
    dt = 0.05 * h_min
else:
    dt = 0.01
beta_mass_diff = 0.01*dt
numSteps = int(Tfinal/dt)


#%% Function spaces
# velocity and pressure on PETSc storage (parallel linear solves);
# phi, mu on default storage so that .as_numpy keeps working

velFnSpace = dune.fem.space.lagrange(mesh, order=2, dimRange=2, storage="petsc")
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


#%% Discrete functions

x = ufl.SpatialCoordinate(phiFnSpace)

phiInitExpr = -ufl.tanh((ufl.sqrt(pow(x[0]-xc, 2) + pow(x[1]-yc, 2)) - R0)
                        / (ufl.sqrt(2)*interfaceThickness))

vel_n = velFnSpace.interpolate((0.0, 0.0), "vel_n")
vel_star = vel_n.copy(name="vel_star")
vel_nP1 = vel_n.copy(name="vel_nP1")

pres_star = presFnSpace.interpolate(0, "pres_star")

phi_n = phiFnSpace.interpolate(phiInitExpr, name="phi_n")
phi_nP1 = phi_n.copy(name="phi_nP1")
mu_n = phiFnSpace.interpolate(0, "mu_n")

zeroVelFn = velFnSpace.zero.copy()
zeroPresFn = presFnSpace.zero.copy()
zeroFn = phiFnSpace.zero.copy()

rhsFnTentVel = velFnSpace.zero.copy()
rhsFnVelCorrection = velFnSpace.zero.copy()
rhsFnPresStep = presFnSpace.zero.copy()
rhs_AC_fn = phiFnSpace.zero.copy()
rhs_Mu_fn = phiFnSpace.zero.copy()

mass_diff = dune.ufl.Constant(1e-9)

# everything that has to survive (or be re-zeroed) when the mesh changes
all_fns = [vel_n, vel_star, vel_nP1, pres_star,
           phi_n, phi_nP1, mu_n,
           zeroVelFn, zeroPresFn, zeroFn,
           rhsFnTentVel, rhsFnVelCorrection, rhsFnPresStep,
           rhs_AC_fn, rhs_Mu_fn]


#%% Boundary conditions

zeroVelocity = ufl.as_vector([0.0, 0.0])

noSlipLower = DirichletBC(velFnSpace, zeroVelocity, x[1] <= 1e-8)
noSlipUpper = DirichletBC(velFnSpace, zeroVelocity, L_y - x[1] <= 1e-8)
noSlipLeft = DirichletBC(velFnSpace, zeroVelocity, x[0] <= 1e-8)
noSlipRight = DirichletBC(velFnSpace, zeroVelocity, L_x - x[0] <= 1e-8)
bcVel = [noSlipLeft, noSlipRight, noSlipUpper, noSlipLower]

# pin the pressure at the corner node (all walls are no-slip -> pure Neumann)
pressurePin = DirichletBC(presFnSpace, 0, x[0]**2 + x[1]**2 <= 1e-8)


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

# NOTE: no phi_n*test term here; phi_n is added back after the lumped division
lin_form_AC = - dt*phiTestFn*ufl.dot(vel_n, ufl.grad(phi_n))*ufl.dx \
    - dt*M_tilde*phiTestFn*mu_n*ufl.dx \
    - (beta_mass_diff/dt)*mass_diff*ufl.sqrt(ufl.dot(ufl.grad(phi_n), ufl.grad(phi_n)))*phiTestFn*ufl.dx \
    - 0.5*dt**2*ufl.dot(vel_n, ufl.grad(phiTestFn))*ufl.dot(vel_n, ufl.grad(phi_n))*ufl.dx

lin_form_mu = A*phi_n*(phi_n**2 - 1)*phiTestFn*ufl.dx \
    + kappa*ufl.dot(ufl.grad(phi_n), ufl.grad(phiTestFn))*ufl.dx \
    + kappa/(np.sqrt(2)*interfaceThickness)*np.cos(theta)*(phi_n**2 - 1)*phiTestFn*ufl.ds(3)


#%% Operators (right-hand sides; the BCs make the constrained rows 0)

tentVelOp = dune.fem.operator.galerkin(
    [tentVelLinForm - ufl.dot(velTrialFn, velTestFn)*ufl.dx] + bcVel)
presStepOp = dune.fem.operator.galerkin(
    [presStepLinForm - presTrialFn*presTestFn*ufl.dx, pressurePin])
velCorrectionOp = dune.fem.operator.galerkin(
    [velCorrectionLinForm - ufl.dot(velTrialFn, velTestFn)*ufl.dx] + bcVel)

phi_form_op = dune.fem.operator.galerkin(
    lin_form_AC - phiTrialFn*phiTestFn*ufl.dx)
mu_form_op = dune.fem.operator.galerkin(
    lin_form_mu - phiTrialFn*phiTestFn*ufl.dx)

lumpOp = dune.fem.operator.galerkin(
    1.0*phiTestFn*ufl.dx - phiTrialFn*phiTestFn*ufl.dx)


#%% Linear solvers and lumped mass

def build_lumped_mass():
    lumpVec = phiFnSpace.zero.copy()
    lumpOp(zeroFn, lumpVec)
    return lumpVec.as_numpy.copy()


def make_ksp(petscMat, kind):
    ksp = PETSc.KSP().create(comm=PETSc.COMM_WORLD)
    ksp.setOperators(petscMat)
    if PETSc.COMM_WORLD.size == 1:
        ksp.setType("preonly")
        ksp.getPC().setType("lu")           # PETSc's own LU (serial)
    else:
        ksp.setType("gmres")
        ksp.setTolerances(rtol=1e-10)
        ksp.setInitialGuessNonzero(True)
        ksp.getPC().setType("gamg" if kind == "pressure" else "bjacobi")
    ksp.setFromOptions()                    # allows -ksp_monitor etc.
    try:
        ksp.setUp()
    except PETSc.Error:
        # e.g. no built-in LU for this matrix type: iterate instead
        ksp.setType("gmres")
        ksp.setTolerances(rtol=1e-12)
        ksp.setInitialGuessNonzero(True)
        ksp.getPC().setType("bjacobi")
        ksp.setUp()
    return ksp


_keepAlive = {}      # the KSPs reference these matrices; keep them alive


def rebuild_solvers():
    """Reassemble matrices + factorizations; call after every gridAdapt."""
    global tentVelKSP, presStepKSP, velCorrectionKSP
    _keepAlive["tent"] = dune.fem.assemble([tentVelBilinForm] + bcVel)
    _keepAlive["pres"] = dune.fem.assemble([presStepBilinForm, pressurePin])
    _keepAlive["corr"] = dune.fem.assemble([velCorrectionBilinForm] + bcVel)
    tentVelKSP = make_ksp(_keepAlive["tent"].as_petsc, "vel")
    presStepKSP = make_ksp(_keepAlive["pres"].as_petsc, "pressure")
    velCorrectionKSP = make_ksp(_keepAlive["corr"].as_petsc, "vel")
    return build_lumped_mass()


#%% Adaptive mesh refinement

def adapt(functions):
    marker = dune.fem.GridMarker(
        1 - phi_n**2,
        refineTolerance=0.6,
        coarsenTolerance=0.2,
        minLevel=0,
        maxLevel=maxLevel)
    dune.fem.gridAdapt(marker, functions)


# refine around the initial interface before starting
for _ in range(maxLevel):
    adapt(all_fns)
    phi_n.interpolate(phiInitExpr)

# after pre-refinement, so the reference mass matches the refined mesh
mass_init = dune.fem.integrate((phi_n + 1) / 2)

mass_diag_local = rebuild_solvers()

if comm.rank == 0:
    print("about to start time marching, dt =", dt, "steps =", numSteps,
          flush=True)


#%% Time marching

t = 0.0
for n in range(numSteps):
    t += dt

    # RHS for phi, mu
    phi_form_op(zeroFn, rhs_AC_fn)
    mu_form_op(zeroFn, rhs_Mu_fn)

    # tentative velocity
    tentVelOp(zeroVelFn, rhsFnTentVel)
    tentVelKSP.solve(rhsFnTentVel.as_petsc, vel_star.as_petsc)

    # pressure
    presStepOp(zeroPresFn, rhsFnPresStep)
    presStepKSP.solve(rhsFnPresStep.as_petsc, pres_star.as_petsc)

    # velocity correction
    velCorrectionOp(zeroVelFn, rhsFnVelCorrection)
    velCorrectionKSP.solve(rhsFnVelCorrection.as_petsc, vel_nP1.as_petsc)

    # phi, mu (explicit, lumped mass)
    phi_nP1.as_numpy[:] = rhs_AC_fn.as_numpy / mass_diag_local + phi_n.as_numpy
    mu_n.as_numpy[:] = rhs_Mu_fn.as_numpy / mass_diag_local

    phi_n.assign(phi_nP1)
    vel_n.assign(vel_nP1)

    mass_n = dune.fem.integrate((phi_n + 1) / 2)
    mass_diff.assign(mass_n - mass_init)

    # adapt mesh, then rebuild everything tied to the old mesh
    if useAMR and n % adaptEvery == 0:
        adapt(all_fns)
        mass_diag_local = rebuild_solvers()

    if n % outEvery == 0:
        vel3.interpolate(ufl.as_vector([vel_n[0], vel_n[1], 0]))
        vel_mag = np.linalg.norm(vel3.as_numpy.reshape(-1, 3), axis=1)
        vmax = comm.max(float(vel_mag.max()))
        phimin = comm.min(float(phi_n.as_numpy.min()))
        phimax = comm.max(float(phi_n.as_numpy.max()))

        if comm.rank == 0:
            print(f"n={n} t={t:.4f} max|u|={vmax:.3e} "
                  f"mass_diff={mass_n - mass_init:.3e} "
                  f"phi=[{phimin:.3f},{phimax:.3f}]", flush=True)

        mesh.writeVTK(os.path.join(outDirName, f"vel_{n:06d}"),
                      pointdata=[vel3])
        mesh.writeVTK(os.path.join(outDirName, f"phi_{n:06d}"),
                      pointdata=[phi_n])