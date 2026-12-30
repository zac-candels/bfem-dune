import os
import argparse
os.environ["DUNE_LOG_LEVEL"] = "ERROR"
from mpi4py import MPI
import gmsh
from dune.ufl import Constant, DirichletBC
import dune
import dune.alugrid
import numpy as np
import time
from collections import defaultdict
from dune.common import comm
from dune.grid import reader
import ufl
from dune.alugrid import aluConformGrid
from dune.fem.view import adaptiveLeafGridView

def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument("--M_tilde", type=float, default=1.0)

    return parser.parse_args()


args = parse_arguments()

#%% Physical / numerical parameters
A = 0.15
kappa = 0.002
interfaceThickness = np.sqrt(kappa/A)
M_tilde = args.M_tilde

rho_init = 1.0
nu = 1/3
c_s = np.sqrt(1/3)
tau_1 = 0.5    # relaxation time in the phi = +1 phase (the drop, as phi_init = -tanh(x - xc))
tau_2 = tau_1/50 
dt_fac = 0.2 



# Wetting: contact angle (measured through the liquid, phi = +1)
theta_out_deg = 90      # outside the capillary tube
theta_tube_deg = 60     # on the inner faces of the capillary tube
cos_theta_out = np.cos(np.radians(theta_out_deg))
cos_theta_tube = np.cos(np.radians(theta_tube_deg))



# Optional gravity acting on the liquid phase (0 = off, see note in README/answer)
g_grav = 0.0

Q = 9

xi_values = np.asarray([
    (0.0,  0.0),
    (1.0,  0.0),
    (0.0,  1.0),
    (-1.0, 0.0),
    (0.0, -1.0),
    (1.0,  1.0),
    (-1.0, 1.0),
    (-1.0, -1.0),
    (1.0, -1.0),
])

#%% Geometry: box + capillary tube (two parallel solid plates in 2D)
L_x = 10
L_y = 10
liquid_level = L_y/4            # initial free-surface height

tube_xc = L_x/2                 # tube centre line
tube_gap = 1.5                  # inner width of the capillary
tube_wall = 0.3                 # plate thickness
tube_y0 = 0.6                   # bottom end of the tube (below liquid_level)
tube_y1 = 8                   # top end of the tube (above liquid_level)
mesh_h = 3                 # coarse mesh size (before adaptive refinement)

assert tube_y0 < liquid_level < tube_y1, "tube must be partially immersed"

sigma = (2*np.sqrt(2)/3)*np.sqrt(kappa*A)
drho = sigma*abs(cos_theta_tube)/(tube_gap/2) / c_s**2
print(f"sigma={sigma:.4f}, expected density change={drho:.3f}")

#%% Prepare output
WORKDIR = os.getcwd()
outDirName = os.path.join(WORKDIR, f"sebastianMod_tauL{tau_1}_M{M_tilde}_meshSize{mesh_h}")
os.makedirs(outDirName, exist_ok=True)

log_file = open(outDirName + "/simulation_log.txt", "w")
log_file.write(f"{'n' :>15}"
               f"{'t':>15}"
               f"{'h_meniscus':>15}"
               f"{'max ||u||':>15}\n")
log_file.flush()

# Washburn diagnostics
diagnostic_interval = 1000
flux_y = tube_y0 + 0.5       # fixed cross-section inside the capillary
flux_band = 0.10             # thickness used to approximate the cross-section integral
diagnostic_file = open(outDirName + "/washburn_diagnostics.csv", "w")
diagnostic_file.write(
    "n,t,h_meniscus,L,Q_liquid,Ubar,Vm,L_dLdt,max_speed\\n"
)
diagnostic_file.flush()
previous_diag = None



#%% Build mesh (box with two plates removed) with gmsh

def make_mesh_file(fname):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("capillary")
    occ = gmsh.model.occ

    box = occ.addRectangle(0.0, 0.0, 0.0, L_x, L_y)
    x_left = tube_xc - tube_gap/2 - tube_wall
    x_right = tube_xc + tube_gap/2
    plate_l = occ.addRectangle(x_left, tube_y0, 0.0, tube_wall, tube_y1 - tube_y0)
    plate_r = occ.addRectangle(x_right, tube_y0, 0.0, tube_wall, tube_y1 - tube_y0)

    out, _ = occ.cut([(2, box)], [(2, plate_l), (2, plate_r)])
    occ.synchronize()

    surfaces = [tag for dim, tag in out if dim == 2]
    gmsh.model.addPhysicalGroup(2, surfaces, 1)

    gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_h)
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.5*mesh_h)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)   # format read by DUNE
    gmsh.option.setNumber("Mesh.Binary", 0)
    gmsh.model.mesh.generate(2)
    gmsh.write(fname)
    gmsh.finalize()

mshFile = os.path.join(outDirName, "capillary.msh")
if comm.rank == 0:
    make_mesh_file(mshFile)
MPI.COMM_WORLD.Barrier()

mesh = adaptiveLeafGridView(
    aluConformGrid((reader.gmsh, mshFile), dimgrid=2, lbMethod=9))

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

h_min = h_min*(1/2**3)

h_min = comm.min(h_min)
h_min = h_min*(1/2**3)

Tfinal = 1500
dt = 0.1*h_min
dt_c = dune.ufl.Constant(dt, name="dt")
beta_mass_diff = 0.01*dt_c
numSteps = int(Tfinal/dt)
# Corresponding weights
w = np.array([
    4/9,
    1/9, 1/9, 1/9, 1/9,
    1/36, 1/36, 1/36, 1/36
])

xi = [
        dune.ufl.Constant((0.0,  0.0)),
        dune.ufl.Constant((1.0,  0.0)),
        dune.ufl.Constant((0.0,  1.0)),
        dune.ufl.Constant((-1.0,  0.0)),
        dune.ufl.Constant((0.0, -1.0)),
        dune.ufl.Constant((1.0,  1.0)),
        dune.ufl.Constant((-1.0,  1.0)),
        dune.ufl.Constant((-1.0, -1.0)),
        dune.ufl.Constant((1.0, -1.0)),
    ]


#%% Create finite-element space

print("\nSTEP 8: Creating finite-element space", flush=True)

V = dune.fem.space.lagrange(mesh, order=1)

V_vec = dune.fem.space.lagrange(mesh, order=1, dimRange=2)

x = ufl.SpatialCoordinate(V)
n_f = ufl.FacetNormal(V)
print("\nSTEP 9: Finite-element space created successfully", flush=True)


#%% Create function space and finite-element functions for the solution

V = dune.fem.space.lagrange(mesh, order=1)

V_vec3 = dune.fem.space.lagrange(mesh, order=1, dimRange=3)
vel3 = V_vec3.interpolate(dune.ufl.Constant((0, 0, 0)), name="vel")

v = ufl.TestFunction(V)

phi_trial = ufl.TrialFunction(V)
mu_trial = ufl.TrialFunction(V)
f_trial = ufl.TrialFunction(V)
f_n = []
f_star = []
f_nP1 = []

lumpOp = dune.fem.operator.galerkin(1.0 * v * ufl.dx - f_trial * v * ufl.dx)

initFn = V.interpolate(0, "initFn")
for idx in range(Q):
    f_star.append( initFn.copy(name=f"f_star{idx}") )
    f_nP1.append( initFn.copy(name=f"f_nP1{idx}") )

phi_nP1 = initFn.copy(name="phi_nP1")
mu_n = initFn.copy(name="mu_n")

x = ufl.SpatialCoordinate(V)

# Initial condition: liquid (phi = +1) for y < L_y/3, gas (phi = -1) above.
# Flat interface with the equilibrium tanh profile.
phiInitExpr = ufl.tanh((liquid_level - x[1]) / (ufl.sqrt(2)*interfaceThickness))

phi_n = V.interpolate(phiInitExpr, name="phi_n")
mass_init = dune.fem.integrate((phi_n + 1) / 2)
mass_diff = dune.ufl.Constant(1e-9)

tau =(1 + phi_n)*tau_1/2 + (1 - phi_n)*tau_2/2

# Body force: capillary force mu*grad(phi) (+ optional gravity on the liquid)
gravityForce = ufl.as_vector((0.0, -g_grav*(phi_n + 1)/2))
forceDensity = mu_n * ufl.grad(phi_n) + gravityForce

t = dune.ufl.Constant(0.0)

#%% Define functions to compute density, velocity, body force
# and equilibrium distributions

def getDens(f_n):
    return sum(f_n)

def getVel(f_n, forceDensity):
    density = sum(f_n)
    momentum = f_n[0] * xi[0]
    for idx in range(1, Q):
        momentum += f_n[idx] * xi[idx]
    velTerm1 = momentum/density
    velTerm2 = forceDensity * dt / (2 * density)
    return velTerm1 + velTerm2


def build_inv_mass():
    lumpVec = V.zero.copy()
    lumpOp(zeroFn, lumpVec)             # lumpOp created ONCE, outside this function
    return 1.0 / lumpVec.as_numpy

def getMomDensity(f_n):
    momentumDens = np.zeros((f_n[0].size, 2))
    for i in range(1, Q):
        momentumDens[:, 0] += xi_values[i, 0]*f_n[i]
        momentumDens[:, 1] += xi_values[i, 1]*f_n[i]

    return momentumDens


def fEquilInit(vel_idx):

    vel_0 = -dune.ufl.Constant( (0.0, 0.0) )

    c = xi[vel_idx]
    c_dot_u = ufl.inner(c, vel_0)
    return w[vel_idx] * rho_init * (
        1
        + c_dot_u / c_s**2
        + c_dot_u**2 / (2*c_s**4)
        - ufl.inner(vel_0, vel_0) / (2*c_s**2)
        )


def f_equil(vel_idx, velocity, density, velSquared):

    # Compute ci . u for this direction
    c_dot_u = ufl.inner(velocity, xi[vel_idx])

    feq = w[vel_idx] * density * (1 + 3*c_dot_u + 4.5*c_dot_u**2 - 1.5*velSquared)

    return feq


def body_Force(vel, vel_idx, Force_density):
    prefactor = w[vel_idx]
    inverse_cs2 = 1 / c_s**2
    inverse_cs4 = 1 / c_s**4

    xi_dot_prod_F = xi[vel_idx][0]*Force_density[0]\
        + xi[vel_idx][1]*Force_density[1]

    u_dot_prod_F = vel[0]*Force_density[0] + vel[1]*Force_density[1]

    xi_dot_u = xi[vel_idx][0]*vel[0] + xi[vel_idx][1]*vel[1]

    Force = prefactor*(inverse_cs2*(xi_dot_prod_F - u_dot_prod_F)
                       + inverse_cs4*xi_dot_u*xi_dot_prod_F)

    return Force


for idx in range(Q):
    if comm.rank == 0:
        print("idx = ", idx)
    f_n.append( V.interpolate(
        fEquilInit(idx),
        name=f"f_n{idx}") )


# Meniscus height inside the capillary: highest liquid (phi > 0) DOF near the
# tube centre line, above the bottom end of the tube.
def meniscusHeight(phi_n, dof_coords):
    phi = np.asarray(phi_n.as_numpy).reshape(-1)
    in_core = (np.abs(dof_coords[:, 0] - tube_xc) < tube_gap/4) \
        & (dof_coords[:, 1] > tube_y0)
    liquid = in_core & (phi > 0)
    local_max = dof_coords[liquid, 1].max() if liquid.any() else -np.inf
    return comm.max(float(local_max))


#%% Wetting boundary condition (spatially varying contact angle)

if comm.rank == 0:
    print("starting to create BCs\n\n", flush=True)

# Indicator of the inner faces of the capillary tube. Quadrature points on the
# plate end caps and outer faces have |x - xc| > gap/2, so they are excluded.
inside_tube = ufl.conditional(
    ufl.And(abs(x[0] - tube_xc) < tube_gap/2 + 1e-8,
            ufl.And(x[1] > tube_y0 - 1e-8, x[1] < tube_y1 + 1e-8)),
    1.0, 0.0)

cos_theta_wall = inside_tube*cos_theta_tube + (1.0 - inside_tube)*cos_theta_out

if comm.rank == 0:
    print("done making BCs\n\n", flush=True)

#%% Define linear and bilinear forms

bilinFormsStream = []
linear_forms_stream = []

bilinFormsColl = []
linear_forms_collision = []

if comm.rank == 0:
    print("going to create ufl functions for density, vel, velStar \n\n", flush=True)

rho_n = initFn.copy(name="rho_n")
velocity_n = V_vec.interpolate((0.0, 0.0), name="velocity_n")
velStar_n = V_vec.interpolate((0.0, 0.0), name="velocity_n")
velSquared = ufl.inner(velocity_n, velocity_n)
F_h = V_vec.interpolate((0.0, 0.0), name="F_h")

# Liquid-volume flux through a thin horizontal band in the capillary.
# Dividing the band integral by its thickness approximates the cross-section
# flux Q = integral_gap ((phi+1)/2) u_y dx (per unit out-of-plane depth).
flux_band_indicator = ufl.conditional(
    ufl.And(
        abs(x[1] - flux_y) < flux_band/2,
        ufl.And(
            x[0] > tube_xc - tube_gap/2,
            x[0] < tube_xc + tube_gap/2
        )
    ),
    1.0, 0.0
)
liquid_flux_band_expr = (
    (phi_n + 1)/2 * velocity_n[1] * flux_band_indicator / flux_band
)

# Lumped L2 projection of the total body force
v2 = ufl.TestFunction(V_vec)
f2 = ufl.TrialFunction(V_vec)
F_op = dune.fem.operator.galerkin(
    ufl.inner(forceDensity, v2)*ufl.dx - ufl.inner(f2, v2)*ufl.dx)
rhsF  = V_vec.zero.copy()
zeroF = V_vec.zero.copy()

if comm.rank == 0:
    print("about to start making AC forms \n\n", flush=True)

lin_form_AC =  - dt*v*ufl.dot(velocity_n, ufl.grad(phi_n))*ufl.dx\
    - dt*M_tilde*v*mu_n*ufl.dx - (beta_mass_diff/dt)*mass_diff*ufl.sqrt( ufl.dot(ufl.grad(phi_n), ufl.grad(phi_n)) )*v*ufl.dx\
        - 0.5*dt**2 * ufl.dot(velocity_n, ufl.grad(v)) * ufl.dot(velocity_n, ufl.grad(phi_n)) *ufl.dx

# Chemical potential with the wetting boundary term on ALL solid boundaries
# (outer box walls and tube plates). cos(90 deg) = 0 outside the tube, so the
# term only acts on the inner faces of the tube (cos(60 deg) = 0.5).
lin_form_mu = A*phi_n*(phi_n**2 - 1)*v*ufl.dx \
    + kappa*ufl.dot(ufl.grad(phi_n), ufl.grad(v))*ufl.dx \
    + cos_theta_wall*kappa/(np.sqrt(2)*interfaceThickness) \
      *(phi_n**2 - 1)*v*ufl.ds

if comm.rank == 0:
    print("finished making AC forms \n\n", flush=True)

opp_idx = {0: 0, 1: 3, 2: 4, 3: 1, 4: 2, 5: 7, 6: 8, 7: 5, 8: 6}

for idx in range(Q):

    bilinFormsStream.append(f_trial * v * ufl.dx)
    bilinFormsColl.append(f_trial*v*ufl.dx)

    double_dot_product_term = -0.5*dt**2 * ufl.inner(xi[idx], ufl.grad(f_star[idx]))\
        * ufl.inner(xi[idx], ufl.grad(v)) * ufl.dx

    dot_product_force_term = 0.5*dt**2 * ufl.inner(xi[idx], ufl.grad(v))\
        * body_Force(velStar_n, idx, forceDensity) * ufl.dx


    lin_form_idx = - dt*v*ufl.inner(xi[idx], ufl.grad(f_star[idx]))*ufl.dx\
        + dt*v*body_Force(velStar_n, idx, forceDensity)*ufl.dx\
        + double_dot_product_term\
        + dot_product_force_term

    # Weak bounce-back on every boundary facet (box walls and tube plates)
    if idx != 0:
        xi_dot_n = ufl.inner(xi[idx], n_f)
        inflow   = ufl.min_value(xi_dot_n, 0.0)        # nonzero only where xi.n < 0
        f_bc     = f_star[opp_idx[idx]]                # bounced-back value
        lin_form_idx += - dt * v * inflow * (f_bc - f_star[idx]) * ufl.ds

    f_eq_idx = f_equil(
        idx,
        velocity_n,
        rho_n,
        velSquared)

    lin_form_coll = ( - dt/(tau) * (f_n[idx] - f_eq_idx) )*v*ufl.dx

    linear_forms_stream.append(lin_form_idx)
    linear_forms_collision.append(lin_form_coll)

if comm.rank == 0:
    print("finished making LB forms\n\n", flush=True)

rhsVecCollision = []
rhsVecStreaming = []

collisionOps = []
streamingOps = []
f_nP1_arrays = []
f_n_arrays = []
f_star_arrays= []
for idx in range(Q):
    collForm = linear_forms_collision[idx]
    streamForm = linear_forms_stream[idx]
    collisionOps.append( dune.fem.operator.galerkin(collForm - f_trial*v*ufl.dx) )
    streamingOps.append( dune.fem.operator.galerkin(streamForm - f_trial*v*ufl.dx) )

    rhsVecCollision.append(V.zero.copy())
    rhsVecStreaming.append(V.zero.copy())

    f_nP1_arrays.append(f_nP1[idx].as_numpy)
    f_n_arrays.append(f_n[idx].as_numpy)
    f_star_arrays.append(f_star[idx].as_numpy)

phi_form_op = dune.fem.operator.galerkin(lin_form_AC - f_trial*v*ufl.dx)
mu_form_op = dune.fem.operator.galerkin(lin_form_mu - f_trial*v*ufl.dx)
phiMassFormOp = dune.fem.operator.galerkin((phi_n+1)/2*v*ufl.dx - f_trial*v*ufl.dx)
rhs_AC_fn = V.zero.copy()
rhs_Mu_fn = V.zero.copy()

zeroFn = V.zero.copy()


def build_solvers():

    lumpOp = dune.fem.operator.galerkin(
        1.0 * v * ufl.dx - f_trial * v * ufl.dx
    )

    lumpVec = V.zero.copy()
    lumpOp(zeroFn, lumpVec)

    mass_diag_local = lumpVec.as_numpy.copy()

    return mass_diag_local

mass_diag_local = build_solvers()

#%% Refine mesh once before time-stepping commences

transfer = f_n + [phi_n, mu_n, velocity_n, zeroFn, zeroF]

def adapt_mesh():
    global f_star_arrays, f_n_arrays, mass_diag_local, inv_mass
    marker = dune.fem.GridMarker(1 - phi_n**2, refineTolerance=0.1,
                                 coarsenTolerance=0.01, minLevel=0, maxLevel=8)
    dune.fem.gridAdapt(marker, transfer)

    # Old numpy views refer to the pre-adaptation storage
    f_star_arrays = [f.as_numpy for f in f_star]
    f_n_arrays    = [f.as_numpy for f in f_n]

    mass_diag_local = build_solvers()
    inv_mass = 1.0 / mass_diag_local

for _ in range(8):                       # before the time loop
    phi_n.interpolate(phiInitExpr)       # re-sample exact profile on current mesh
    adapt_mesh()
phi_n.interpolate(phiInitExpr)
mass_init = dune.fem.integrate((phi_n + 1)/2)

inv_mass = build_inv_mass()

#%% Time-stepping

if comm.rank == 0:
    print("about to start time-stepping\n\n", flush=True)

for n in range(numSteps):

    # --- force (depends only on mu_n, phi_n, unchanged until end of step)
    zeroF.as_numpy[:] = 0.0
    F_op(zeroF, rhsF)
    Fv = F_h.as_numpy.reshape(-1, 2)
    Fv[:] = rhsF.as_numpy.reshape(-1, 2) * inv_mass[:, None]

    # --- density and velocity from f_n (once)
    rho = np.sum(f_n_arrays, axis=0)
    rho_n.as_numpy[:] = rho
    u = (getMomDensity(f_n_arrays) + 0.5*dt*Fv) / rho[:, None]
    velocity_n.as_numpy.reshape(-1, 2)[:] = u
    velStar_n.as_numpy.reshape(-1, 2)[:] = u
    
    phi_form_op(zeroFn, rhs_AC_fn)
    mu_form_op(zeroFn, rhs_Mu_fn)

    # Do collision
    for idx in range(Q):
        collisionOps[idx](zeroFn, rhsVecCollision[idx])
        b_local = rhsVecCollision[idx].as_numpy

        f_star_local = b_local / mass_diag_local

        f_star_arrays[idx][:] = f_star_local + f_n_arrays[idx][:]

    # Stream all populations
    for idx in range(Q):
        streamingOps[idx](zeroFn, rhsVecStreaming[idx])
        b_local = rhsVecStreaming[idx].as_numpy

        f_n_local = b_local / mass_diag_local

        f_n_arrays[idx][:] = f_n_local + f_star_arrays[idx][:]

    b_phi_local = rhs_AC_fn.as_numpy

    phi_local = b_phi_local / mass_diag_local

    phi_nP1.as_numpy[:] = phi_local + phi_n.as_numpy[:]

    phi_n.assign(phi_nP1)

    b_mu_local = rhs_Mu_fn.as_numpy

    mu_local = b_mu_local / mass_diag_local

    mu_n.as_numpy[:] = mu_local

    mass_n = dune.fem.integrate((phi_n + 1) / 2)

    mass_diff.assign( mass_n - mass_init )

    phi_a, mu_a = phi_n.as_numpy, mu_n.as_numpy
    rho = np.sum(f_n_arrays, axis=0)

    if n % 1000 == 0:
        print("Density min:", np.min(rho))
        print("Density max:", np.max(rho))
        print("Non-positive density:",
              np.sum(rho <= 0.0))

    if n % 100 == 0:

        adapt_mesh()

        # IMPORTANT:
        # Never use the old .as_numpy references after gridAdapt.

        f_star_arrays = [
            f_star[idx].as_numpy for idx in range(Q)]

        f_n_arrays = [
            f_n[idx].as_numpy for idx in range(Q)]

        mass_diag_local = build_solvers()
        zeroF.as_numpy[:] = 0.0

        inv_mass = build_inv_mass()

    if n % 1000 == 0:

        if comm.rank == 0:
            print("n = ", n, "writing to file", flush=True)

        xh = V.interpolate(x[0], name="x")
        yh = V.interpolate(x[1], name="y")
        dof_coords = np.column_stack([xh.as_numpy, yh.as_numpy])
        h_men = meniscusHeight(phi_n, dof_coords)

        if comm.rank == 0:
            print("meniscus height = ", h_men, flush=True)

        vel_expr = getVel(f_n, forceDensity)
        vel3.interpolate(ufl.as_vector([vel_expr[0], vel_expr[1], 0]))

        v_array = vel3.as_numpy.reshape(-1, 3)

        vel_mag = np.linalg.norm(v_array, axis=1)

        if comm.rank == 0:
            print("Min speed:", vel_mag.min(), flush=True)
            print("Max speed:", vel_mag.max(), flush=True)

            print("Max KE:", vel_mag.max()**2, flush=True)

        log_file.write(f"{n:15d}"
                       f"{n*dt:15.4f}"
                       f"{h_men:15.4f}"
                       f"{vel_mag.max():15.8g}\n")
        log_file.flush()

        # Flux is evaluated from the force-corrected velocity field.
        Q_liquid = dune.fem.integrate(liquid_flux_band_expr)
        Ubar = Q_liquid / tube_gap
        penetration = h_men - tube_y0
        current_time = n * dt
        Vm = np.nan
        L_dLdt = np.nan
        if previous_diag is not None:
            old_time, old_L = previous_diag
            delta_t = current_time - old_time
            if delta_t > 0:
                Vm = (penetration - old_L) / delta_t
                L_dLdt = penetration * Vm
        previous_diag = (current_time, penetration)

        diagnostic_file.write(
            f"{n},{current_time:.10g},{h_men:.10g},{penetration:.10g},"
            f"{Q_liquid:.10g},{Ubar:.10g},{Vm:.10g},{L_dLdt:.10g},"
            f"{vel_mag.max():.10g}\\n"
        )
        diagnostic_file.flush()

        mesh.writeVTK(os.path.join(outDirName, f"vel_{n:06d}"), pointdata=[vel3])

        mesh.writeVTK(os.path.join(outDirName, f"phi_{n:06d}"),
            pointdata=[phi_n])
