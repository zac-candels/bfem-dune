import os
os.environ["DUNE_LOG_LEVEL"] = "ERROR"

from scipy.sparse import linalg
from math import sqrt
import matplotlib.pyplot as plt
#import pygmsh
#from dune.alugrid import aluConformGrid as GridView
from dune.ufl import Constant, DirichletBC
import dune
import dune.alugrid
import scipy
import numpy as np
import os
import time
from dune.common import comm



import ufl

R0 = 2
initDropDiam = 2*R0
A = 1
kappa = 0.02
interfaceThickness = np.sqrt(kappa/A)
M_tilde = 1
theta_deg = 30
theta = theta_deg * np.pi / 180

Q = 9
Tfinal = 1500
dt = 0.0001
beta_mass_diff = 0.1
numSteps = int(Tfinal/dt)
L_x = 10
L_y = 4
Nx = 130
Ny = 40

# --- Capillary bridge geometry -----------------------------------------
# The bridge spans the gap between the two walls (height H = L_y).
# W_bridge is the half-width of the bridge AT THE WALLS (i.e. the contact
# lines start at x = xc -/+ W_bridge). The menisci are circular arcs that
# meet both walls at the equilibrium angle theta, so the bridge starts
# in static equilibrium.
xc = L_x/2
W_bridge = 6.0

# --- Wall velocities (lattice units; keep U << c_s ~ 0.577) -------------
# Top wall slides in +x with constant speed U. The bottom wall is at rest by
# default. U_bottom = -U_top gives an antisymmetric (zero net flux, no drift)
# Couette flow, which is cleaner in a closed box.
U = 0.05
u_wall_top = np.array([U, 0.0])
u_wall_bottom = np.array([0.0, 0.0])

rho_init = 1.0
c_s = np.sqrt(1/3)
tau=0.1

# Estimates for the capillary number (assumes nu = c_s^2 * tau)
sigma = (2*np.sqrt(2)/3)*np.sqrt(kappa*A)
mu_visc = rho_init*c_s**2*tau
Ca = mu_visc*U/sigma

#%% Prepare output
WORKDIR = os.getcwd()
outDirName = os.path.join(WORKDIR, f"test2")
os.makedirs(outDirName, exist_ok=True)

if comm.rank == 0:
    log_file = open(outDirName + "/simulation_log.txt", "w")
    log_file.write(f"{'n' :>15}"
                   f"{'r_cl':>15}"
                   f"{'max ||u||':>15}"
                   f"{'theta':>15}\n")
    log_file.flush()

xc, yc = L_x/2, R0 - 0.6*R0



domain = dune.grid.cartesianDomain(
    [0.0, 0.0],
    [L_x, L_y],
    [Nx, Ny])

mesh = dune.fem.view.adaptiveLeafGridView(
    dune.alugrid.aluConformGrid(domain))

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
c_lattice = np.array([
    [ 0,  0],
    [ 1,  0],
    [ 0,  1],
    [-1,  0],
    [ 0, -1],
    [ 1,  1],
    [-1,  1],
    [-1, -1],
    [ 1, -1]
], dtype=float)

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

initFn = V.interpolate(0, "initFn")
for idx in range(Q):
    #f_n.append( V.interpolate(0, "f_n{}".format(idx) ) )
    f_star.append( initFn.copy(name=f"f_star{idx}") )
    f_nP1.append( initFn.copy(name=f"f_nP1{idx}") )
    
phi_nP1 = initFn.copy(name="phi_nP1")
mu_n = initFn.copy(name="mu_n")

x = ufl.SpatialCoordinate(V)
n_f = ufl.FacetNormal(V) 

H_gap = L_y
X = abs(x[0] - xc)

delta = 2.0  # Half-width of the liquid stripe

phiInitExpr = ufl.tanh((delta - abs(x[0] - xc)) / (ufl.sqrt(2)*interfaceThickness))

phi_n = V.interpolate(phiInitExpr, name="phi_n")
mass_init = dune.fem.integrate((phi_n + 1) / 2)
mass_diff = dune.ufl.Constant(1e-9)

forceDensity = -phi_n * ufl.grad(mu_n)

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



def fEquilInit(vel_idx):
    
    forceDensity = dune.ufl.Constant((0.0, 0.0))
    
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
        print("idx = ", idx, flush=True)
    f_n.append( V.interpolate(
        fEquilInit(idx),
        name=f"f_n{idx}") )
    

# Function to evaluate FE function at a point 

from dune.common import FieldVector

def evaluate_at(u, gridView, point):
    point = np.asarray(point, dtype=float)
    local_u = u.localFunction()

    for element in gridView.elements:
        geometry = element.geometry
        local_point = geometry.local(point)

        if geometry.checkInside(local_point):
            local_u.bind(element)
            try:
                return float(local_u(local_point))
            finally:
                local_u.unbind()

    raise ValueError(f"Point {point} is outside the grid")



# Function to track contact line
def trackCL(phi_n, dof_coordinates, h):
    """
    Estimate the left contact-line position from nodal values of phi_n.

    Parameters
    ----------
    phi_n : DUNE-FemPy discrete function
        Order parameter.
    dof_coordinates : array-like, shape (N, 2)
        Coordinates corresponding to phi_n.as_numpy, in the same DOF order.
    h : float
        Mesh length scale used for filtering.
    """
    values = np.asarray(phi_n.as_numpy).reshape(-1)
    coords = np.asarray(dof_coordinates)

    # Restrict to the lower part of the domain.
    mask = coords[:, 1] < 4 * h

    # Select approximate interface points.
    mask &= (values > -0.2) & (values < 0.2)

    candidates = coords[mask]
    candidate_values = values[mask]

    if len(candidates) < 2:
        raise ValueError(
            "Not enough interface points to estimate the contact line."
        )

    # Exclude points near the left contact line.
    min_x = candidates[:, 0].min()
    keep_rightCL = candidates[:, 0] > min_x + 7 * h
    
    max_x = candidates[:, 0].max()
    keep_leftCL = candidates[:, 0] < max_x - 7*h

    candidates_rightCL = candidates[keep_rightCL]
    candidate_values_rightCL = candidate_values[keep_rightCL]
    
    candidates_leftCL = candidates[keep_leftCL]
    candidate_values_leftCL = candidate_values[keep_leftCL]



    # Leftmost and rightmost remaining points.
    left_idx = np.argmin(candidates_leftCL[:, 0])
    right_idx = np.argmax(candidates_rightCL[:, 0])

    left_x = candidates_leftCL[left_idx, 0]
    left_phi = candidate_values_leftCL[left_idx]

    right_x = candidates_rightCL[right_idx, 0]
    right_phi = candidate_values_rightCL[right_idx]

    return left_x, right_x


# Function to compute contact angle 
def computeContactAngle(c_n, h, Cn, mesh):
    angles = []
    n_vec = np.array([0.0, -1.0])

    local_c = c_n.localFunction()

    try:
        for element in mesh.elements:
            geometry = element.geometry

            # Physical element centre and its reference coordinate
            midpoint = np.asarray(geometry.center, dtype=float)
            local_point = geometry.toLocal(midpoint.tolist())

            local_c.bind(element)
            try:
                value = float(np.asarray(local_c(local_point)).reshape(-1)[0])

                # Keep points near the substrate and interface
                if midpoint[1] >= 2*h:
                    continue
                if not (-0.5 < value < 0.5):
                    continue

                # Gradient with respect to physical coordinates
                grad_c = np.asarray(local_c.jacobian(local_point)).reshape(-1)

                grad_norm = np.linalg.norm(grad_c)
                if grad_norm < 1e-14:
                    continue

                cos_theta = np.dot(grad_c, n_vec) / grad_norm
                angles.append(np.arccos(np.clip(cos_theta, -1.0, 1.0)))

            finally:
                local_c.unbind()

    finally:
        pass

    if not angles:
        raise ValueError(
            "No valid interfacial points found near the substrate."
        )

    # Preserve the original exclusion of the left contact line.
    # For that exclusion, store (midpoint, angle) pairs before averaging.
    return np.degrees(np.mean(angles))

    
#%% Define BCs

if comm.rank == 0:
    print("starting to create BCs\n\n", flush=True)

u_D = 1

dbcBottom = dune.ufl.DirichletBC(V, u_D, x[1] < 1e-8)
dbcTop = dune.ufl.DirichletBC(V, u_D, abs(L_y - x[1]) <  1e-8 )

bottomFn = V.interpolate(
    lambda x: 1.0 if abs(x[1]) < 1e-8 else 0.0,
    name="bottomFn"
)

topFn = V.interpolate(
    lambda x: 1.0 if abs(L_y - x[1]) < 1e-8 else 0.0,
    name="topFn"
)

bottomDoFs = np.where(bottomFn.as_numpy != 0)[0]
topDoFs = np.where(topFn.as_numpy != 0)[0]
    
if comm.rank == 0:
    print("done making BCs\n\n", flush=True)

def wall_dofs():
    y = V.interpolate(x[1], name="y_dof").as_numpy
    bottom = np.where(np.abs(y) < 1e-8)[0]
    top    = np.where(np.abs(L_y - y) < 1e-8)[0]
    return bottom, top

#%% Define linear and bilinear forms


bilinFormsStream = []
linear_forms_stream = []

bilinFormsColl = []
linear_forms_collision = []


bilin_form_AC = phi_trial * v * ufl.dx
bilin_form_mu = mu_trial * v * ufl.dx

if comm.rank == 0:
    print("going to create ufl functions for density, vel, velStar \n\n", flush=True)

density = getDens(f_n)
velocity_n = getVel(f_n, forceDensity)
velStar_n = getVel(f_star, forceDensity)
velSquared = ufl.inner(velocity_n, velocity_n)

if comm.rank == 0:
    print("about to start making AC forms \n\n", flush=True)

lin_form_AC = phi_n * v * ufl.dx - dt*v*ufl.dot(velocity_n, ufl.grad(phi_n))*ufl.dx\
    - dt*M_tilde*v*mu_n*ufl.dx - dt*beta_mass_diff*mass_diff*ufl.sqrt( ufl.dot(ufl.grad(phi_n), ufl.grad(phi_n)) )*v*ufl.dx\
        - 0.5*dt**2 * ufl.dot(velocity_n, ufl.grad(v)) * ufl.dot(velocity_n, ufl.grad(phi_n)) *ufl.dx

wall_ind = ufl.conditional(
    ufl.And(x[0] > 1e-6, x[0] < L_x - 1e-6),
    1.0, 0.0)

lin_form_mu = A*phi_n*(phi_n**2 - 1)*v*ufl.dx \
    + kappa*ufl.dot(ufl.grad(phi_n), ufl.grad(v))*ufl.dx \
    + wall_ind*kappa/(np.sqrt(2)*interfaceThickness)*np.cos(theta) \
      *(phi_n**2 - 1)*v*ufl.ds

if comm.rank == 0:
    print("finished making AC forms \n\n", flush=True)
    
opp_idx = {0: 0, 1: 3, 2: 4, 3: 1, 4: 2, 5: 7, 6: 8, 7: 5, 8: 6}

rho_star = getDens(f_star)

u_wall_expr = ufl.conditional(
    x[1] > L_y/2,
    ufl.as_vector(tuple(u_wall_top)),
    ufl.as_vector(tuple(u_wall_bottom))
)

for idx in range(Q):

    bilinFormsStream.append(f_trial * v * ufl.dx)
    bilinFormsColl.append(f_trial*v*ufl.dx)

    double_dot_product_term = -0.5*dt**2 * ufl.inner(xi[idx], ufl.grad(f_star[idx]))\
        * ufl.inner(xi[idx], ufl.grad(v)) * ufl.dx

    dot_product_force_term = 0.5*dt**2 * ufl.inner(xi[idx], ufl.grad(v))\
        * body_Force(velStar_n, idx, forceDensity) * ufl.dx


    lin_form_idx = f_star[idx]*v*ufl.dx\
        - dt*v*ufl.inner(xi[idx], ufl.grad(f_star[idx]))*ufl.dx\
        + dt*v*body_Force(velStar_n, idx, forceDensity)*ufl.dx\
        + double_dot_product_term\
        + dot_product_force_term
        
    if idx != 0:

        xi_dot_n = ufl.inner(xi[idx], n_f)
        inflow = ufl.min_value(xi_dot_n, 0.0)
    
        # Moving-wall correction
        correction = (
            2.0 * w[idx] * rho_star / c_s**2
            * ufl.inner(xi[idx], u_wall_expr)
        )
    
        f_bc = f_star[opp_idx[idx]] + correction
    
        wall_y = ufl.conditional(ufl.Or(x[1] < 1e-8, x[1] > L_y - 1e-8), 1.0, 0.0)
        lin_form_idx += -dt * v * wall_y * inflow * (f_bc - f_star[idx]) * ufl.ds

        
    f_eq_idx = f_equil(
        idx,
        velocity_n,
        density,
        velSquared)
        
    lin_form_coll = (f_n[idx] - dt/(tau) * (f_n[idx] - f_eq_idx) )*v*ufl.dx

    linear_forms_stream.append(lin_form_idx)
    linear_forms_collision.append(lin_form_coll)
    
if comm.rank == 0:
    print("finished making LB forms\n\n", flush=True)

# Assemble matrices for first step
sysMatStream = []
sysMatColl = []
for idx in range(Q):
    #sysMatStream.append(dune.fem.assemble(bilinFormsStream[idx]))
    if (idx == 0) or (idx == 1) or (idx == 3):
        sysMatStream.append(dune.fem.assemble(bilinFormsStream[idx]))
    elif (idx == 5) or (idx == 2) or (idx == 6):
        sysMatStream.append(dune.fem.assemble([bilinFormsStream[idx], dbcBottom]))
    elif (idx== 4) or (idx == 7) or (idx == 8) :
        sysMatStream.append(dune.fem.assemble([bilinFormsStream[idx], dbcTop]))
        
    sysMatColl.append(dune.fem.assemble(bilinFormsColl[idx]))
 
rhsVecStreaming = []
rhsVecCollision = []

collisionOps = []
streamingOps = []
for idx in range(Q):
    collForm = linear_forms_collision[idx]
    streamForm = linear_forms_stream[idx]
    collisionOps.append( dune.fem.operator.galerkin(collForm - f_trial*v*ufl.dx) )
    streamingOps.append( dune.fem.operator.galerkin(streamForm - f_trial*v*ufl.dx) )
    
    rhsVecCollision.append(V.zero.copy())
    rhsVecStreaming.append(V.zero.copy())

phi_form_op = dune.fem.operator.galerkin(lin_form_AC - f_trial*v*ufl.dx)
mu_form_op = dune.fem.operator.galerkin(lin_form_mu - f_trial*v*ufl.dx)
phiMassFormOp = dune.fem.operator.galerkin((phi_n+1)/2*v*ufl.dx - f_trial*v*ufl.dx)
rhs_AC_fn = V.zero.copy()
rhs_Mu_fn = V.zero.copy()

zeroFn = V.zero.copy()
    
    
    
sysMatCollNumpy = sysMatColl[0].as_numpy 
collSolver = scipy.sparse.linalg.factorized(sysMatCollNumpy)

streamSolvers = []
f_nP1_arrays = []
f_n_arrays = []
f_star_arrays= []
for idx in range(Q):
    sysMatStreamNumpy = sysMatStream[idx].as_numpy
    streamSolvers.append(scipy.sparse.linalg.factorized(sysMatStreamNumpy))
    f_nP1_arrays.append(f_nP1[idx].as_numpy)
    f_n_arrays.append(f_n[idx].as_numpy)
    f_star_arrays.append(f_star[idx].as_numpy)
 
    
def build_solvers():
    x_dof = V.interpolate(
        x[0],
        name="x_dof"
    ).as_numpy.copy()

    y_dof = V.interpolate(
        x[1],
        name="y_dof"
    ).as_numpy.copy()

    N = len(x_dof)

    # -----------------------------------------------------
    # x periodicity only
    # -----------------------------------------------------

    x_periodic = x_dof.copy()

    x_periodic[
        np.abs(x_periodic - L_x) < 1e-10
    ] = 0.0

    # -----------------------------------------------------
    # y is NOT periodic
    # -----------------------------------------------------

    keys = np.column_stack((
        np.round(x_periodic, 10),
        np.round(y_dof, 10)
    ))

    unique_keys, inverse = np.unique(
        keys,
        axis=0,
        return_inverse=True
    )

    nPeriodic = len(unique_keys)

    rows = np.arange(N)
    cols = inverse
    data = np.ones(N)

    P = scipy.sparse.coo_matrix(
        (data, (rows, cols)),
        shape=(N, nPeriodic)
    ).tocsr()
    
    sysMatStream = []
    sysMatColl = []

    for idx in range(Q):

        # ---------------------------------------------
        # Streaming matrix
        # ---------------------------------------------

        if idx in (0, 1, 3):

            A_stream = dune.fem.assemble(
                bilinFormsStream[idx]
            )

        elif idx in (5, 2, 6):

            A_stream = dune.fem.assemble(
                [
                    bilinFormsStream[idx]
                ]
            )

        elif idx in (4, 7, 8):

            A_stream = dune.fem.assemble(
                [
                    bilinFormsStream[idx]
                ]
            )

        # ---------------------------------------------
        # Collision matrix
        # ---------------------------------------------

        A_coll = dune.fem.assemble(
            bilinFormsColl[idx]
        )

        # ---------------------------------------------
        # PERIODIC REDUCTION
        # ---------------------------------------------

        A_stream_periodic = (
            P.T
            @ scipy.sparse.csr_matrix(
                A_stream.as_numpy
            )
            @ P
        ).tocsc()

        A_coll_periodic = (
            P.T
            @ scipy.sparse.csr_matrix(
                A_coll.as_numpy
            )
            @ P
        ).tocsc()

        sysMatStream.append(
            A_stream_periodic
        )

        sysMatColl.append(
            A_coll_periodic
        )

    # =====================================================
    # Factorizations
    # =====================================================

    # Collision matrix is identical for all directions,
    # so one factorization is sufficient.
    collSolver = scipy.sparse.linalg.factorized(
        sysMatColl[0]
    )

    streamSolvers = []

    for idx in range(Q):

        streamSolvers.append(
            scipy.sparse.linalg.factorized(
                sysMatStream[idx]
            )
        )
        
    # print("coll matrix shape:", A_coll_periodic.shape)
    # print("coll solver expected RHS:", A_coll_periodic.shape[0])

        
    return P, collSolver, streamSolvers

P, collSolver, streamSolvers = build_solvers()

bottomDoFs, topDoFs = wall_dofs()
    

#%% Time-stepping 
print(
    f"rank={comm.rank}, "
    f"mass_init={mass_init}, "
    f"mass_n={dune.fem.integrate((phi_n + 1) / 2)}"
)
#print("about to start time-stepping\n\n")
for n in range(numSteps):
    
    #print("n = ", n)

    phi_form_op(zeroFn, rhs_AC_fn)
    mu_form_op(zeroFn, rhs_Mu_fn)
    
    #print("assembled rhs vecs for phi, mu \n\n")

    
    # Do collision
    for idx in range(Q):
        #print("idx = ", idx)
        collisionOps[idx](zeroFn, rhsVecCollision[idx])
    
        # Full DUNE RHS
        b_full = rhsVecCollision[idx].as_numpy
    
        # Reduce RHS to periodic space
        b_periodic = P.T @ b_full
    
        # Solve periodic system
        f_star_periodic = collSolver(b_periodic)
    
        # Expand back to full DUNE space
        f_star_arrays[idx][:] = P @ f_star_periodic
    
    #print("did collision \n\n")
        
    #print("about to start streaming")
    for idx in range(Q):

        streamingOps[idx](
            zeroFn,
            rhsVecStreaming[idx]
        )

        # ----------------------------------------------
        # Full RHS
        # ----------------------------------------------

        b_full = rhsVecStreaming[idx].as_numpy

        # ----------------------------------------------
        # Periodic reduction
        # ----------------------------------------------

        b_periodic = P.T @ b_full

        # ----------------------------------------------
        # Solve
        # ----------------------------------------------

        f_n_periodic = streamSolvers[idx](
            b_periodic
        )

        # ----------------------------------------------
        # Expand solution
        # ----------------------------------------------

        f_n_arrays[idx][:] = (
            P @ f_n_periodic
        )
            
          
    #print("about to solve for phi, mu")
    b_phi_full = rhs_AC_fn.as_numpy

    b_phi_periodic = P.T @ b_phi_full

    phi_periodic = collSolver(
        b_phi_periodic
    )

    phi_nP1.as_numpy[:] = (
        P @ phi_periodic
    )
    
    b_mu_full = rhs_Mu_fn.as_numpy

    b_mu_periodic = P.T @ b_mu_full

    mu_periodic = collSolver(
        b_mu_periodic
    )

    mu_n.as_numpy[:] = (
        P @ mu_periodic
    )
    
    phi_n.assign(phi_nP1)
    
    if n == 0:
        print("step-0 phi change:", np.abs(phi_nP1.as_numpy - phi_n.as_numpy).max())
    
    phi_values = phi_n.as_numpy

    # print(
    #     f"rank={comm.rank}, "
    #     f"phi_min={np.nanmin(phi_values)}, "
    #     f"phi_max={np.nanmax(phi_values)}, "
    #     f"all_finite={np.isfinite(phi_values).all()}"
    #     )
    
    
    mass_n = dune.fem.integrate((phi_n + 1) / 2)
    
    # print(
    # f"rank={comm.rank}, "
    # f"type(mass_n)={type(mass_n)}, "
    # f"type(mass_init)={type(mass_init)}, "
    # f"mass_n={mass_n}, mass_init={mass_init}",
    # flush=True)
    
    mass_diff.assign(float(mass_n - mass_init))
        
    
    if n % 100 == 0:
        
        if comm.rank == 0:
            print("n = ", n, "writing to file", flush=True)
        #print("mass_diff type:", type(mass_diff))
        
        #print("mass_n type:", type(mass_n), "\n\n")
        
        if n > 0:
            theta_avg = 1#computeContactAngle(phi_n, h_min, interfaceThickness, mesh)
            
            if comm.rank == 0:
                print("theta = ", theta_avg, flush=True)
            
            xh = V.interpolate(x[0], name="x")
            yh = V.interpolate(x[1], name="y")
            dof_coords = np.column_stack([xh.as_numpy, yh.as_numpy])  
            left_cl, right_cl = 1,1#trackCL(phi_n, dof_coords, h_min)
            
            if comm.rank == 0:
                print("left_cl = ", left_cl, " right_cl = ", right_cl, flush=True)
        
        vel_expr = getVel(f_n, forceDensity)
        vel3.interpolate(ufl.as_vector([vel_expr[0], vel_expr[1], 0]))
        
        v_array = vel3.as_numpy.reshape(-1, 3)

        vel_mag = np.linalg.norm(v_array, axis=1)
        
        if comm.rank == 0:
            print("Min speed:", vel_mag.min(), flush=True)
            print("Max speed:", vel_mag.max(), flush=True)
            
            print("Max KE:", vel_mag.max()**2, flush=True)
            
        if n > 0:
            if comm.rank == 0:
                log_file.write(f"{n:15d}"
                            f"{right_cl:15.3f}"
                            f"{vel_mag.max():15.8g}"
                            f"{theta_avg:15.2f}\n")
                log_file.flush()

        mesh.writeVTK(os.path.join(outDirName, f"vel_{n:06d}"), pointdata=[vel3])
        
        mesh.writeVTK(os.path.join(outDirName, f"phi_{n:06d}"),
            pointdata=[phi_n])
    
    