import numpy as np
import matplotlib.pyplot as plt

dataPath = "/home/zcandels/bfem-dune/tests/dropSpreading2D/tau0.01/"

dropData30 = np.loadtxt(dataPath+"/theta30.0/simulation_log.txt", skiprows=1)
dropData60 = np.loadtxt(dataPath+"/theta60.0/simulation_log.txt", skiprows=1)
dropData90 = np.loadtxt(dataPath+"/theta90.0/simulation_log.txt", skiprows=1)
dropData120 = np.loadtxt(dataPath+"/theta120.0/simulation_log.txt", skiprows=1)
dropData150 = np.loadtxt(dataPath+"/theta150.0/simulation_log.txt", skiprows=1)

kineticEngy30 = dropData30[:, 2]
kineticEngy60 = dropData60[:len(kineticEngy30), 2]
kineticEngy90 = dropData90[:len(kineticEngy30), 2]
kineticEngy120 = dropData120[:len(kineticEngy30), 2]
kineticEngy150 = dropData150[:len(kineticEngy30), 2]



plt.rcParams['text.usetex'] = True
plt.figure()
plt.semilogy(kineticEngy30, label=r"$\theta_E = 30^{\circ}$")
plt.semilogy(kineticEngy60, label=r"$\theta_E = 60^{\circ}$")
plt.semilogy(kineticEngy90, label=r"$\theta_E = 90^{\circ}$")
plt.semilogy(kineticEngy120, label=r"$\theta_E = 120^{\circ}$")
plt.semilogy(kineticEngy150, label=r"$\theta_E = 150^{\circ}$")
plt.xlabel(r"$t^*$", size=15)
plt.ylabel(r"$KE_{\mathrm{max}}$", size=15)
plt.legend()
