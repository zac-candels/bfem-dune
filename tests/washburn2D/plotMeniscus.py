import numpy as np
import matplotlib.pyplot as plt


data = np.loadtxt("/home/zcandels/bfem-dune/tests/washburn2D/capillaryImbibition_cyzMod/simulation_log.txt", skiprows=1)

time, meniscusPos = data[:, 0], data[:, 1]

plt.figure()
plt.plot(time, meniscusPos)

