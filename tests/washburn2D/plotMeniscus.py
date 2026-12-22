import numpy as np
import matplotlib.pyplot as plt


data = np.loadtxt("/home/zcandels/bfem-dune/tests/washburn2D/testGeom/simulation_log.txt", skiprows=1)

time, meniscusPos = data[:, 1], data[:, 2]

plt.figure()
plt.plot(time, meniscusPos)

