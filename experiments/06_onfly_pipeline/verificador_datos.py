import numpy as np
import matplotlib.pyplot as plt

omniglot = np.load(r"C:\Proyectos\Prueba-red\data\emojis_block.npy")

plt.imshow(omniglot[0], cmap = 'gray')
plt.colorbar()
plt.show()