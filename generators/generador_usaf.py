import numpy as np

class USAFElement:
    def __init__(self, group, element, mm_per_pixel=0.01, orientation="vertical"):
        """
        Objeto que representa un elemento USAF 1951.

        Parámetros:
        -----------
        group : int
            Grupo USAF (puede ser negativo o positivo)
        element : int (1-6)
            Elemento dentro del grupo
        mm_per_pixel : float
            Escala física del muestreo (mm por píxel)
        orientation : str
            "vertical" o "horizontal"
        """
        self.group = group
        self.element = element
        self.mm_per_pixel = mm_per_pixel
        self.orientation = orientation

        # Frecuencia espacial (lp/mm)
        self.lp_per_mm = 2 ** (group + (element - 1) / 6)

        # Frecuencia en ciclos por píxel
        self.cycles_per_pixel = self.lp_per_mm * mm_per_pixel

        # Periodo en píxeles (1 ciclo = barra negra + blanca)
        self.period_px = 1 / self.cycles_per_pixel if self.cycles_per_pixel > 0 else np.inf

    def set_sampling(self, mm_per_pixel):
        """Actualizar muestreo físico."""
        self.mm_per_pixel = mm_per_pixel
        self.cycles_per_pixel = self.lp_per_mm * mm_per_pixel
        self.period_px = 1 / self.cycles_per_pixel

    def generate(self, shape, duty_cycle=0.5, phase=0.0, binary=True):
        """
        Genera la matriz del elemento USAF con tamaño EXACTO especificado.

        Parámetros:
        -----------
        shape : tuple (Ny, Nx)
            Tamaño de la matriz de salida (en píxeles)
        duty_cycle : float
            Proporción barra blanca/periodo (0.5 = estándar USAF)
        phase : float
            Fase espacial en píxeles (útil para simulaciones coherentes)
        binary : bool
            True -> patrón binario (0/1)
            False -> patrón sinusoidal (útil para MTF)

        Retorna:
        --------
        ndarray (Ny, Nx)
        """
        Ny, Nx = shape

        if self.orientation == "vertical":
            x = np.arange(Nx)
            coord = x
        else:
            y = np.arange(Ny)
            coord = y[:, None]

        # Frecuencia espacial en rad/pixel
        omega = 2 * np.pi * self.cycles_per_pixel

        if binary:
            # Patrón de barras cuadradas (USAF real)
            phase_term = (coord + phase) * self.cycles_per_pixel
            pattern_1d = (phase_term % 1) < duty_cycle
            pattern_1d = pattern_1d.astype(np.float32)
        else:
            # Patrón sinusoidal (útil para análisis MTF)
            pattern_1d = 0.5 * (1 + np.sign(np.cos(omega * (coord + phase))))

        # Expandir a 2D
        if self.orientation == "vertical":
            pattern = np.tile(pattern_1d, (Ny, 1))
        else:
            pattern = np.tile(pattern_1d, (1, Nx))

        return pattern

    def info(self):
        """Devuelve parámetros físicos del elemento."""
        return {
            "group": self.group,
            "element": self.element,
            "lp_per_mm": self.lp_per_mm,
            "cycles_per_pixel": self.cycles_per_pixel,
            "period_px": self.period_px
        }


import matplotlib.pyplot as plt
n = 100
# Crear elemento USAF (ej: grupo 3, elemento 4)
usaf = USAFElement(group=2, element=3, mm_per_pixel=0.06)



# Generar matriz EXACTA 1024x1024
img = usaf.generate(shape=(n,n))

usafsave = (img*255-255).astype(np.uint8)
plt.imsave(f'g{usaf.group}-e{usaf.element}-n{n}.png', usafsave, cmap='gray')

plt.imshow(img, cmap="gray")
plt.title(usaf.info())
plt.axis("off")
plt.show()