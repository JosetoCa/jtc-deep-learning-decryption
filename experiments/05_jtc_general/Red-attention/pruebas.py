import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from numpy.fft import fft2, ifft2, fftshift, ifftshift
from PIL import Image
# 1. Cargar MNIST (ya preparado por Keras)
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()


# Para simular la encriptación con el JTC debemos definir 2 funciones
# dos máscaras de fase, una que multiplica el objeto, otro que se pone
# en el espectro de Fourier.
import numpy as np
import tensorflow as tf
import math
import os


def embed_center_tf(container_shape, small):
    """
    Inserta `small` (np.ndarray o tf.Tensor) centrado en un tensor de ceros de shape container_shape.
    Acepta `small` 2D (H,W) o 3D (H,W,C). Devuelve (H,W) si input fue 2D, o (H,W,C) si input fue 3D.
    Totalmente en TF, usable dentro de @tf.function.
    """
    small = tf.convert_to_tensor(small, dtype=tf.float32)
    H = tf.cast(container_shape[0], tf.int32)
    W = tf.cast(container_shape[1], tf.int32)

    # Asegurar rango: si small es 2D lo hacemos 3D con canal unico para poder usar tf.image ops
    rank = tf.rank(small)
    small3 = tf.cond(tf.equal(rank, 2),
                     lambda: tf.expand_dims(small, -1),
                     lambda: small)

    shape3 = tf.shape(small3)
    h = shape3[0]; w = shape3[1]

    # si small es mayor que container -> crop central, sino -> pad centrado
    cond = tf.logical_or(tf.greater(h, H), tf.greater(w, W))

    def crop():
        return tf.image.resize_with_crop_or_pad(small3, H, W)

    def pad():
        pad_top = tf.math.floordiv(H - h, 2)
        pad_left = tf.math.floordiv(W - w, 2)
        pad_bottom = H - h - pad_top
        pad_right = W - w - pad_left
        paddings = [[pad_top, pad_bottom], [pad_left, pad_right], [0, 0]]
        return tf.pad(small3, paddings, "CONSTANT")

    out3 = tf.cond(cond, crop, pad)

    # devolver 2D si el input era 2D
    out = tf.cond(tf.equal(rank, 2),
                  lambda: tf.squeeze(out3, axis=-1),
                  lambda: out3)
    return out
def stateless_seed_from_int(seed: int):
    s0 = int(seed) & 0xFFFFFFFF
    s1 = (s0 ^ 0x9e3779b9) & 0xFFFFFFFF
    return [s0, s1]

def generate_pm_key_tf(seed_key: int, N: int):
    """
    Devuelve la máscara de fase pm_key (tf.complex64, shape (N,N))
    idéntica a la usada en compute_jps_tf cuando se pasa seed_key.
    """
    s0, s1 = stateless_seed_from_int(seed_key)
    phases = tf.random.stateless_uniform([N, N],
                                        seed=[s0, s1],
                                        minval=0.0,
                                        maxval=2.0 * math.pi,
                                        dtype=tf.float32)
    pm_key = tf.complex(tf.cos(phases), tf.sin(phases))  # complex64
    return pm_key

def shift_field(field, dx=0, dy=0):
    """Traslada un campo en el espacio real usando desplazamiento entero (wrap-around)."""
    return np.roll(np.roll(field, dy, axis=0), dx, axis=1)


# ----------------------- parámetros -----------------------
N = 160                    # tamaño matriz
offset = 40                # desplazamiento horizontal (en píxeles) entre objeto y llave
seed = 123456                 # semilla reproducible
N_ven = 20


path = r"C:\Proyectos\Prueba-red\Red_JTC_general\Red-attention\MNIST0.png"

# crear objeto y llave
im = Image.open(path).convert("L")  # grayscale
arr = tf.convert_to_tensor(im, dtype=tf.float32)
arr = arr/tf.reduce_max(arr)
obj_amp = embed_center_tf((N,N), arr)

# plt.imsave("C:\Proyectos\Prueba-red\MNIST0.png", x_train[0]/np.max(x_train[0]), cmap="gray") 
# obj_amp = embed_center((N,N), x_train[0])
pm_obj = generate_pm_key_tf(seed+10000, N)
pm_key = generate_pm_key_tf(seed, N)

# campo del objeto y de la llave (amplitud * fase aleatoria)

obj_field = tf.cast(obj_amp, tf.complex64) * pm_obj        # complex64

key_amp = tf.ones((N_ven, N_ven), dtype=tf.float32)
key_amp = embed_center_tf((N, N), key_amp)                 # float32
key_field = tf.cast(key_amp, tf.complex64) * pm_key  




# desplazar objeto a la izquierda y llave a la derecha (simula posiciones separadas en el plano de entrada)
obj_shifted = shift_field(obj_field, dx=-offset)
key_shifted = shift_field(key_field, dx=offset)

# campo conjunto de entrada (suma)
joint_field = obj_shifted + key_shifted

# ----------------------- encriptación (Joint Power Spectrum) -----------------------
U = tf.signal.fftshift(tf.signal.fft2d(tf.signal.ifftshift(joint_field, axes=(0, 1))), axes=(0, 1))
J = tf.abs(U) ** 2                                         # float32 (magnitud^2)

mn = tf.reduce_min(J)
mx = tf.reduce_max(J)
Jnorm = (J - mn) / (mx - mn + 1e-12)
JPS = tf.cast(Jnorm * 255, tf.uint8)

# ----------------------- intento de desencriptado simple -----------------------
# # calculamos la FT de la llave por separado (la posición de la llave debe coincidir con la usada en la encriptación)
# K = tf.signal.fftshift(tf.signal.fft2d(tf.signal.ifftshift(key_shifted)))
# JPS_ = np.array(JPS)
# K_ = np.array(K)
# # multiplicamos el JPS por la conjugada de la FT de la llave y aplicamos IFT
# # Esta operación intenta extraer el término cruzado A B* que contiene la información del objeto.
# G = tf.cast(J, tf.complex64) * tf.math.conj(K) 
# recon_complex = fftshift(ifft2(ifftshift(G)))
# recon = np.abs(recon_complex)

# # normalizar para visualización
# recon = recon / (recon.max() + 1e-12)

# INTENSIDAD TRANSFORMADA OBJETO

Fo = tf.signal.fftshift(
        tf.signal.fft2d(tf.signal.ifftshift(obj_shifted))
)

Fk = tf.signal.fftshift(
        tf.signal.fft2d(tf.signal.ifftshift(key_shifted))
)

F = tf.abs(Fo)**2
H = tf.abs(Fk)**2

# eliminar autocorrelaciones
cross = tf.cast(J - F - H, tf.complex64)
G = cross * tf.math.conj(Fk)

# reconstrucción
des_field = tf.signal.fftshift(
    tf.signal.ifft2d(
        tf.signal.ifftshift(G)
    )
)

recon = tf.abs(des_field)**2
plt.imsave(r"C:\Proyectos\Prueba-red\Red_JTC_general\Red-attention\reconMNIST0.png", tf.cast(((recon - tf.reduce_min(recon)) / (tf.reduce_max(recon) - tf.reduce_min(recon) + 1e-12))*255,tf.uint8), cmap = 'gray')

# ----------------------- visualización -----------------------
fig, axes = plt.subplots(2, 3, figsize=(12, 8))
ax = axes.ravel()

ax[0].imshow(np.abs(joint_field)**2, cmap='gray')
ax[0].set_title('Objeto (amplitud)')
ax[0].axis('off')

ax[1].imshow(np.angle(pm_obj), cmap='twilight')
ax[1].set_title('Fase aleatoria (obj)')
ax[1].axis('off')

ax[2].imshow(np.angle(pm_key), cmap='twilight')
ax[2].set_title('Fase aleatoria (key)')
ax[2].axis('off')

ax[3].imshow(JPS, cmap='inferno')
ax[3].set_title('Joint Power Spectrum')
ax[3].axis('off')

ax[4].imshow(JPS, cmap='gray')
ax[4].set_title('JPS (intensidad)')
ax[4].axis('off')

ax[5].imshow(recon, cmap='gray')
ax[5].set_title('Reconstrucción tentativa (abs)')
ax[5].axis('off')
plt.show()

plt.imsave(r"C:\Proyectos\Prueba-red\Red_JTC_general\Red-attention\inputMNIST0.png", JPS/tf.reduce_max(JPS), cmap="gray") 


fig = plt.figure(figsize=(10,5))
plt.subplots_adjust(wspace=0.3) 
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1])

ax = [fig.add_subplot(gs[0, i]) for i in range(2)]
fig.suptitle('JPS Simulado', fontsize=15)

ax[0].imshow(np.abs(joint_field)**2, cmap='gray')
ax[0].set_title(f"Intensidad Plano Objeto")
ax[0].axis('on')
ax[0].set_xlabel('pix')
ax[0].set_ylabel('pix')
ax[1].imshow(JPS, cmap='gray')
ax[1].set_title(f"JPS")
ax[1].axis('on')
ax[1].set_xlabel('pix')
ax[1].set_ylabel('pix')

plt.show()