import os
import json
import math
# Para los cálculos y grabado de datos
import numpy as np
import tensorflow as tf
from tqdm import tqdm
import matplotlib.pyplot as plt
N = 224                   # tamaño del JPS 
offset = 60              # separación (pixeles)
N_ven = 80              # sigma de la gaussiana para key_amp
rng = np.random.default_rng() # Para cambiar la semilla cada vez
out_dir = "data_jps_gemeral" # Carpeta con datos
train_tfrecord_prefix = "train_jps" # Para identificar los roles de los datos encriptados
test_tfrecord_prefix  = "test_jps"
shards = 50                # número de shards para train/test

os.makedirs(out_dir, exist_ok=True)

# ---------- utilidades ----------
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



def random_phase_mask_tf(seed, N):
    """
    Devuelve máscara de fase compleja shape (N,N) como tf.complex64.
    seed: entero reproducible
    """
    # stateless para reproducibilidad con seed entero (necesita 2 ints)
    s0 = int(seed) & 0xFFFFFFFF
    s1 = (s0 ^ 0x9e3779b9) & 0xFFFFFFFF  # mezcla simple para la 2ª semilla
    phases = tf.random.stateless_uniform([N, N],
                                        seed=[s0, s1],
                                        minval=0.0,
                                        maxval=2.0 * math.pi,
                                        dtype=tf.float32)
    # e^{i * phase}
    complex_phase = tf.complex(tf.cos(phases), tf.sin(phases))  # evita crear i*phase y exp
    return complex_phase  # complex64


# ---------- helpers batched y deterministas ----------
# Convierte una semilla entera a la pareja (s0,s1) para stateless RNG (int32)
@tf.function
def _seed_to_pair(seed):
    s0 = tf.bitwise.bitwise_and(tf.cast(seed, tf.int32), tf.constant(0xFFFFFFFF, tf.int32))
    s1 = tf.bitwise.bitwise_and(tf.bitwise.bitwise_xor(s0, tf.constant(0x9e3779b9, tf.int32)),
                                tf.constant(0xFFFFFFFF, tf.int32))
    return tf.stack([s0, s1], axis=0)  # shape (2,)

# Genera máscara de fase COMPLEJA (N,N) a partir de una semilla (int scalar).
@tf.function
def _phase_mask_from_seed(seed, N):
    seed_pair = _seed_to_pair(seed)
    phases = tf.random.stateless_uniform([N, N], seed=seed_pair, minval=0.0, maxval=2.0 * math.pi, dtype=tf.float32)
    return tf.complex(tf.cos(phases), tf.sin(phases))  # complex64

# Inserta una imagen 2D (h,w) centrada en un contenedor (N,N) -> devuelve (N,N) float32.
# Funciona dentro de tf.function (no usa python control flow).
@tf.function
def _embed_center_single(small, N):
    small = tf.convert_to_tensor(small, dtype=tf.float32)
    # garantizar 3D (H,W,1)
    small3 = tf.cond(tf.equal(tf.rank(small), 2),
                     lambda: tf.expand_dims(small, -1),
                     lambda: small)
    shape3 = tf.shape(small3)
    h = shape3[0]; w = shape3[1]
    cond = tf.logical_or(tf.greater(h, N), tf.greater(w, N))

    def crop():
        return tf.image.resize_with_crop_or_pad(small3, N, N)

    def pad():
        pad_top = tf.math.floordiv(N - h, 2)
        pad_left = tf.math.floordiv(N - w, 2)
        pad_bottom = N - h - pad_top
        pad_right = N - w - pad_left
        paddings = [[pad_top, pad_bottom], [pad_left, pad_right], [0, 0]]
        return tf.pad(small3, paddings, "CONSTANT")

    out3 = tf.cond(cond, crop, pad)
    out2 = tf.squeeze(out3, axis=-1)
    return out2  # float32 (N,N)

# Versión batcheada: recibe images shape (B, h, w) -> devuelve (B, N, N) float32
@tf.function
def _embed_center_batch(images, N):
    # images: (B, h, w), dtype float32
    images = tf.convert_to_tensor(images, dtype=tf.float32)
    # map_fn es apropiado dentro de tf.function y evita retracing cuando la función está definida aquí
    return tf.map_fn(lambda img: _embed_center_single(img, N), images, dtype=tf.float32)

# ---------- función batcheada principal ----------
# input_signature evita retracing por tipos/shapes. Fija expected shapes: batch variable, MNIST 28x28.
@tf.function(input_signature=[
    tf.TensorSpec([None, 28, 28], tf.float32),   # images batch
    tf.TensorSpec([None], tf.int32),            # seed_obj per sample
    tf.TensorSpec([None], tf.int32),            # seed_key per sample
    tf.TensorSpec((), tf.int32),                # N (JPS size)
    tf.TensorSpec((), tf.int32),                # offset
    tf.TensorSpec((), tf.int32),                # N_ven
])
def compute_jps_batch(images, seeds_obj, seeds_key, N, offset, N_ven):
    """
    images: (B,28,28) float32 in [0..1]
    seeds_obj, seeds_key: (B,) int32
    N, offset, N_ven: scalars int32
    Returns: (B, N, N) float32 normalized [0..1]
    """
    B = tf.shape(images)[0]

    # 1) Embebe objetos al centro (batcheado)
    obj_amp = _embed_center_batch(images, N)            # (B, N, N), float32

    # 2) Máscaras de fase por sample (map para seeds distintos)
    pm_obj = tf.map_fn(lambda s: _phase_mask_from_seed(s, N), seeds_obj, dtype=tf.complex64)  # (B,N,N)
    pm_key = tf.map_fn(lambda s: _phase_mask_from_seed(s, N), seeds_key, dtype=tf.complex64)  # (B,N,N)

    # 3) Campos complejos
    obj_field = tf.cast(obj_amp, tf.complex64) * pm_obj   # (B,N,N) complex64

    # 4) llave con amplitud gaussiana centrada (igual para todo el batch)
    key_amp_small = 2e-4*tf.ones([N_ven, N_ven], tf.float32)
    key_amp_full = _embed_center_single(key_amp_small, N)   # (N,N)
    key_field = tf.cast(key_amp_full, tf.complex64) * pm_key  # broadcast pm_key (B,N,N) * (N,N) -> (B,N,N)

    # 5) shift (roll) - vectorizado
    obj_shifted = tf.roll(obj_field, shift=[0, -offset], axis=[1, 2])  # roll over H/W dims for each sample
    key_shifted = tf.roll(key_field, shift=[0, offset], axis=[1, 2])

    joint_field = obj_shifted + key_shifted  # (B,N,N) complex64

    # 6) IFFT shift + FFT2D + shift  (usar tf.signal batcheado)
    # tf.signal.ifftshift/fft2d/fftshift aceptan rank>=2 tensors and operate on innermost dims.
    iffted = tf.signal.ifftshift(joint_field, axes=(1, 2))
    F = tf.signal.fft2d(iffted)                # (B,N,N) complex64
    U = tf.signal.fftshift(F, axes=(1, 2))
    J = tf.abs(U) ** 2                          # (B,N,N) float32 (complex->magnitude squared)
    J = tf.cast(J, tf.float32)

    # Vamos a aplicar un proceso de filtrado y no linealidad a los datos encriptados
    iffted_obj = tf.signal.ifftshift(obj_shifted, axes=(1, 2))
    F_obj = tf.signal.fft2d(iffted_obj)
    U_obj = tf.signal.fftshift(F_obj, axes=(1, 2))
    J_obj = tf.abs(U_obj) ** 2
    J_obj = tf.cast(J_obj, tf.float32)

    iffted_key = tf.signal.ifftshift(key_shifted, axes=(1, 2))
    F_key = tf.signal.fft2d(iffted_key)
    U_key = tf.signal.fftshift(F_key, axes=(1, 2))
    J_key = tf.abs(U_key) ** 2
    J_key = tf.cast(J_key, tf.float32)

    J = (J-J_key-J_obj)/(J_key+1e-8)


    # 7) normalizar por sample (min/max por sample)
    mn = tf.reduce_min(J, axis=[1, 2], keepdims=True)  # (B,1,1)
    mx = tf.reduce_max(J, axis=[1, 2], keepdims=True)
    Jnorm = (J - mn) / (mx - mn + 1e-12)  # (B,N,N)

    return Jnorm  # float32 in [0..1]



# ---------- cargar MNIST ----------
(x_train, y_train), _ = tf.keras.datasets.mnist.load_data()
x_train = x_train.astype(np.float32) / 255.0

# ---------- tomar 3 imágenes ----------
imgs = x_train[:3]        # (3,28,28)
labels = y_train[:3]

img_batch = tf.convert_to_tensor(imgs, dtype=tf.float32)

# ---------- seeds ----------
seed_obj = tf.constant([1234, 1235, 1236], dtype=tf.int32)
seed_key = tf.constant([5678, 5679, 5680], dtype=tf.int32)

# ---------- calcular JPS ----------
J = compute_jps_batch(
    img_batch,
    seed_obj,
    seed_key,
    tf.constant(N, tf.int32),
    tf.constant(offset, tf.int32),
    tf.constant(N_ven, tf.int32)
)

J = J.numpy()   # (3, N, N)

# opcional: pasar a uint8 para visualizar
J_vis = (J * 255).astype(np.uint8)

# ---------- visualizar ----------
plt.figure(figsize=(12,6))

for i in range(3):
    # MNIST original
    plt.subplot(2, 3, i+1)
    plt.title(f"MNIST ({labels[i]})")
    plt.imshow(imgs[i], cmap='gray')
    plt.axis('off')

    # JPS
    plt.subplot(2, 3, i+4)
    plt.title(f"JPS {i}")
    
    # OPCIÓN 1 (normal)
    plt.imshow(J_vis[i], cmap='gray')
    
    # OPCIÓN 2 (mejor para ver estructura)
    # plt.imshow(np.log1p(J[i]), cmap='inferno')

    plt.axis('off')

plt.tight_layout()
plt.show()