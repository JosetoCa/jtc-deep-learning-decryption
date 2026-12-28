"""
Precomputa 100 JPS's para cada imagen MNIST y guarda como TFRecord(s) usando
distintas 100 llaves de encriptación distintas.
Genera key_seeds.npy (semillas para reproducir las llaves), metadata.npy 
y escribe train/test TFRecords.
"""
# ---------- librería ----------
# Para el manejo de los archivos
import os
import json
# Para los cálculos y grabado de datos
import numpy as np
import tensorflow as tf
from numpy.fft import fft2, fftshift, ifftshift
from tqdm import tqdm

# ---------- parámetros ----------
N = 160                   # tamaño del JPS 
offset = 40               # separación (pixeles)
sigma = 10.0              # sigma de la gaussiana para key_amp
rng = np.random.default_rng() # Para cambiar la semilla cada vez
out_dir = "data_jps_jtcgeneral" # Carpeta con datos
train_tfrecord_prefix = "train_jps" # Para identificar los roles de los datos encriptados
test_tfrecord_prefix  = "test_jps"
shards = 50                # número de shards para train/test

os.makedirs(out_dir, exist_ok=True)

# ---------- utilidades ----------
def embed_center(container_shape, small):
    """
    Embedes a square window-matrix in the center of a plane-matrix of zeros

    Parameters
    ----------
    container_shape : tuple.
        shape of the biggest matrix.
    small : npdarray NxN
        Square window-matrix.

    Returns
    -------
    out : npdarray container_shape
        Window-matrix embedded in Plane-matrix.
    """
    H, W = container_shape
    h, w = small.shape
    r0 = (H - h) // 2
    c0 = (W - w) // 2
    out = np.zeros((H, W), dtype=small.dtype)
    r1 = max(r0, 0); c1 = max(c0, 0)
    r2 = min(r0 + h, H); c2 = min(c0 + w, W)
    sr0 = r1 - r0; sc0 = c1 - c0
    sr1 = sr0 + (r2 - r1); sc1 = sc0 + (c2 - c1)
    out[r1:r2, c1:c2] = small[sr0:sr1, sc0:sc1]
    return out

def random_phase_mask(seed, N):
    """
    Generates a random phase mask with uniform distibution.

    Parameters
    ----------
    N : int
        Size of the matrix.
    seed : integer
        Random seed for reproducibility.   
 
    Returns
    -------
     : complex ndarray NxN
        random phase mask with uniform distibution.
    """
    rng = np.random.default_rng(int(seed))
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(N, N)).astype(np.float32)
    return np.exp(1j * phases)  # máscara compleja con amplitud 1

def shift_field(field, dx=0, dy=0):
    """
    Shifts the entries of a matrix dx and dy by pixels on the horizontal and vertical axis respectively.

    Parameters
    ----------
    field : ndarray NxN
        Matrix to shift.
    dx : integer
        pixel shifted in x-axis.
    dy : integer
        pixel shifted in y-axis.

    Returns
    -------
    : dtype = field
        Shifted matrix.
    """
    return np.roll(np.roll(field, dy, axis=0), dx, axis=1)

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
    key_amp_small = tf.ones([N_ven, N_ven], tf.float32)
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

    # 7) normalizar por sample (min/max por sample)
    mn = tf.reduce_min(J, axis=[1, 2], keepdims=True)  # (B,1,1)
    mx = tf.reduce_max(J, axis=[1, 2], keepdims=True)
    Jnorm = (J - mn) / (mx - mn + 1e-12)  # (B,N,N)

    return Jnorm  # float32 in [0..1]

def save_global_keys(out_dir, num_keys=100, master_seed=123456):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(int(master_seed))
    key_seeds = rng.integers(0, 2**31-1, size=int(num_keys), dtype=np.int64)
    np.save(os.path.join(out_dir, "key_seeds.npy"), key_seeds)
    meta = {"num_keys": int(num_keys), "master_seed": int(master_seed)}
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f)
    print("Saved:", os.path.join(out_dir, "key_seeds.npy"), "and meta.json")

# ---------- helpers TFRecord ----------
def _bytes_feature(value):
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))

def _int64_feature(value):
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[int(value)]))

def write_dataset_with_global_keys(mnist_images, out_dir, key_seeds_path,
                                   N=160, shards=256, use_png=False, prefix="data"):
    """
    Ahora escribe archivos con nombre: {prefix}_{shard_idx:04d}.tfrecord
    mnist_images: numpy array shape (num_images,28,28)
    key_seeds_path: path a key_seeds.npy
    prefix: string
    """
    os.makedirs(out_dir, exist_ok=True)
    key_seeds = np.load(key_seeds_path)
    num_keys = len(key_seeds)
    num_images = int(mnist_images.shape[0])
    total_samples = num_images * num_keys

    counts = [ total_samples // shards + (1 if i < total_samples % shards else 0)
               for i in range(shards) ]

    sample_idx = 0
    for shard_idx, cnt in enumerate(counts):
        if cnt == 0:
            continue
        tfname = os.path.join(out_dir, f"{prefix}_{shard_idx:04d}.tfrecord")
        writer = tf.io.TFRecordWriter(tfname)
        for _ in tqdm(range(cnt), desc=f"{prefix} shard {shard_idx:04d}"):
            img_idx = sample_idx // num_keys
            key_id = sample_idx % num_keys

            img = mnist_images[img_idx]
            if img.dtype != np.float32:
                img_f = img.astype(np.float32) / 255.0
            else:
                img_f = np.clip(img, 0.0, 1.0)
            if img_f.ndim == 3 and img_f.shape[-1] == 1:
                img_f = img_f.squeeze(-1)

            seed_obj = key_seeds[key_id] + 100000
            seed_key = key_seeds[key_id]

            img_tensor = tf.convert_to_tensor(img_f, dtype=tf.float32)
            jps_batch = compute_jps_batch(tf.expand_dims(img_tensor, 0),
                                        tf.constant([seed_obj], dtype=tf.int32),
                                        tf.constant([seed_key], dtype=tf.int32),
                                        tf.constant(N, dtype=tf.int32),
                                        tf.constant(offset, dtype=tf.int32),
                                        tf.constant(N_ven, dtype=tf.int32))
            jps_np = jps_batch[0].numpy()   # solo un sync por sample, pero ya sin retracing

            jps_u8 = (np.clip(jps, 0.0, 1.0) * 255.0).round().astype(np.uint8)
            mnist_u8 = (np.clip(img_f, 0.0, 1.0) * 255.0).round().astype(np.uint8)

            features = {
                'img_idx': _int64_feature(img_idx),
                'key_id' : _int64_feature(key_id),
                'N'      : _int64_feature(N),
            }

            if use_png:
                jps_tf = tf.convert_to_tensor(jps_u8, dtype=tf.uint8)
                if jps_tf.ndim == 2:
                    jps_tf = tf.expand_dims(jps_tf, -1)
                png_bytes = tf.io.encode_png(jps_tf).numpy()
                features['jps_png'] = _bytes_feature(png_bytes)
            else:
                features['jps_raw'] = _bytes_feature(jps_u8.tobytes())

            features['mnist_raw'] = _bytes_feature(mnist_u8.tobytes())

            ex = tf.train.Example(features=tf.train.Features(feature=features))
            writer.write(ex.SerializeToString())

            sample_idx += 1
        writer.close()
        print("Wrote shard:", tfname)
    print("Done. total samples:", sample_idx)
# ---------- main ----------
# Para ejecutar como archivo directamente, no como módulo.
if __name__ == "__main__":
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    meta = dict(N=int(N), offset=int(offset), sigma=float(sigma))
    np.save(os.path.join(out_dir, "metadata.npy"), meta)
    x_train = x_train[:len(x_train)//2] # A la mitad son 25000
    x_test = x_test[:len(x_test)//2] # A la mitad son 5000

    # guarda las N keys globales (misma para train y test)
    save_global_keys(out_dir, num_keys=100, master_seed=20251123)
    key_seeds_path = os.path.join(out_dir, "key_seeds.npy")

    # escribe train con prefijo explícito
    print("Escribiendo train...")
    write_dataset_with_global_keys(x_train, out_dir, key_seeds_path, N=N, shards=shards, use_png=False, prefix=train_tfrecord_prefix)

    # escribe test con prefijo distinto
    print("Escribiendo test...")
    write_dataset_with_global_keys(x_test, out_dir, key_seeds_path, N=N, shards=max(1, shards//4), use_png=False, prefix=test_tfrecord_prefix)

    print("Terminado. key_seeds en:", key_seeds_path)