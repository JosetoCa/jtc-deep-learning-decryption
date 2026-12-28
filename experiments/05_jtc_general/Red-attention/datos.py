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
import math
# Para los cálculos y grabado de datos
import numpy as np
import tensorflow as tf
from tqdm import tqdm
# Opcional: ver dónde coloca ops (muy verboso si True)
tf.debugging.set_log_device_placement(False)

# Evitar que TF reserve toda la RAM de la GPU
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)

# ---------- parámetros ----------
N = 500                   # tamaño del JPS 
offset = 100              # separación (pixeles)
N_ven = 80              # sigma de la gaussiana para key_amp
rng = np.random.default_rng() # Para cambiar la semilla cada vez
out_dir = "data_jps_llaveunica" # Carpeta con datos
train_tfrecord_prefix = "train_jps" # Para identificar los roles de los datos encriptados
test_tfrecord_prefix  = "test_jps"
shards = 1                # número de shards para train/test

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


@tf.function
def compute_jps_tf(img, seed_obj, seed_key, N=160, offset=40, N_ven=100):
    """
    img: array-like 2D (28x28) float32 [0..1] o tf.Tensor
    seed_obj, seed_key: enteros para reproducibilidad
    Devuelve JPS float32 shape (N,N) valores en [0,1]
    """
    # asegurar tensor
    img_tf = tf.convert_to_tensor(img, dtype=tf.float32)
    # objeto embebido y máscara de fase (compleja)
    obj_amp = embed_center_tf((N, N), img_tf)                  # float32
    pm_obj = random_phase_mask_tf(seed_obj, N)                 # complex64
    pm_key = random_phase_mask_tf(seed_key, N)                 # complex64

    obj_field = tf.cast(obj_amp, tf.complex64) * pm_obj        # complex64

    # llave con amplitud gaussiana (aquí usas ones como antes)
    key_amp = tf.ones((N_ven, N_ven), dtype=tf.float32)
    key_amp = embed_center_tf((N, N), key_amp)                 # float32
    key_field = tf.cast(key_amp, tf.complex64) * pm_key        # complex64

    # shift (roll)
    obj_shifted = tf.roll(obj_field, shift=[0, -offset], axis=[0, 1])
    key_shifted = tf.roll(key_field, shift=[0, offset], axis=[0, 1])
    joint_field = obj_shifted + key_shifted                    # complex64

    # FFT 2D con shifts
   # FFT 2D con shifts (reemplazar la línea única que tenías)
    iffted = tf.signal.ifftshift(joint_field, axes=(0, 1))
    F = tf.signal.fft2d(iffted)
    U = tf.signal.fftshift(F, axes=(0, 1))
    J = tf.abs(U) ** 2                                         # float32 (magnitud^2)
    J = tf.cast(J, tf.float32)

    # normalizar
    mn = tf.reduce_min(J)
    mx = tf.reduce_max(J)
    Jnorm = (J - mn) / (mx - mn + 1e-12)
    return Jnorm

def save_global_keys(out_dir, num_keys=100, master_seed=123456):
    """Guarda key_seeds.npy y meta.json en out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    rng_local = np.random.default_rng(int(master_seed))
    key_seeds = rng_local.integers(0, 2**31-1, size=int(num_keys), dtype=np.int64)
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

            # calculamos en TF (GPU) usando seeds reproducibles
            seed_obj = int(key_seeds[key_id]) + 10000
            seed_key = int(key_seeds[key_id])
            jps_tf = compute_jps_tf(img_f, seed_obj, seed_key, N=int(N), offset=int(offset), N_ven=int(N_ven))
            # trae a CPU como numpy (esto sincroniza, pero el trabajo pesado quedó en la GPU)
            jps_np = jps_tf.numpy()
            jps_u8 = (np.clip(jps_np, 0.0, 1.0) * 255.0).round().astype(np.uint8)

            mnist_u8 = (np.clip(img_f, 0.0, 1.0) * 255.0).round().astype(np.uint8)

            features = {
                'key_id' : _int64_feature(key_id),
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
    meta = dict(N=int(N), offset=int(offset), N_ven=int(N_ven))
    np.save(os.path.join(out_dir, "metadata.npy"), meta)
    ### PARA AGREGAR LOS NUEVOS OBJETOS PARA EL DATA SET.
    ### A LA FECHA DEL 8 DE FEBRE SE HACE UN GRAN CAMBIO EN
    ### EL DATA_SET DE ENTRENAMIENTO Y VALIDACIÓN. ES 
    ### NECESARIO DOCUMENTAR, PERO AHORA SE DIVIDE EN 4
    ### CONJUNTOS CADA UNO CON 15000, TOTAL 60000
    ### LOS CONJUNTOS SON VARIADOS, PARA NO COLAPSAR SSD
    ### DADO QUE EL CONJUNTO ES MÁS VARIADO, SE USARÁN 
    ### SOLO 75 LLAVES
    ### 3012300 IMÁGENES DE ENTRENAMIENTO.
    
    train_emojis = np.load(r"/mnt/e/JoseCamacho/Red_llave_única 100x100/data/Blocks/emojis_block.npy")
    val_emojis = np.load(r"/mnt/e/JoseCamacho/Red_llave_única 100x100/data/Blocks/emojis_val_1200.npy")
    


    train_omniglot = np.load(r"/mnt/e/JoseCamacho/Red_llave_única 100x100/data/Blocks/omniglot_block.npy")
    val_omniglot = np.load(r"/mnt/e/JoseCamacho/Red_llave_única 100x100/data/Blocks/omniglot_val_1200.npy")


    
    x_train = np.concatenate(( train_omniglot, train_emojis), axis  = 0)
    x_test =  np.concatenate(( val_omniglot, val_emojis), axis  = 0)
    print(x_train.shape)
    print(x_test.shape)


    # guarda las N keys globales (misma para train y test)
    save_global_keys(out_dir, num_keys=1, master_seed=20260219)
    key_seeds_path = os.path.join(out_dir, "key_seeds.npy")

    # escribe train con prefijo explícito
    print("Escribiendo train...")
    write_dataset_with_global_keys(x_train, out_dir, key_seeds_path, N=N, shards=shards, use_png=False, prefix=train_tfrecord_prefix)

    # escribe test con prefijo distinto
    print("Escribiendo test...")
    write_dataset_with_global_keys(x_test, out_dir, key_seeds_path, N=N, shards=max(1, shards//4), use_png=False, prefix=test_tfrecord_prefix)

    print("Terminado. key_seeds en:", key_seeds_path)