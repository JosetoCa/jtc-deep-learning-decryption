import tensorflow as tf
import math
import matplotlib.pyplot as plt
import numpy as np


# ---------- helpers EXACTOS del training ----------
@tf.function
def _seed_to_pair(seed):

    seed = tf.cast(seed, tf.int32)

    GOLDEN = tf.constant(-1640531527, tf.int32)   # ← clave
    MASK32 = tf.constant(-1, tf.int32)

    s0 = tf.bitwise.bitwise_and(seed, MASK32)

    s1 = tf.bitwise.bitwise_xor(s0, GOLDEN)
    s1 = tf.bitwise.bitwise_and(s1, MASK32)

    return tf.stack([s0, s1], axis=0)
@tf.function
def _phase_mask_from_seed(seed, N):
    seed_pair = _seed_to_pair(seed)
    phases = tf.random.stateless_uniform(
        [N, N],
        seed=seed_pair,
        minval=0.0,
        maxval=2.0 * math.pi,
        dtype=tf.float32
    )
    return tf.complex(tf.cos(phases), tf.sin(phases))

@tf.function
def _embed_center_single(small, N):
    small = tf.convert_to_tensor(small, dtype=tf.float32)

    small3 = tf.cond(tf.equal(tf.rank(small), 2),
                     lambda: tf.expand_dims(small, -1),
                     lambda: small)

    shape3 = tf.shape(small3)
    h = shape3[0]
    w = shape3[1]

    def crop():
        return tf.image.resize_with_crop_or_pad(small3, N, N)

    def pad():
        pad_top = tf.math.floordiv(N - h, 2)
        pad_left = tf.math.floordiv(N - w, 2)
        pad_bottom = N - h - pad_top
        pad_right = N - w - pad_left
        paddings = [[pad_top, pad_bottom], [pad_left, pad_right], [0, 0]]
        return tf.pad(small3, paddings)

    cond = tf.logical_or(tf.greater(h, N), tf.greater(w, N))
    out3 = tf.cond(cond, crop, pad)

    return tf.squeeze(out3, axis=-1)

# ---------- FUNCIÓN PRINCIPAL ----------

@tf.function
def generate_jps_for_inference_tf(image,
                                  key_seed,
                                  N,
                                  offset,
                                  N_ven):
    """
    Devuelve JPS listo para la red (float32 en [0,1], shape (N,N,1))
    """

    image = tf.cast(image, tf.float32)

    # normalización MNIST-style
    image = tf.cond(tf.reduce_max(image) > 1.0,
                    lambda: image / 255.0,
                    lambda: image)

    # embed
    obj_amp = _embed_center_single(image, tf.constant(N))

    # seeds EXACTOS del training
    seed_key = tf.cast(key_seed, tf.int32)
    seed_obj = seed_key + 10000

    pm_obj = _phase_mask_from_seed(seed_obj, N)
    pm_key = _phase_mask_from_seed(seed_key, N)

    # campo objeto
    obj_field = tf.cast(obj_amp, tf.complex64) * pm_obj

    # llave cuadrada EXACTA
    key_amp_small = tf.ones([N_ven, N_ven], tf.float32)
    key_amp_full = _embed_center_single(key_amp_small, tf.constant(N))
    key_field = tf.cast(key_amp_full, tf.complex64) * pm_key

    # shifts
    obj_shifted = tf.roll(obj_field, shift=[-offset], axis=[1])
    key_shifted = tf.roll(key_field, shift=[offset], axis=[1])

    joint = obj_shifted + key_shifted

    # FFT pipeline EXACTO
    F = tf.signal.fft2d(tf.signal.ifftshift(joint))
    U = tf.signal.fftshift(F)

    J = tf.abs(U)**2

    # normalización por sample
    J = (J - tf.reduce_min(J)) / (tf.reduce_max(J) - tf.reduce_min(J) + 1e-12)

    # cuantización 8 bits (MUY IMPORTANTE)
    J_u8 = tf.cast(tf.round(J * 255.0), tf.uint8)

    # volver a float como verá la red
    J_float = tf.cast(J_u8, tf.float32) / 255.0

    # añadir canal
    J_float = tf.expand_dims(J_float, -1)

    return J_float
import tensorflow as tf

@tf.function
def combine_two_mnist(img1, img2):

    img1 = tf.cast(img1, tf.float32)
    img2 = tf.cast(img2, tf.float32)

    # normalización MNIST
    img1 = tf.cond(tf.reduce_max(img1) > 1.0,
                   lambda: img1 / 255.0,
                   lambda: img1)

    img2 = tf.cond(tf.reduce_max(img2) > 1.0,
                   lambda: img2 / 255.0,
                   lambda: img2)

    # ✔️ SIEMPRE añadir canal (esto es seguro)
    img1 = tf.expand_dims(img1, -1)
    img2 = tf.expand_dims(img2, -1)

    # ✔️ fijar shape estática (MUY importante en graph)
    img1.set_shape([28, 28, 1])
    img2.set_shape([28, 28, 1])

    # resize
    img1_small = tf.image.resize(img1, [14, 14], method='area')
    img2_small = tf.image.resize(img2, [14, 14], method='area')

    # padding vertical
    img1_pad = tf.pad(img1_small, [[7,7],[0,0],[0,0]])
    img2_pad = tf.pad(img2_small, [[7,7],[0,0],[0,0]])

    combined = tf.concat([img1_pad, img2_pad], axis=1)

    return tf.squeeze(combined, axis=-1)

if __name__ == "__main__":
    keys  = np.load(r"C:\Proyectos\Prueba-red\Red_JTC_general\otra_arquitectura\key_seeds.npy")
    key = 123456
    if key not in keys:
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
        for i in range(1,10):
            img = combine_two_mnist(x_train[-i],x_train[-i-1])
            JPS = generate_jps_for_inference_tf(combine_two_mnist(x_train[-i],x_train[-i-1]), key, 224, 40,20 ).numpy().squeeze()
            plt.imsave(f'C:\Proyectos\Prueba-red\Red_JTC_general\otra_arquitectura\jpstwo{i}.png',JPS, cmap='gray')
            plt.imsave(f'C:\Proyectos\Prueba-red\Red_JTC_general\otra_arquitectura\plaintwo{i}.png',img, cmap='gray')
    else:
        print('la idea es evaluar en llaves que no ha visto la red...cambie la llave.')




