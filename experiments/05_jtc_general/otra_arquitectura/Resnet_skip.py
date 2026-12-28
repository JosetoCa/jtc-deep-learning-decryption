# train_resnet_gpu.py
import os
from pathlib import Path
import glob
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models

# ---------------- GPU / strategy setup ----------------
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass

# Choose strategy: Mirrored if multiple GPUs, else OneDevice on GPU:0 if available
if gpus and len(gpus) > 1:
    strategy = tf.distribute.MirroredStrategy()
    device_str = "/GPU:0"
elif gpus and len(gpus) == 1:
    strategy = tf.distribute.OneDeviceStrategy(device="/GPU:0")
    device_str = "/GPU:0"
else:
    strategy = tf.distribute.OneDeviceStrategy(device="/CPU:0")
    device_str = "/CPU:0"

print("Using strategy:", type(strategy).__name__, "device_str:", device_str)

# Mixed precision (can speed up on RTX 4090). If you want strict float32, set 'float32'
from tensorflow.keras import mixed_precision
mixed_precision.set_global_policy('mixed_float16')  # change to 'float32' if you don't want FP16

# ---------------- Parameters ----------------
BATCH_SIZE = 32
VIRTUAL_STEPS_PER_EPOCH = 2000
VIS_SAMPLES = 6
epochs = 50
tfrecord_train_pattern = "data_jps_gemeral/train_jps_*.tfrecord"
tfrecord_test_pattern  = "data_jps_gemeral/test_jps_*.tfrecord"
AUTOTUNE = tf.data.AUTOTUNE

# ---------------- Dataset utils ----------------
def parse_tfrecord_optimized(example_proto):
    features = {
        'mnist_raw': tf.io.FixedLenFeature([], tf.string),
        'jps_raw': tf.io.FixedLenFeature([], tf.string, default_value=''),
    }
    parsed = tf.io.parse_single_example(example_proto, features)

    jps = tf.io.decode_raw(parsed['jps_raw'], out_type=tf.uint8)
    jps = tf.reshape(jps, (224, 224, 1))
    jps = tf.cast(jps, tf.float32) / 255.0

    mnist = tf.io.decode_raw(parsed['mnist_raw'], out_type=tf.uint8)
    mnist = tf.reshape(mnist, (28, 28, 1))
    mnist = tf.cast(mnist, tf.float32) / 255.0

    return jps, mnist

# --- sustituir make_dataset por esta versión segura ---
def make_dataset(tfrecord_pattern, batch_size=128, shuffle=True, repeat=True):
    files = tf.data.Dataset.list_files(tfrecord_pattern, shuffle=shuffle)

    def reader(f):
        return tf.data.TFRecordDataset(f, buffer_size=32*1024*1024)

    ds = files.interleave(reader, cycle_length=AUTOTUNE, num_parallel_calls=AUTOTUNE)

    if shuffle:
        ds = ds.shuffle(5000)

    ds = ds.map(parse_tfrecord_optimized, num_parallel_calls=AUTOTUNE)

    if repeat:
        ds = ds.repeat()

    ds = ds.batch(batch_size, drop_remainder=False)
    # IMPORTANT: do NOT use prefetch_to_device here (may break serialization).
    ds = ds.prefetch(AUTOTUNE)
    return ds


# ---------------- Model (same architecture, built inside strategy) ----------------
from tensorflow.keras import layers, models, regularizers

def residual_block(x, filters, stride=1, use_projection=False, bn_eps=1e-3, name=None):
    """
    Bloque residual básico (2x 3x3). Si use_projection True o cambia canales/stride,
    hace proyección 1x1 en shortcut. Soporta stride > 1 para downsampling.
    """
    shortcut = x
    in_ch = int(x.shape[-1])

    if use_projection or stride != 1 or in_ch != filters:
        shortcut = layers.Conv2D(filters, 1, strides=stride, padding='same',
                                 use_bias=False, kernel_initializer='he_normal')(shortcut)
        shortcut = layers.BatchNormalization(epsilon=bn_eps)(shortcut)

    x = layers.Conv2D(filters, 3, strides=stride, padding='same', use_bias=False,
                      kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization(epsilon=bn_eps)(x)
    x = layers.Activation('relu')(x)

    x = layers.Conv2D(filters, 3, strides=1, padding='same', use_bias=False,
                      kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization(epsilon=bn_eps)(x)

    x = layers.Add()([x, shortcut])
    x = layers.Activation('relu')(x)
    return x


def build_robust_model_with_conv_skips(input_shape=(224,224,1), output_size=28,
                                       base_filters=32, k_l2=1e-6):
    """
    Arquitectura con conexiones convolucionales (skip convs) entre encoder y decoder.
    El objetivo: input 224x224 -> encoder (e1:112, e2:56, e3:28) -> bottleneck 28x28 ->
    fusion mediante 3 conexiones (cada una downsamplea a 28x28) -> 3 bloques residuales de fusión ->
    salida 28x28.
    """
    inp = layers.Input(shape=input_shape)
    bn_eps = 1e-3
    kreg = regularizers.l2(k_l2)

    # ---------------- Stem ----------------
    # 224 -> 112
    x = layers.Conv2D(base_filters, 7, strides=2, padding='same', use_bias=False,
                      kernel_initializer='he_normal', kernel_regularizer=kreg)(inp)
    x = layers.BatchNormalization(epsilon=bn_eps)(x)
    x = layers.Activation('relu')(x)
    # x: 112x112

    # ---------------- Encoder ----------------
    # e1: 112x112
    e1 = residual_block(x, base_filters, stride=1, use_projection=False, bn_eps=bn_eps)
    # e2: 56x56
    e2 = residual_block(e1, base_filters*2, stride=2, use_projection=True, bn_eps=bn_eps)
    e2 = residual_block(e2, base_filters*2, stride=1, use_projection=False, bn_eps=bn_eps)
    # e3: 28x28
    e3 = residual_block(e2, base_filters*4, stride=2, use_projection=True, bn_eps=bn_eps)
    e3 = residual_block(e3, base_filters*4, stride=1, use_projection=False, bn_eps=bn_eps)

    # ---------------- Bottleneck ----------------
    # Mantiene 28x28
    b = layers.Conv2D(base_filters*8, 3, padding='same', use_bias=False,
                      kernel_initializer='he_normal', kernel_regularizer=kreg)(e3)
    b = layers.BatchNormalization(epsilon=bn_eps)(b)
    b = layers.Activation('relu')(b)
    # b: 28x28, channels base_filters*8

    # ---------------- Create conv-skip connections:
    # Downsample encoder maps to 28x28 using residual_block with proper stride
    # e1 is 112 -> need stride 4 to get 28
    e1_ds = residual_block(e1, base_filters, stride=4, use_projection=True, bn_eps=bn_eps)   # now 28x28
    # e2 is 56 -> need stride 2
    e2_ds = residual_block(e2, base_filters*2, stride=2, use_projection=True, bn_eps=bn_eps) # now 28x28
    # e3 is already 28
    e3_ds = residual_block(e3, base_filters*4, stride=1, use_projection=False, bn_eps=bn_eps) # 28x28

    # Optionally project channels so concatenation isn't too imbalanced
    # Project to same channel count (choose mid_channels)
    mid_ch = base_filters*4
    proj_b = layers.Conv2D(mid_ch, 1, padding='same', use_bias=False,
                           kernel_initializer='he_normal', kernel_regularizer=kreg)(b)
    proj_b = layers.BatchNormalization(epsilon=bn_eps)(proj_b)
    proj_b = layers.Activation('relu')(proj_b)

    proj_e1 = layers.Conv2D(mid_ch, 1, padding='same', use_bias=False,
                            kernel_initializer='he_normal', kernel_regularizer=kreg)(e1_ds)
    proj_e1 = layers.BatchNormalization(epsilon=bn_eps)(proj_e1)
    proj_e1 = layers.Activation('relu')(proj_e1)

    proj_e2 = layers.Conv2D(mid_ch, 1, padding='same', use_bias=False,
                            kernel_initializer='he_normal', kernel_regularizer=kreg)(e2_ds)
    proj_e2 = layers.BatchNormalization(epsilon=bn_eps)(proj_e2)
    proj_e2 = layers.Activation('relu')(proj_e2)

    proj_e3 = layers.Conv2D(mid_ch, 1, padding='same', use_bias=False,
                            kernel_initializer='he_normal', kernel_regularizer=kreg)(e3_ds)
    proj_e3 = layers.BatchNormalization(epsilon=bn_eps)(proj_e3)
    proj_e3 = layers.Activation('relu')(proj_e3)

    # ---------------- Fusion (concatenate + conv to mix)
    fusion = layers.Concatenate(axis=-1)([proj_b, proj_e1, proj_e2, proj_e3])  # (28,28, mid_ch*4)
    fusion = layers.Conv2D(mid_ch, 3, padding='same', use_bias=False,
                           kernel_initializer='he_normal', kernel_regularizer=kreg)(fusion)
    fusion = layers.BatchNormalization(epsilon=bn_eps)(fusion)
    fusion = layers.Activation('relu')(fusion)

    # ---------------- 3 residual fusion blocks (operan en 28x28) ---------------
    fusion = residual_block(fusion, mid_ch, stride=1, use_projection=False, bn_eps=bn_eps)
    fusion = residual_block(fusion, mid_ch, stride=1, use_projection=False, bn_eps=bn_eps)
    fusion = residual_block(fusion, mid_ch, stride=1, use_projection=False, bn_eps=bn_eps)

    # ---------------- Decoder / output head (mantener 28x28) ----------------
    # Aqui decidimos no upsample (la salida pedida es 28x28). Podemos hacer algún refinement conv.
    x = layers.Conv2D(base_filters*2, 3, padding='same', use_bias=False,
                      kernel_initializer='he_normal', kernel_regularizer=kreg)(fusion)
    x = layers.BatchNormalization(epsilon=bn_eps)(x)
    x = layers.Activation('relu')(x)

    x = layers.Conv2D(base_filters, 3, padding='same', use_bias=False,
                      kernel_initializer='he_normal', kernel_regularizer=kreg)(x)
    x = layers.BatchNormalization(epsilon=bn_eps)(x)
    x = layers.Activation('relu')(x)

    out = layers.Conv2D(1, 3, padding='same', kernel_initializer='he_normal')(x)
    out = layers.Activation('sigmoid', dtype='float32', name='output_sigmoid')(out)  # output (28,28,1)

    return models.Model(inputs=inp, outputs=out)
def mae_ssim_loss(y_true, y_pred):

    # MAE pixel a pixel
    mae = tf.reduce_mean(tf.abs(y_true - y_pred))

    # SSIM devuelve [-1 , 1]
    ssim = tf.image.ssim(y_true, y_pred, max_val=1.0)

    # queremos minimizar → usamos 1 - SSIM
    ssim_loss = 1.0 - tf.reduce_mean(ssim)

    # combinación (puedes ajustar el peso)
    return mae + 0.5 * ssim_loss

# ---------------- Visualization util (unchanged) ----------------
def visualize_predictions(jps_batch, target_batch, pred_batch, n=6, save_path=None):
    n = min(n, jps_batch.shape[0])
    plt.figure(figsize=(12, 4*n))
    for i in range(n):
        jps = jps_batch[i, ..., 0]
        tar = target_batch[i, ..., 0]
        pred = pred_batch[i, ..., 0]

        ax = plt.subplot(n, 3, 3*i + 1)
        ax.imshow(jps, cmap='gray')
        ax.set_title("JPS")
        ax.axis('off')

        ax = plt.subplot(n, 3, 3*i + 2)
        ax.imshow(tar, cmap='gray', vmin=0, vmax=1)
        ax.set_title("Target (MNIST)")
        ax.axis('off')

        ax = plt.subplot(n, 3, 3*i + 3)
        ax.imshow(pred, cmap='gray', vmin=0, vmax=1)
        ax.set_title("Predicción")
        ax.axis('off')

    plt.tight_layout()
    if save_path:
        save_dir = os.path.dirname(save_path)
        if save_dir and not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
        plt.close()


# ---------------- MAIN ----------------
if __name__ == "__main__":
    ds_train = make_dataset(tfrecord_train_pattern, batch_size=BATCH_SIZE, repeat=True)
    ds_test  = make_dataset(tfrecord_test_pattern, batch_size=BATCH_SIZE, repeat=False).take(100)


    with strategy.scope():
        model = build_robust_model_with_conv_skips((224, 224, 1))
        model.summary()

    

        model.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4, clipnorm=1.0),
                  loss= mae_ssim_loss,
                  metrics=['mae'])
    # -------------------------------------------------------------------

    # Callbacks
    os.makedirs("checkpoints", exist_ok=True)
    callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "checkpoints/best.weights.h5",
        monitor='val_loss',
        save_best_only=True,
        save_weights_only=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(patience=5, factor=0.5, verbose=1, min_lr = 1e-6),
    tf.keras.callbacks.CSVLogger("training_log.csv")
    ]
    print(f"--- INICIANDO ENTRENAMIENTO ROBUSTO ---")
    print(f"Total datos disponibles: ~3,000,000")
    print(f"Pasos por reporte (época virtual): {VIRTUAL_STEPS_PER_EPOCH}")
    print(f"Esto permite ver progreso cada ~15 min sin detener el flujo de datos.")

    history = model.fit(
        ds_train,
        epochs=epochs, 
        steps_per_epoch=VIRTUAL_STEPS_PER_EPOCH, 
        validation_data=ds_test,
        callbacks=callbacks,
        verbose=1 
    )
    model.save_weights("final.weights.h5")
    model.save("final_model_saved.keras")
    # Visualize predictions on small test batch
    for x_batch, y_batch in ds_test.take(1):
        x_np = x_batch.numpy()
        y_np = y_batch.numpy()
        preds = model.predict(x_np)
        preds = preds.astype(np.float32)
        visualize_predictions(x_np, y_np, preds, n=VIS_SAMPLES, save_path="predicciones.png")
        break
    hist = history.history  # dict: 'loss','val_loss', 'mean_absolute_error', 'val_mean_absolute_error', ...

    # 1) Grafica Loss (train / val)
    plt.figure(figsize=(8,5))
    plt.plot(hist.get('loss', []), label='train loss')
    if 'val_loss' in hist:
        plt.plot(hist['val_loss'], label='val loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Loss durante entrenamiento')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('training_loss.png')
    plt.close()

    metric_keys = [k for k in hist.keys() if k not in ('loss', 'val_loss')]
    # obtener nombres base (sin 'val_' si aplica)
    base_metrics = sorted(set(k[4:] if k.startswith('val_') else k for k in metric_keys))

    for m in base_metrics:
        train_k = m
        val_k = 'val_' + m
        if train_k in hist:
            plt.figure(figsize=(8,5))
            plt.plot(hist[train_k], label=f'train {m}')
            if val_k in hist:
                plt.plot(hist[val_k], label=f'val {m}')
            plt.xlabel('Epoch')
            plt.ylabel(m)
            plt.title(f'{m} durante entrenamiento')
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            fname = f"training_{m}.png".replace('/', '_')
            plt.savefig(fname)
            plt.close()

    # 3) Guardar history completo en NPZ para análisis posterior
    np.savez('training_history.npz', **{k: np.array(v) for k, v in hist.items()})

    print("Guardado: training_loss.png, training_<metric>.png, training_log.csv, training_history.npz")
