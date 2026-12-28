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
BATCH_SIZE = 128
VIRTUAL_STEPS_PER_EPOCH = 2000
VIS_SAMPLES = 6
epochs = 50
tfrecord_train_pattern = "data_jps_llaveunica_160/train_jps_*.tfrecord"
tfrecord_test_pattern  = "data_jps_llaveunica_160/test_jps_*.tfrecord"
AUTOTUNE = tf.data.AUTOTUNE

# ---------------- Dataset utils ----------------
def parse_tfrecord_optimized(example_proto):
    features = {
        'mnist_raw': tf.io.FixedLenFeature([], tf.string),
        'jps_raw': tf.io.FixedLenFeature([], tf.string, default_value=''),
    }
    parsed = tf.io.parse_single_example(example_proto, features)

    jps = tf.io.decode_raw(parsed['jps_raw'], out_type=tf.uint8)
    jps = tf.reshape(jps, (160, 160, 1))
    jps = tf.cast(jps, tf.float32) / 255.0

    mnist = tf.io.decode_raw(parsed['mnist_raw'], out_type=tf.uint8)
    mnist = tf.reshape(mnist, (28, 28, 1))
    mnist = tf.cast(mnist, tf.float32) / 255.0

    return jps, mnist

# --- sustituir make_dataset por esta versión segura ---
def make_dataset(tfrecord_pattern, batch_size=128, shuffle=True, repeat=True):
    files = tf.data.Dataset.list_files(tfrecord_pattern, shuffle=shuffle)

    def reader(f):
        return tf.data.TFRecordDataset(f, buffer_size=16*1024*1024)

    ds = files.interleave(reader, cycle_length=AUTOTUNE, num_parallel_calls=AUTOTUNE)

    if shuffle:
        ds = ds.shuffle(10000)

    ds = ds.map(parse_tfrecord_optimized, num_parallel_calls=AUTOTUNE)

    if repeat:
        ds = ds.repeat()

    ds = ds.batch(batch_size, drop_remainder=False)
    # IMPORTANT: do NOT use prefetch_to_device here (may break serialization).
    ds = ds.prefetch(AUTOTUNE)
    return ds


# ---------------- Model (same architecture, built inside strategy) ----------------
def residual_block(x, filters, stride=1):
    shortcut = x
    if stride > 1 or int(x.shape[-1]) != filters:
        shortcut = layers.Conv2D(filters, 1, strides=stride, padding='same', use_bias=False)(x)
        shortcut = layers.BatchNormalization()(shortcut)

    x = layers.Conv2D(filters, 3, strides=stride, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    x = layers.Conv2D(filters, 3, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)

    x = layers.Add()([x, shortcut])
    x = layers.Activation('relu')(x)
    return x

def build_robust_model(input_shape):
    inp = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, 7, strides=2, padding='same', use_bias=False)(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    x = residual_block(x, 32)
    x = residual_block(x, 64, stride=2)
    x = residual_block(x, 64)
    x = residual_block(x, 128, stride=2)
    x = residual_block(x, 128)
    x = residual_block(x, 256, stride=2)

    x = layers.Flatten()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Dense(7 * 7 * 256, activation='relu')(x)
    x = layers.Reshape((7, 7, 256))(x)

    x = layers.Conv2DTranspose(128, 3, strides=2, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    x = layers.Conv2DTranspose(64, 3, strides=2, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    out = layers.Conv2D(1, 3, padding='same')(x)
    # Force final output to float32 to avoid numeric issues when using mixed_precision
    out = layers.Activation('sigmoid', dtype='float32', name='output_sigmoid')(out)

    return models.Model(inputs=inp, outputs=out)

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
        model = build_robust_model((160, 160, 1))
        model.summary()

        # Preferible: AdamW con weight decay (decoupled weight decay)
        try:
            # TF>=2.9 typically exposes AdamW
            optimizer = tf.keras.optimizers.AdamW(
                learning_rate=1e-3,
                weight_decay=1e-4,
                clipnorm=1.0
            )
        except Exception:
            # Fallback a tensorflow_addons (instala tensorflow_addons si hace falta)
            try:
                import tensorflow_addons as tfa
                optimizer = tfa.optimizers.AdamW(
                    learning_rate=1e-3,
                    weight_decay=1e-4,
                    clipnorm=1.0
                )
            except Exception:
                # Si no hay AdamW disponible, usa Adam con clipnorm como último recurso
                optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0)

        model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=['mae']
        )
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
        tf.keras.callbacks.ReduceLROnPlateau(patience=5, factor=0.5, verbose=1, min_lr=1e-6),
        tf.keras.callbacks.CSVLogger("training_log.csv")
    ]

    print("--- INICIANDO ENTRENAMIENTO (GPU si disponible) ---")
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
        visualize_predictions(x_np, y_np, preds, n=VIS_SAMPLES, save_path="predicciones.png")
        break

    hist = history.history
    np.savez('training_history.npz', **{k: np.array(v) for k, v in hist.items()})
    print("Guardado: training_loss.png, training_<metric>.png, training_log.csv, training_history.npz")
