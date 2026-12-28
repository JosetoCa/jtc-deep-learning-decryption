# train_resnet_gpu.py
import os
from pathlib import Path
import glob
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models
from datos import compute_jps_batch, _phase_mask_from_seed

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
VIRTUAL_STEPS_PER_EPOCH = 2500
VIS_SAMPLES = 6
epochs = 80
AUTOTUNE = tf.data.AUTOTUNE


def make_on_the_fly_dataset(x_data, key_seeds, N=224, offset=60, N_ven=80, batch_size=32, shuffle=True):
    num_images = x_data.shape[0]
    num_keys = len(key_seeds)
    
    img_indices = np.repeat(np.arange(num_images), num_keys).astype(np.int32)
    key_indices = np.tile(np.arange(num_keys), num_images).astype(np.int32)
    
    # --- CORRECCIÓN CRÍTICA: Global Shuffle ---
    if shuffle:
        # Permuta uniformemente todas las combinaciones en la memoria RAM
        perm = np.random.permutation(len(img_indices))
        img_indices = img_indices[perm]
        key_indices = key_indices[perm]
        
    all_seeds_key = key_seeds[key_indices].astype(np.int32)
    all_seeds_obj = (all_seeds_key + 10000).astype(np.int32) 
    
    x_data_tf = tf.constant(x_data, dtype=tf.float32) / 255.0
    if len(x_data_tf.shape) == 4:
        x_data_tf = tf.squeeze(x_data_tf, axis=-1)
        
    ds = tf.data.Dataset.from_tensor_slices((img_indices, all_seeds_obj, all_seeds_key))
    
    # ds.shuffle() eliminado, la mezcla global ya hizo el trabajo perfectamente
    
    ds = ds.batch(batch_size, drop_remainder=False)
    
    def process_batch(indices, s_obj, s_key):
        imgs = tf.gather(x_data_tf, indices)
        
        jps = compute_jps_batch(
            imgs, s_obj, s_key, 
            tf.constant(N, dtype=tf.int32), 
            tf.constant(offset, dtype=tf.int32), 
            tf.constant(N_ven, dtype=tf.int32)
        )
        
        jps = tf.expand_dims(jps, axis=-1)
        target = tf.expand_dims(imgs, axis=-1)
        return jps, target

    ds = ds.map(process_batch, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    
    return ds
def save_experiment_data(key_seeds, dataset, N=224, num_samples=8):
    os.makedirs("experiment_data", exist_ok=True)
    
    # 1. Guardar semillas
    np.save("experiment_data/key_seeds.npy", key_seeds)
    
    # 2. Guardar las fases complejas completas de las llaves (resolución original complex64)
    print("Generando y guardando matrices de fase complejas de las llaves...")
    keys_complex = []
    for s in key_seeds:
        # Reutilizamos tu generador determinista
        pm = _phase_mask_from_seed(tf.constant(s, dtype=tf.int32), tf.constant(N, dtype=tf.int32))
        keys_complex.append(pm.numpy())
    np.save("experiment_data/llaves_fase_compleja.npy", np.stack(keys_complex))
    
    # 3. Guardar muestras JPS en alta precisión (float32) y sus objetivos
    print(f"Guardando {num_samples} muestras JPS generadas on-the-fly...")
    jps_list, target_list = [], []
    
    # Tomamos batches hasta completar las muestras pedidas
    for jps_batch, target_batch in dataset.unbatch().batch(1):
        jps_list.append(jps_batch.numpy()[0])
        target_list.append(target_batch.numpy()[0])
        if len(jps_list) >= num_samples:
            break
            
    np.savez_compressed("experiment_data/muestras_float32.npz", 
                        jps=np.array(jps_list), 
                        targets=np.array(target_list))
    print(f"¡Datos extra guardados con éxito en la carpeta 'experiment_data'!")
# ---------------- Model (same architecture, built inside strategy) ----------------
def build_resunet_7_14_28(input_shape=(224,224,1), base_filters=32, k_l2=1e-4):

    from tensorflow.keras import layers, models, regularizers

    bn_eps = 1e-3
    kreg = regularizers.l2(k_l2)

    def residual_block(x, filters, stride=1, use_projection=False):
        shortcut = x
        in_ch = int(x.shape[-1])

        if use_projection or stride != 1 or in_ch != filters:
            shortcut = layers.Conv2D(filters,1,strides=stride,padding='same',
                                     use_bias=False,kernel_initializer='he_normal',
                                     kernel_regularizer=kreg)(shortcut)
            shortcut = layers.BatchNormalization(epsilon=bn_eps)(shortcut)

        x = layers.Conv2D(filters,3,strides=stride,padding='same',
                          use_bias=False,kernel_initializer='he_normal',
                          kernel_regularizer=kreg)(x)
        x = layers.BatchNormalization(epsilon=bn_eps)(x)
        x = layers.Activation('relu')(x)

        x = layers.Conv2D(filters,3,padding='same',
                          use_bias=False,kernel_initializer='he_normal',
                          kernel_regularizer=kreg)(x)
        x = layers.BatchNormalization(epsilon=bn_eps)(x)

        x = layers.Add()([x,shortcut])
        x = layers.Activation('relu')(x)

        return x


    def up_block(x, skip, filters):

        x = layers.UpSampling2D(2, interpolation='bilinear')(x)

        x = layers.Conv2D(filters,3,padding='same',
                        use_bias=False,kernel_initializer='he_normal',
                        kernel_regularizer=kreg)(x)
        x = layers.BatchNormalization(epsilon=bn_eps)(x)
        x = layers.LeakyReLU(alpha=0.1)(x)

        # ----- regularización fuerte de la skip -----
        skip = layers.Conv2D(filters,1,padding='same',
                            use_bias=False,
                            kernel_initializer='he_normal',
                            kernel_regularizer=regularizers.l2(5e-4))(skip)
        skip = layers.BatchNormalization(epsilon=bn_eps)(skip)
        skip = layers.LeakyReLU(alpha=0.1)(skip)
        skip = layers.SpatialDropout2D(0.15)(skip)
        # --------------------------------------------

        x = layers.Concatenate()([x, skip])

        x = residual_block(x, filters, use_projection=True)

        return x
    
    inp = layers.Input(shape=input_shape)
    x_noise = layers.GaussianNoise(0.02)(inp)

    # ---------------- STEM ----------------
    x = layers.Conv2D(base_filters,7,strides=2,padding='same',
                      use_bias=False,kernel_initializer='he_normal',
                      kernel_regularizer=kreg)(x_noise)
    x = layers.BatchNormalization(epsilon=bn_eps)(x)
    x = layers.Activation('relu')(x)

    # ---------------- ENCODER ----------------
    # 112
    e1 = residual_block(x, base_filters)
    e1b = residual_block(e1, base_filters*2, stride=2, use_projection=True)
    e1b = residual_block(e1b, base_filters*2)
    e1b = residual_block(e1b, base_filters*2, stride=2, use_projection=True)
    e1b = residual_block(e1b, base_filters*2)
    


    # 56
    e2 = residual_block(e1, base_filters*2, stride=2, use_projection=True)
    e2 = residual_block(e2, base_filters*2)
    e2b = residual_block(e2, base_filters*2, stride=2, use_projection=True)
    e2b = residual_block(e2b, base_filters*2)
    e2b = residual_block(e2b, base_filters*2, stride=2, use_projection=True)
    e2b = residual_block(e2b, base_filters*2)

    # 28  ← skip importante
    e3 = residual_block(e2, base_filters*4, stride=2, use_projection=True)
    e3 = residual_block(e3, base_filters*4)

    # 14  ← skip importante
    e4 = residual_block(e3, base_filters*8, stride=2, use_projection=True)
    e4 = residual_block(e4, base_filters*8)

    # 7   ← bottleneck
    e5 = residual_block(e4, base_filters*8, stride=2, use_projection=True)
    e5 = residual_block(e5, base_filters*8)

    # ---------------- BOTTLENECK ----------------
    b = residual_block(e5, base_filters*8)
    b = layers.SpatialDropout2D(0.3)(b) 
    b = residual_block(b, base_filters*8)
    b = layers.SpatialDropout2D(0.3)(b)

    # ---------------- DECODER ----------------
    # 7 → 14
    d4 = up_block(b, e2b, base_filters*8)

    # 14 → 28
    d3 = up_block(d4, e1b, base_filters*4)

    # ---------------- REFINEMENT HEAD ----------------
    x = layers.Conv2D(base_filters*2,3,padding='same',
                      use_bias=False,kernel_initializer='he_normal',
                      kernel_regularizer=kreg)(d3)
    x = layers.BatchNormalization(epsilon=bn_eps)(x)
    x = layers.Activation('relu')(x)

    x = layers.Conv2D(base_filters,3,padding='same',
                      use_bias=False,kernel_initializer='he_normal',
                      kernel_regularizer=kreg)(x)
    x = layers.BatchNormalization(epsilon=bn_eps)(x)
    x = layers.Activation('relu')(x)

    out = layers.Conv2D(1,3,padding='same',
                        kernel_initializer='he_normal')(x)

    out = layers.Activation('sigmoid', dtype='float32')(out)

    return models.Model(inp, out)
def pearson_corr(y_true, y_pred, eps=1e-8):

    y_true_f = tf.reshape(y_true, [tf.shape(y_true)[0], -1])
    y_pred_f = tf.reshape(y_pred, [tf.shape(y_pred)[0], -1])

    mean_t = tf.reduce_mean(y_true_f, axis=1, keepdims=True)
    mean_p = tf.reduce_mean(y_pred_f, axis=1, keepdims=True)

    yt = y_true_f - mean_t
    yp = y_pred_f - mean_p

    num = tf.reduce_sum(yt * yp, axis=1)
    den = tf.sqrt(
        tf.reduce_sum(tf.square(yt), axis=1) *
        tf.reduce_sum(tf.square(yp), axis=1)
    ) + eps

    corr = num / den

    return tf.reduce_mean(corr)
def mae_ssim_corr_loss(y_true, y_pred):

    mae = tf.reduce_mean(tf.abs(y_true - y_pred))

    ssim = tf.image.ssim(y_true, y_pred, max_val=1.0)
    ssim_loss = 1.0 - tf.reduce_mean(ssim)

    corr = pearson_corr(y_true, y_pred)
    corr_loss = 1.0 - corr

    return mae + 0.4 * ssim_loss + 0.3 * corr_loss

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

if __name__ == "__main__":
    # Cargar MNIST base
    (x_train_full, _), (x_test_full, _) = tf.keras.datasets.mnist.load_data()
    # Mismo recorte que usaste en datos.py
    x_train = x_train_full[:3000]
    x_test  = x_test_full[:3000]
    
    # Generar semillas maestras de las llaves
    num_keys = 100
    rng_local = np.random.default_rng(20260405) # Misma semilla maestra
    key_seeds = rng_local.integers(0, 2**31-1, size=num_keys, dtype=np.int32)
    
    print("Creando flujos de datos on-the-fly...")
    # Crear datasets
    ds_train = make_on_the_fly_dataset(x_train, key_seeds, batch_size=BATCH_SIZE, shuffle=True)
    ds_test = make_on_the_fly_dataset(x_test, key_seeds, batch_size=BATCH_SIZE, shuffle=True)
    
    # Guardar las llaves generadas y las 8 (o más) muestras en alta resolución
    save_experiment_data(key_seeds, ds_train, num_samples=8)
    
    # Repetir el dataset de entrenamiento infinitamente (como hacías con el TFRecord)
    ds_train_repeated = ds_train.repeat()

    with strategy.scope():
        model = build_resunet_7_14_28((224, 224, 1))
        model.summary()

    

        model.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4, clipnorm=1.0),
                  loss= mae_ssim_corr_loss,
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
    for x_batch, y_batch in ds_train.take(1):
        print(x_batch.shape, x_batch.dtype)
        print(y_batch.shape, y_batch.dtype)
    print(f"--- INICIANDO ENTRENAMIENTO ROBUSTO ---")
    print(f"Total datos disponibles: ~3,000,000")
    print(f"Pasos por reporte (época virtual): {VIRTUAL_STEPS_PER_EPOCH}")
    print(f"Esto permite ver progreso cada ~15 min sin detener el flujo de datos.")


    history = model.fit(
        ds_train_repeated, # <-- CRÍTICO: Usar el dataset con .repeat()
        epochs=epochs, 
        steps_per_epoch=VIRTUAL_STEPS_PER_EPOCH, 
        validation_data=ds_test.take(100), # <-- CRÍTICO: Limitar la validación a 100 batches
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