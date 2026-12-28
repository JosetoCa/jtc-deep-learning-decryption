# jtc-deep-learning-decryption

Estudio experimental con **Deep Learning (TensorFlow / Keras)** para la recuperación de imágenes encriptadas mediante un **Correlador Óptico de Transformada Conjunta (JTC)** a partir de espectros de potencia conjunta (**JPS**), evaluando progresivamente distintos regímenes de encriptación, arquitecturas convolucionales (ResNet, ResNet con *skip connections*, U-Net y bloques de atención) y funciones de pérdida combinadas (MAE, SSIM y correlación).

---

## Progresión experimental (`experiments/`)

| Módulo | Régimen estudiado | Scripts principales |
|---|---|---|
| [`experiments/01_objeto_unico/`](experiments/01_objeto_unico/) | **Objeto único:** múltiples llaves de fase para un objeto fijo | `datos.py`, `Lectura_datos.py`, `network.py`, `inference.py`, `recompute_jps.py`, `pruebas.py` |
| [`experiments/02_llave_compartida/`](experiments/02_llave_compartida/) | **Llave compartida:** múltiples objetos bajo una llave común | `datos.py`, `Lectura_datos.py`, `Network.py`, `inference.py`, `grafica.py`, `pruebas.py` |
| [`experiments/03_llave_unica_160/`](experiments/03_llave_unica_160/) | **Llave única (resolución 160):** entrenamiento ResNet e inferencia | `Resnet.py`, `inference.py`, `pruebas.py`, `verificador.py` |
| [`experiments/04_llave_unica_500/`](experiments/04_llave_unica_500/) | **Llave única (resolución 500):** escalamiento espacial | `Resnet.py`, `inference.py`, `pruebas.py`, `verificador.py` |
| [`experiments/05_jtc_general/`](experiments/05_jtc_general/) | **Generalización JTC:** comparación de arquitecturas (`Resnet.py`, `Resnet_skip.py`, `Unet.py`, `Red-attention/`, `otra_arquitectura/` y variantes de pérdida `mae_ssim` / `mae_ssim_cc` / `mae_ssim_corr` en `final_arq/`) | Entrenamiento, generación de JPS e inferencia por variante |
| [`experiments/06_onfly_pipeline/`](experiments/06_onfly_pipeline/) | **Entrenamiento *on-the-fly*:** generación dinámica de JPS en entrenamiento sin almacenar TFRecords masivos | `resnet_onfly.py`, `Resnet_skip.py`, `inference.py`, `pruebas.py`, `Graficar.py`, `verificador_datos.py` |

### Generadores de patrones sintéticos (`generators/`)
- [`generators/Generador_letras.py`](generators/Generador_letras.py): generación de caracteres tipográficos a partir de fuentes `.ttf`.
- [`generators/generador_emotes.py`](generators/generador_emotes.py): generación de símbolos/íconos binarios.
- [`generators/QR_generador.py`](generators/QR_generador.py): generación de códigos QR para pruebas de encriptación óptica.
- [`generators/generador_usaf.py`](generators/generador_usaf.py): generación de cartas de resolución USAF-1951.

---

## Estructura del repositorio

```text
jtc-deep-learning-decryption/
├── experiments/
│   ├── 01_objeto_unico/
│   ├── 02_llave_compartida/
│   ├── 03_llave_unica_160/
│   ├── 04_llave_unica_500/
│   ├── 05_jtc_general/
│   └── 06_onfly_pipeline/
├── generators/
│   ├── Generador_letras.py
│   ├── generador_emotes.py
│   ├── QR_generador.py
│   └── generador_usaf.py
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

> **Nota sobre datasets y pesos:** Los archivos generados de entrenamiento (`.tfrecord`, imágenes `.png`, pesos `.keras`/`.h5`, arreglos `.npy` y bancos de fuentes `.ttf`) superan los 19 GB y están excluidos mediante `.gitignore`. Cada experimento incluye su script de generación de datos (`datos.py`) o generación dinámica (`resnet_onfly.py`).

---

## Requisitos e instalación

- **Python:** 3.10 – 3.12 (recomendado con GPU NVIDIA compatible con TensorFlow/CUDA).
- **Dependencias:** listadas en [requirements.txt](requirements.txt) (`tensorflow`, `numpy`, `scipy`, `matplotlib`, `Pillow`, `tqdm`, `qrcode`, `fontTools` y [`funciones` (`fourier-optics-cpu`)](https://github.com/JosetoCa/fourier-optics-cpu)).

En Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

En Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Uso general

Cada experimento se ejecuta desde su propia carpeta para mantener las rutas relativas a los datasets y checkpoints generados localmente. Por ejemplo:

```bash
# Ejemplo: entrenamiento on-the-fly (sin precomputar TFRecords)
cd experiments/06_onfly_pipeline
python resnet_onfly.py

# Ejemplo: experimento de llave compartida (generar datos -> entrenar -> inferencia)
cd experiments/02_llave_compartida
python datos.py
python Network.py
python inference.py

# Ejemplo: generar patrones de resolución USAF o códigos QR
python generators/generador_usaf.py
python generators/QR_generador.py
```

---

## Licencia

Este proyecto se distribuye bajo la licencia **MIT**. Consulta [LICENSE](LICENSE) para más detalles.
