import os
import sys
import numpy as np
import qrcode
from qrcode.constants import ERROR_CORRECT_M
from qrcode.exceptions import DataOverflowError
from PIL import Image

OUTPUT_DIR = "qrs_output"
N_QR = 1
DEFAULT_PAYLOAD_BYTES = 64   # tamaño inicial en bytes (ajusta si quieres)
VERSION = 6                  # versión fija (módulos = 17 + 4*version = 41)
BOX_SIZE = 2                 # pixels por módulo -> 98 px total con border=4
BORDER = 4                   # quiet zone en módulos

os.makedirs(OUTPUT_DIR, exist_ok=True)

def make_qr_from_bytes(payload_bytes, fname):
    """
    Intenta generar un QR con la configuración fija.
    Si el payload es demasiado grande para la versión, lanzará DataOverflowError.
    """
    qr = qrcode.QRCode(
        version=VERSION,
        error_correction=ERROR_CORRECT_M,
        box_size=BOX_SIZE,
        border=BORDER
    )
    qr.add_data(payload_bytes)
    # usamos fit=False porque queremos forzar la versión elegida
    qr.make(fit=False)
    img = qr.make_image(fill_color="black", back_color="white")
    img = np.array(img)
    img = ((1 - (img/np.max(img))) * 255).astype(np.uint8)
    img = Image.fromarray(img)
    img.save(fname)
    return img.size
# sanity-check: tamaño esperado
expected_pixel_size = ( (17 + 4 * VERSION) + 2 * BORDER ) * BOX_SIZE
if expected_pixel_size > 100:
    print(f"Configuración no cabe en 100×100: tamaño calculado = {expected_pixel_size}px", file=sys.stderr)
    sys.exit(1)

print(f"Generando {N_QR} QR en {OUTPUT_DIR} — versión {VERSION}, box_size {BOX_SIZE}, border {BORDER} -> {expected_pixel_size}×{expected_pixel_size}px")

for i in range(1, N_QR + 1):
    payload_len = DEFAULT_PAYLOAD_BYTES
    success = False
    while payload_len >= 8:  # límite inferior razonable
        payload = os.urandom(payload_len)
        fname = os.path.join(OUTPUT_DIR, f"qr_{i:05d}_len{payload_len}.png")
        try:
            size = make_qr_from_bytes(payload, fname)
            # doble verificación
            if size[0] <= 100 and size[1] <= 100:
                success = True
                break
            else:
                # improbable si los parámetros son correctos; reducir payload por si acaso
                payload_len -= 8
        except DataOverflowError:
            # el payload no cabe en la versión fija; reducir y reintentar
            payload_len -= 8
        except Exception as e:
            # error inesperado: reportar y terminar
            print(f"Error inesperado al crear QR #{i}: {e}", file=sys.stderr)
            raise

    if not success:
        raise RuntimeError(f"No fue posible generar QR #{i} que quepa en versión {VERSION}. Reduce el payload inicial o usa una versión mayor con box_size=1.")

    if i % 500 == 0:
        print(f"{i} QR generados...")

print("Generación completada.")