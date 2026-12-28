from PIL import Image, ImageDraw, ImageFont
import os, string, re

# ---------- CONFIG ----------
target_size = 100
upscale = 4
big_size = target_size * upscale
padding = int(0.08 * big_size)  # margen alrededor del glifo

# Carpeta donde están los .ttf
fonts_dir = r"C:\Proyectos\Prueba-red\fuentes"
# Carpeta de salida para PNGs
out_dir = r"C:\Proyectos\Prueba-red\data\aja"

os.makedirs(out_dir, exist_ok=True)
os.makedirs(fonts_dir, exist_ok=True)

# Letras: a-z y A-Z
letters = list(string.ascii_lowercase) + list(string.ascii_uppercase)

# ---------------- Helpers ----------------
def sanitize_name(name):
    return re.sub(r"[^\w\-]", "_", name)[:64]

def find_next_counter_for_font(font_safe):
    pattern = re.compile(rf"^{re.escape(font_safe)}_(\d+)_")
    maxc = 0
    for fname in os.listdir(out_dir):
        m = pattern.search(fname)
        if m:
            try:
                maxc = max(maxc, int(m.group(1)))
            except:
                pass
    return maxc + 1

# ---------------- Main ----------------
fonts = [f for f in os.listdir(fonts_dir) if f.lower().endswith((".ttf", ".otf"))]

if not fonts:
    print("ATENCIÓN: no se encontraron fuentes .ttf/.otf. Se usará la fuente por defecto.")

total = 0

for font_file in fonts if fonts else [None]:
    if font_file:
        font_path = os.path.join(fonts_dir, font_file)
        font_name = sanitize_name(os.path.splitext(font_file)[0])
    else:
        font_path = None
        font_name = "default_font"

    counter = find_next_counter_for_font(font_name)

    for ch in letters:
        img_big = Image.new("L", (big_size, big_size), color=0)
        draw = ImageDraw.Draw(img_big)

        font_size = big_size
        used_font = None

        while font_size > 1:
            try:
                f = ImageFont.truetype(font_path, font_size) if font_path else ImageFont.load_default()
            except:
                f = ImageFont.load_default()

            bbox = draw.textbbox((0, 0), ch, font=f)
            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]

            if w <= big_size - 2 * padding and h <= big_size - 2 * padding:
                used_font = f
                break

            font_size -= 1

        if used_font is None:
            used_font = f

        bbox = draw.textbbox((0, 0), ch, font=used_font)
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x = (big_size - w) // 2 - bbox[0]
        y = (big_size - h) // 2 - bbox[1]

        draw.text((x, y), ch, fill=255, font=used_font)

        img_small = img_big.resize((target_size, target_size), Image.LANCZOS)
        img_small = img_small.convert("L")  # 8 bits

        filename = f"{font_name}_{counter:04d}_{ch}.png"
        fullpath = os.path.join(out_dir, filename)

        while os.path.exists(fullpath):
            counter += 1
            filename = f"{font_name}_{counter:04d}_{ch}.png"
            fullpath = os.path.join(out_dir, filename)

        img_small.save(fullpath, "PNG")

        counter += 1
        total += 1

print(f"PNG generados: {total}")
print(f"Salida en: {out_dir}")
