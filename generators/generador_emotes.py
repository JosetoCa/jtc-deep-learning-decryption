from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont
import os

font_path = r"C:\Proyectos\Prueba-red\MaterialSymbolsRounded-VariableFont_FILL,GRAD,opsz,wght.ttf"
out_dir = r"C:\Proyectos\Prueba-red\data\aja"
os.makedirs(out_dir, exist_ok=True)

target_size = 100
upscale = 4
big_size = target_size * upscale
padding = int(0.08 * big_size)

tt = TTFont(font_path)
cmap = tt["cmap"].getBestCmap()

for codepoint in cmap.keys():
    ch = chr(codepoint)

    img_big = Image.new("L", (big_size, big_size), 0)
    draw = ImageDraw.Draw(img_big)

    try:
        font = ImageFont.truetype(font_path, big_size)
        bbox = draw.textbbox((0, 0), ch, font=font)
    except:
        continue  # glifo no renderizable

    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = (big_size - w)//2 - bbox[0]
    y = (big_size - h)//2 - bbox[1]

    draw.text((x, y), ch, fill=255, font=font)

    img_small = img_big.resize((target_size, target_size), Image.LANCZOS)

    filename = f"U+{codepoint:04X}.png"
    img_small.save(os.path.join(out_dir, filename))