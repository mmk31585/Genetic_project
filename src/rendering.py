from PIL import Image, ImageDraw

from config import SIZE


def render(chromosome):
    image = Image.new("RGB", (SIZE, SIZE), "white")
    draw = ImageDraw.Draw(image, "RGBA")
    for gene in chromosome.tolist():    
        draw.polygon(gene[:6], fill=tuple(gene[6:]))
    return image
