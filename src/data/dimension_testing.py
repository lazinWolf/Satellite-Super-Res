import numpy as np
from PIL import Image

img = np.array(Image.open("data/patches_512/lr/pair_00029_lr.png"))
print(img.shape)
