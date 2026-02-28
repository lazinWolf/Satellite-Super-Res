from PIL import Image
lr = Image.open("data/patches_large/lr/pair_00000_00_lr.png").crop((0,0,128,128))
hr = Image.open("data/patches_large/hr/pair_00000_00_hr.png").crop((0,0,512,512))
lr.save("data/tmp/lr_crop.png")
hr.save("data/tmp/hr_crop.png")
