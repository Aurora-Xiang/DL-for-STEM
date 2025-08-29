from UGATIT import ucatit_predict, load_ucatit_model, InstanceNormalize
from torchvision import transforms
import PIL.Image as Image
import numpy as np
import cv2
from pathlib import Path
import tqdm

#junxian
#input_path = Path("/mnt/vepfs/fs_ckps/junxian/stem-learning/results/dat3/simcut")
input_path = Path("/root/xiazhiyi/stem-learning/results/generated_data/dataset_6/4_square_cropped_norm/ps0065/fcn/png")
output_path = Path("/root/xiazhiyi/stem-learning/results/ucatit/infer/exp_3HAADF_sim_49_finetuned_fromold_dt6_ps65")
output_path.mkdir(parents=True, exist_ok=True)
#model = load_model("/root/xiazhiyi/stem-learning/results/ucatit/square_cell/exp_65_sim_d4_65_padding/params_latest.pt")
model = load_ucatit_model("/root/xiazhiyi/stem-learning/results/ucatit/square_cell/exp_3HAADF_sim_49_finetuned_from_old/model/params_latest.pt")
transform = transforms.Compose([
                transforms.Grayscale(num_output_channels=1),
                transforms.Resize((256, 256)),
                transforms.ToTensor(), 
                InstanceNormalize(),
                transforms.Normalize(mean=0.5, std=0.5)
            ])
for img_dir in tqdm.tqdm([x for x in input_path.glob("./*png")]):
    img = Image.open(img_dir)
    img = ucatit_predict(np.array(img), model)
    cv2.imwrite(str((output_path / img_dir.name).absolute()), img)