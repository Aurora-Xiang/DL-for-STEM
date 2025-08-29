from CellImage import CellImage
from ucatit.UGATIT import load_ucatit_model, ucatit_predict
import time
import pathlib
import os
import sys
basedir = os.path.dirname(os.path.dirname(__file__))
sys.path.append(basedir)
from utils import fileUtils

def generate_noise_data(data_dir, output_dir, pixel_size, noise_func, merge_mode):
    image_files = fileUtils.findAllFile(data_dir, 'png')
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
    for file_path in image_files:
        generate_noise_data_for_single_image(file_path, output_dir, pixel_size, noise_func, merge_mode)

def generate_noise_data_for_single_image(file_path, output_dir, pixel_size, noise_func, merge_mode):
    prev_time = time.time()
    ci = CellImage(file_path, "img", pixel_size)
    ci.add_noise(noise_func, save_dir=output_dir, merge_mode=merge_mode)
    now_time = time.time()
    print('time {} s {}'.format(now_time - prev_time, file_path))


if __name__ == "__main__":
    ci = CellImage("/root/xiazhiyi/stem-learning/data/sim/MoS2/raw/new_dataset_1/abtem_generated_ps064_new/png/051_ps064.png", "img", 0.0065)
    model = load_ucatit_model("/root/xiazhiyi/stem-learning/results/ucatit/square_cell/exp_3HAADF_gauss_sim_49_finetuned_from_start/model/params_latest.pt")
    noise_func = lambda x: ucatit_predict(x, model)
    # noise_func = lambda x: x
    ci.add_noise(noise_func, save_dir='./', merge_mode="random")