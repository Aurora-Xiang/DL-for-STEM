import os
import sys
import time
from pathlib import Path

from CellImage import CellImage

basedir = os.path.dirname(os.path.dirname(__file__))
sys.path.append(basedir)
from utils import fileUtils


def generate_crop_data(
        data_dir, 
        output_dir, 
        pixel_size = 0.0065, 
        cropped_tags=['png'], 
        labels = ['label_1vacancy', 'label_2vacancy'], 
        out_tag='fcn', 
        sample_rate=0.1, 
        crop_type='4square'
    ):
    tag ='ps{:04d}'.format(int(pixel_size*10000))
    data_dir    = os.path.join(data_dir, tag)
    cropped_dir = os.path.join(output_dir, tag, out_tag)
    #data_dir = '/mnt/vepfs/fs_projects/materials_stem/repo/stem-learning/data/sim/MoS2/dataset_6/{}/'.format(tag)
    #cropped_dir = '/mnt/vepfs/fs_projects/materials_stem/repo/stem-learning/data/sim/MoS2/gan/dataset_2/{}/4_square_cropped_norm/{}/'.format(tag, out_tag)
    #cropped_dir = 'results/generated_data/dataset_6/fix_cropped/{}/{}/'.format(tag, out_tag)
    label_dirs = [data_dir+label for label in labels]
    Path(cropped_dir).mkdir(parents=True, exist_ok=True)
    cropped_tags.extend(labels) 
    cropped_dirs = [cropped_dir+cropped_tag for cropped_tag in cropped_tags]
    image_files = fileUtils.findAllFile(os.path.join(data_dir, 'png'), 'png')
    for file_path in image_files:
        generate_crop_data_for_single_image(file_path, label_dirs, cropped_dirs, pixel_size, sample_rate, crop_type)
    return cropped_dirs

def generate_crop_data_for_images(
        data_dir, 
        output_dir, 
        pixel_size = 0.0065,
        sample_rate=0.1, 
        crop_type='4square'
    ):
    # remove finding 'ps00xx' subfolder, cropping labels
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    image_files = fileUtils.findAllFile(data_dir, 'png')
    for file_path in image_files:
        generate_crop_data_for_single_image(file_path, [], [output_dir], pixel_size, sample_rate, crop_type)
    return output_dir

def generate_crop_data_for_single_image(file_path, label_path, output_path, pixel_size = 0.0065, sample_rate=0.1, crop_type='4square'):
    prev_time = time.time()
    cellImage = CellImage(file_path,'img', pixel_size, 256, 256, crop_type=crop_type)
    cellImage.dump_cropped_cells_with_labels(label_path, output_path, sample_rate=sample_rate, is_resized=True)
    now_time = time.time()
    print('time {} s {}'.format(now_time - prev_time, file_path))

if __name__ == '__main__':
    # """gen crop for single"""
    # generate_crop_data_for_single_image(file_path="/root/xiazhiyi/stem-learning/data/exp/labels/MoS2/dataset_1/png/3-HAADF.png",
    #                     label_path  = [],
    #                     output_path = ["/root/xiazhiyi/stem-learning/results/generated_data/exp_crop/3HAADF_fix"], 
    #                     pixel_size  = 0.0049, 
    #                     sample_rate = 1.,
    #                     crop_type   = 'fixed')
    
    """gen crop for sim dataset"""
    # generate_crop_data(
    #     data_dir    = '/mnt/vepfs/fs_projects/materials_stem/repo/stem-learning/data/sim/MoS2/dataset_6/',
    #     output_dir  = '../../results/generated_data/dataset_6/fix_cropped/',   
    #     pixel_size  = 0.0065, 
    #     cropped_tags= ['png'], labels = ['label_1vacancy', 'label_2vacancy'], 
    #     out_tag     = 'fcn', 
    #     sample_rate = 1,
    #     crop_type   = 'fixed'
    # )

    """gen crop for exp dataset"""
    generate_crop_data_for_images(
        data_dir    = '/mnt/vepfs/fs_projects/materials_stem/repo/stem-learning/data/exp/gan/dataset_1/1_select_0.0065/rot_0_images_1000/',
        output_dir  = '../../results/generated_data/exp_crop/fix_cropped/dataset_1/1_select_0.0065/rot_0_images_1000/',   
        pixel_size  = 0.0065, 
        sample_rate = 1,
        crop_type   = 'fixed'
    )