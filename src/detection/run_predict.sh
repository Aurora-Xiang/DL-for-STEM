#!/bin/bash
model_type=unet
ident=it1
#model_path=./model/unet/it1/checkpoint_epoch_25.pth
#model_path=./results/detection/$model_type/$ident/checkpoints/checkpoint_epoch_25.pth

# it1
#model_path=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim0+gan1_ps65_e25_b32_l0.01_WCE0.20.40.4_DC_FL_ucatit2_4square_dataset2/checkpoints/checkpoint_epoch_25.pth

# train on only 65 +padding 
#model_path=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim0+gan1_ps65_e25_b32_l0.01_WCE0.20.40.4_DC_FL_ucatit_dataset4_pad/checkpoints/checkpoint_epoch_25.pth

# new train on only 65 + padding
#model_path=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim0+gan1_ps65_e25_b32_l0.01_WCE0.20.40.4_DC_FL_ucatit_dataset4_pad2/checkpoints/checkpoint_epoch_25.pth
##model_path=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim0+gan1_ps65_e25_b32_l0.01_WCE0.20.40.4_DC_FL_ucatit_dataset4/checkpoints/checkpoint_epoch_25.pth

# scale to 1.5238
#model_path=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim0+gan1_ps65_e25_b32_l0.01_WCE0.20.40.4_DC_FL_ucatit_it2_dataset4/checkpoints/checkpoint_epoch_25.pth

# denoise 
# model_path=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim1+gan1_ps65_e25_b32_l0.01_WCE0.20.40.4_DC_FL_ucatit_dataset4_pad2/checkpoints/checkpoint_epoch_25.pth

# first 65 train, dataset 6
#model_path=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim0+gan1_ps65_e25_b32_l0.01_WCE0.20.40.4_DC_FL_ucatit_dataset6_pad_dt2/checkpoints/checkpoint_epoch_14.pth


# second 65 train dataset 6
#model_path=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim0+gan1_ps65_e25_b32_l0.01_WCE0.20.40.4_DC_FL_ucatit_dataset6_pad_dt4/checkpoints/checkpoint_epoch_14.pth

# first 65 train, train dataset 2
#model_path=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim0+gan1_ps65_e25_b32_l0.01_WCE0.20.40.4_DC_FL_ucatit_dataset2_pad_dt2/checkpoints/checkpoint_epoch_14.pth

# second 65 train, train dataset 2
# model_path=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim0+gan1_ps65_e25_b32_l0.01_WCE0.20.40.4_DC_FL_ucatit_dataset2_pad_dt4/checkpoints/checkpoint_epoch_14.pth

# 3-haadf fine tune
#model_path=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim0+gan1_ps65_e25_b32_l0.01_WCE0.20.40.4_DC_FL_ucatit_dataset6_pad_65train49finetune/checkpoints/checkpoint_epoch_25.pth

#model_path=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim0+gan1_ps65_e25_b32_l0.01_WCE0.20.40.4_DC_FL_ucatit2_4squarenorm_dataset2_1/checkpoints/checkpoint_epoch_25.pth

# retrain dataset 6 mixed
#model_path=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim0+gan1_ps65_e25_b32_l0.01_WCE0.20.40.4_DC_FL_ucatit_dataset6_pad_it2_dt6_mixed_dt6_infer_065/checkpoints/checkpoint_epoch_16.pth
#model_path=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim0+gan1_ps65_e25_b32_l0.01_WCE0.20.40.4_DC_FL_ucatit_dataset4_pad_it2_dt6_mixed_dt4_infer_065/checkpoints/checkpoint_epoch_16.pth

#model_path=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim0+gan1_ps65_e25_b32_l0.01_WCE0.20.40.4_DC_FL_ucatit_dataset4_pad_it2_dt6_mixed_gs_005_dt4_infer_065/checkpoints/checkpoint_epoch_20.pth
#model_path=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim0+gan1_ps65_e25_b32_l0.01_WCE0.20.40.4_DC_FL_ucatit_dataset6_pad_it2_dt6_mixed_gs_005_dt6_infer_065/checkpoints/checkpoint_epoch_15.pth
#model_path=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim0+gan1_ps65_e25_b32_l0.01_WCE0.20.40.4_DC_FL_ucatit_dataset6_pad_it2_dt6_mixed_all_gs_005_dt6_infer_065/checkpoints/checkpoint_epoch_18.pth

#model_path=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim0+gan1_ps65_e10_b32_l0.001_WCE0.20.40.4_DC_FL_ucatit2_4square_dataset2_49finetune_0pad/checkpoints/checkpoint_epoch_10.pth
#model_path=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim0+gan1_ps65_e10_b32_l0.001_WCE0.20.40.4_DC_FL_ucatit2_4square_dataset2_49finetune_wrappad/checkpoints/checkpoint_epoch_10.pth
#model_path=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim0+gan1_ps65_e10_b32_l0.001_WCE0.20.40.4_DC_FL_ucatit2_4square_dataset2_49finetune_wrappad_resize/checkpoints/checkpoint_epoch_10.pth
#model_path=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim0+gan1_ps65_e10_b32_l0.001_gauss_on_exp/checkpoints/checkpoint_epoch_10.pth


# cyclegan fine tune
#model_path=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim0+gan1_ps65_e25_b32_l0.01_WCE0.20.40.4_DC_FL_cyclegan_finetune/checkpoints/checkpoint_epoch_12.pth

# wse2 fine tune 0.01
#model_path=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim0+gan1_ps65_e25_b32_l0.01_WCE0.20.40.4_DC_FL_WSe2_finetune/checkpoints/checkpoint_epoch_15.pth
#model_path=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim0+gan1_ps65_e10_b32_l0.001_WCE0.20.40.4_DC_FL_WSe2_finetune/checkpoints/checkpoint_epoch_8.pth

#nbse2 fine tune
# model_path=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim0+gan1_ps65_e10_b32_l0.001_WCE0.20.40.4_DC_FL_NbSe2_finetune/checkpoints/checkpoint_epoch_10.pth

#nbs2 fine tune
#model_path=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim0+gan1_ps65_e25_b32_l0.01_WCE0.20.40.4_DC_FL_NbS2_finetune/checkpoints/checkpoint_epoch_25.pth

# SAC
model_path=/mnt/vepfs/fs_users/my/Single-Atom-Detection/stem-learning/results/detection/unet/train/lr0.0002_gauss0/checkpoints/checkpoint_epoch_30.pth
model_path=/mnt/vepfs/fs_users/my/Single-Atom-Detection/stem-learning/results/detection/unet/train/lr0.0002_gauss0.05_select2_ckpt85/checkpoints/checkpoint_epoch_30.pth
model_path=/mnt/vepfs/fs_users/my/Single-Atom-Detection/stem-learning/results/detection/unet/train/lr0.0002_gauss0.05_select2_ckpt85_refinedUnet/checkpoints/checkpoint_epoch_27.pth
test_type=exp

if [ $test_type == 'exp' ]
	then
		#inputs=./data/exp/dataset_1/MoS2/img/3*
		#inputs=/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/result/exp/4_square_cropped_norm/fcn_area/png/1-HAADF_3*
		#inputs=/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/input.png
		#inputs=/mnt/vepfs/fs_projects/materials_stem/repo/stem-learning/data/sim/MoS2/gan/dataset_4/ps0065/ucatit_it1/gauss_0.0_rot_8_images_1000/png/*
		#inputs=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/data/exp/dataset_1/MoS2/gauss2/*
		inputs=/mnt/vepfs/fs_users/my/Single-Atom-Detection/stem-learning/data/exp/raw/*
		#inputs=/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/data/exp/NbS2/png/*
		#inputs=/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/data/exp/WSe2/png/*
		inputs=/mnt/vepfs/fs_users/my/Single-Atom-Detection/stem-learning/results/detection/unet/train/lr0.0002_gauss0.05_select2_ckpt85_refinedUnet/checkpoints/validate_img.png
else
		inputs=./data/sim/MoS2/dataset_7/dataset_7_gauss_0.05_rot_4_images_1000/it9_lr_0.0002_dataset_7_gauss_0.05_rot_4_images_1000/*.png
fi

output_dir=./results/detection/$model_type/test/outputs/lr0.0002_gauss0
output_dir=./results/detection/$model_type/test/outputs/lr0.0002_gauss0.05_select2_ckpt85
output_dir=./results/detection/$model_type/test/outputs/lr0.0002_gauss0.05_select2_ckpt85_refinedUnet
python src/detection/predict.py -m $model_path -i $inputs -o $output_dir -v -a --model-type $model_type -c 4