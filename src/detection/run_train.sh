#!/bin/bash


run_name=lr0.0002_gauss0.05_select2_ckpt85_refinedUnet
# pretrain_model=/mnt/vepfs/fs_users/my/stem-learning2/stem-learning/results/detection/unet/sim0+gan1_ps65_e25_b32_l0.01_WCE0.20.40.4_DC_FL_ucatit2_4square_dataset2/checkpoints/checkpoint_epoch_25.pth
# python /vepfs/fs_users/chenxiang/atoms-detection/stem-learning/src/detection/train.py -e 30 -b 32 -l 0.01 -w 0.1 0.3 0.3 0.3 -sw 0 --run-name $run_name -c 8
python /vepfs/fs_users/chenxiang/atoms-detection/stem-learning/src/detection/train2.py -e 30 -b 32 -l 0.01 --run-name $run_name -c 8