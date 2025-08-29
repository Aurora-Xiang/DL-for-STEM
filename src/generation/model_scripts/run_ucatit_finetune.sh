#!/bin/bash
# run under src/generation dir
phase='finetune'
finetune_model_dir='/root/xiazhiyi/stem-learning/results/ucatit/square_cell/it2_ident_mse_norm_loss_instancenorm/params_latest.pt' #'/root/xiazhiyi/stem-learning/results/ucatit/square_cell/exp_3HAADF_sim_49_finetuned/params_latest.pt'
data_dir='../../data/ucatit_49_3HAADF'
run_name=square_cell/exp_3HAADF_gauss_sim_49_finetuned_from_old
result_dir='../../results/ucatit'
python ucatit/main.py  --phase $phase --data_dir $data_dir --run_name $run_name --result_dir $result_dir --finetune_model_dir $finetune_model_dir  --lr 0.0001 --iteration 3000 --save_freq 500

#ssh -g -L localhost:6006:localhost:6006 -p 9957 root@221.194.152.90

# it1: the same loss as cyclegan, loss weight 1, 10, 10, 1000

# it2: loss weight 1,5,10,100, instance normalized for each image
