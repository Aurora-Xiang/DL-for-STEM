#!/bin/bash
# run under src/generation dir
data_dir='../../data/ucatit_49_3HAADF'
run_name=square_cell/exp_mix_sim_mix_padding
# run_name=square_cell/exp_dataset7_sim_mixed49_65_130
result_dir='../../results/ucatit'
python ucatit/main.py --phase infer --data_dir $data_dir --run_name $run_name --result_dir=$result_dir

# ssh -g -L localhost:6006:localhost:6006 -p 9957 root@221.194.152.90

# it1: the same loss as cyclegan, loss weight 1, 10, 10, 1000

# it2: loss weight 1,5,10,100, instance normalized for each image
