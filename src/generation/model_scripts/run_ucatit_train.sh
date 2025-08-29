#!/bin/bash
# run under src/generation dir
data_dir='../../data/exp_good_mix_sim_dt6_mix'
run_name=square_cell/exp_good_mix_sim_dt6_mix
result_dir='../../results/ucatit'

python ucatit/main.py --data_dir $data_dir --run_name $run_name --result_dir=$result_dir
