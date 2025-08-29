import argparse
import os
from UGATIT import UGATIT

from utils import str2bool, check_folder

"""parsing and configuration"""

def parse_args():
    desc = "Pytorch implementation of U-GAT-IT"
    parser = argparse.ArgumentParser(description=desc)
    # dataset setting
    # there are major dataset path "data_dir" and sub dataset paths [trainA, trainB, testA, testB, inferA, inferB].
    # if sub path xxx is left empty, xxx's default path will be data_dir/xxx
    # (Unix wildcards are supported, eg., dataset/trainA_*)
    parser.add_argument('--data_dir', type=str, default='dataset', help='dataset folder')
    parser.add_argument('--trainA_dir', type=str, default='', help='trainA folder')
    parser.add_argument('--trainB_dir', type=str, default='', help='trainB folder')
    parser.add_argument('--testA_dir', type=str, default='', help='testA folder')
    parser.add_argument('--testB_dir', type=str, default='', help='testB folder')
    parser.add_argument('--inferA_dir', type=str, default='', help='inferA folder, allow-empty')
    parser.add_argument('--inferB_dir', type=str, default='', help='inferB folder, allow-empty')

    parser.add_argument('--phase', type=str, default='train', help='[train / test / infer / finetune]')
    parser.add_argument('--light', type=str2bool, default=False, help='[U-GAT-IT full version / U-GAT-IT light version]')
    parser.add_argument('--iteration', type=int, default=10000, help='The number of training iterations')
    parser.add_argument('--batch_size', type=int, default=2, help='The size of batch size')
    parser.add_argument('--print_freq', type=int, default=100, help='The number of image print freq')
    parser.add_argument('--save_freq', type=int, default=1000, help='The number of model save freq')
    parser.add_argument('--decay_flag', type=str2bool, default=True, help='The decay_flag')

    parser.add_argument('--lr', type=float, default=0.0001, help='The learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.0001, help='The weight decay')
    parser.add_argument('--adv_weight', type=int, default=1, help='Weight for GAN')
    parser.add_argument('--cycle_weight', type=int, default=5, help='Weight for Cycle')
    parser.add_argument('--identity_weight', type=int, default=10, help='Weight for Identity')
    parser.add_argument('--cam_weight', type=int, default=100, help='Weight for CAM')

    parser.add_argument('--ch', type=int, default=64, help='base channel number per layer')
    parser.add_argument('--n_res', type=int, default=4, help='The number of resblock')
    # 256*256 : 7
    parser.add_argument('--n_dis', type=int, default=7, help='The number of discriminator layer')

    parser.add_argument('--img_size_x', type=int, default=256, help='The size of image')
    parser.add_argument('--img_size_y', type=int, default=256, help='The size of image')
    parser.add_argument('--img_ch', type=int, default=1, help='The size of image channel')

    parser.add_argument('--result_dir', type=str, default='results', help='Directory name to save the results')
    parser.add_argument('--run_name', type=str, default='cell/it0', help='The name of this run')
    parser.add_argument('--device', type=str, default='cuda', choices=['cpu', 'cuda'], help='Set gpu mode; [cpu, cuda]')
    parser.add_argument('--benchmark_flag', type=str2bool, default=False)
    parser.add_argument('--resume', type=str2bool, default=False)
    
    parser.add_argument('--finetune_model_dir', type=str, default='', help='Directory name to save the results')

    return check_args(parser.parse_args())

"""checking arguments"""
def check_args(args):
    # --result_dir
    check_folder(os.path.join(args.result_dir, args.run_name, 'model'))
    check_folder(os.path.join(args.result_dir, args.run_name, 'img'))
    check_folder(os.path.join(args.result_dir, args.run_name, 'test'))

    # --epoch
    try:
        assert args.epoch >= 1
    except:
        print('number of epochs must be larger than or equal to one')

    # --batch_size
    try:
        assert args.batch_size >= 1
    except:
        print('batch size must be larger than or equal to one')
    return args

"""main"""
def main():
    # parse arguments
    args = parse_args()
    if args is None:
      exit()

    # open session
    gan = UGATIT(args)

    # build graph
    gan.build_model()

    if args.phase == 'train' :
        gan.train()
        print(" [*] Training finished!")

    if args.phase == 'test' :
        gan.test()
        print(" [*] Test finished!")

    if args.phase == 'infer' :
        check_folder(os.path.join(args.result_dir, args.run_name, 'infer', 'A2B'))
        check_folder(os.path.join(args.result_dir, args.run_name, 'infer', 'B2A'))
        gan.infer()
        print(" [*] Inference finished!")

    if args.phase == 'finetune' :
        gan.finetune()
        print(" [*] Finetuning finished!")

if __name__ == '__main__':
    main()