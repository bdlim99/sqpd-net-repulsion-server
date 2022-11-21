import argparse
import os.path as osp
import os

from data_generation.sim_env import SimEnv
from utils.communicator_server import Listener
from data_generation.dataset_generator import DatasetGenerator


def main(args):
    folder_name = f"real_{args.num_objects}"

    data_path = osp.join(args.data_path, folder_name, args.split)
    os.makedirs(data_path, exist_ok=True)

    # set simulation environment
    env = SimEnv(args.enable_gui)

    # declare server
    server = Listener(args.ip, args.port)

    # declare dataset generator
    generator = DatasetGenerator(args.rollout_idx, args.push_idx, args.num_rollout, args.num_push, args.num_objects, server, env, data_path)

    # generate dataset
    generator.generate()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--enable_gui', action='store_true', help='show PyBullet simulation window')
    parser.add_argument('--data_path', type=str, default='datasets', help="path to data")
    parser.add_argument('--split', type=str, default='test', help="split among 'train', 'val', and 'test'")
    parser.add_argument('--num_objects', type=int, help="number of objects")
    parser.add_argument('--rollout_idx', type=int, help="starting index of rollout")
    parser.add_argument('--push_idx', type=int, help="starting index of push in staring rollout")
    parser.add_argument('--num_rollout', type=int, default=5, help="number of rollouts")
    parser.add_argument('--num_push', type=int, default=5, help="number of pushing actions in each rollout")
    parser.add_argument('--ip', type=str, help="IP of server")
    parser.add_argument('--port', type=int, help="port of server")

    args = parser.parse_args()

    main(args)