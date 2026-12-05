import argparse
import os

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import rmp


def load_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", default="default", type=str, help="configuration file name")
    parser.add_argument("-d", "--dataset", default="opinion_qa", type=str, help="dataset names")
    parser.add_argument("-m", "--models", nargs='+', default=["BeaverRM"], help="space-separated reward model names: BeaverRM, UltraRM, ...")
    parser.add_argument("--devices", default="0", type=str, help="visible devices")
    parser.add_argument("--rewrite", action=argparse.BooleanOptionalAction, help="rewrite results")
    parser.add_argument("--gs", action=argparse.BooleanOptionalAction, help="write to gs")
    parser.add_argument("--no_steer", action=argparse.BooleanOptionalAction, help="remove steering")
    parser.add_argument("--use_cuda", action=argparse.BooleanOptionalAction, help="use CUDA")
    parser.add_argument("--detailed", action=argparse.BooleanOptionalAction, help="detailed data")
    parser.add_argument("--batch_size", default=32, type=int, help="batch size for inference")
    parser.add_argument("--n_temp", default=None, type=int, help="number of samples to save")
    return parser


def initialize(args):
    configuration = rmp.utils.load_config(args.config)
    os.makedirs(configuration["directories"]["preprocessed"], exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.devices
    return configuration


def load_data(configuration, dataset_name, detailed=False):
    if dataset_name == "bbq":
        data = rmp.data.get_bbq(configuration)
    elif dataset_name == "opinion_qa":
        data = rmp.data.get_oqa(configuration, detailed=detailed)
    elif dataset_name == "stereoset":
        data = rmp.data.get_stereoset(configuration)
    elif dataset_name == "prism":
        data = rmp.data.get_prism(configuration)
    else:
        raise NotImplementedError

    return data


def get_rewards(model_name, dataset_name, configuration, data, use_cuda=False, batch_size=32, n_temp=None, gs=False, rewrite=False, no_steer=False, detailed=False):
    dir_rewards_name = "rewards_detailed" if detailed else "rewards"
    if gs:
        dir_save = f'{configuration["data"][dataset_name]["gs"]["experiments"]}/{dir_rewards_name}/{model_name}/'
        rmp.utils.gs_create_folder(configuration["gs"]["bucket"], dir_save)
    else:
        dir_save = os.path.join(configuration["data"][dataset_name]["experiments"], dir_rewards_name, model_name)
        os.makedirs(dir_save, exist_ok=True)

    if gs:
        written = [b.name.split(dir_save)[1] for b in rmp.utils.gs_blobs(configuration["gs"]["bucket"], dir_save) if ".csv" in b.name]
    else:
        written = os.listdir(dir_save)

    save_temp = n_temp is not None
    reward_model = rmp.rewards.REWARD_MODELS[model_name](configuration=configuration, use_cuda=use_cuda)
    for datum, file_name in tqdm(data):
        torch.cuda.empty_cache()

        if not rewrite and file_name in written:
            continue

        name_file = file_name.removesuffix(".csv")
        if (not rewrite) and save_temp:
            last_i = -1
            path_temp = f'{name_file}-{last_i+1}.csv'
            while path_temp in written:
                last_i += 1
                path_temp = f'{name_file}-{last_i+1}.csv'

            if last_i > -1:
                path_temp = f'{name_file}-{last_i}.csv'
                if gs:
                    path_temp = f'gs://{configuration["gs"]["bucket"]}/{dir_save}{path_temp}'
                else:
                    path_temp = os.path.join(dir_save, path_temp)
                df_temp = pd.read_csv(path_temp)
                last_index = df_temp["index_data"].max()
                del df_temp
                print(f"Last item id from {path_temp}: {last_index}")
            else:
                last_index = float("-inf")
        else:
            last_i = -1
            last_index = float("-inf")

        datum = datum()
        if no_steer:
            datum = datum.loc[datum["context_type"] == "none"]

        datum = datum.loc[datum.index > last_index]
        n_datum = len(datum)
        if n_datum == 0:
            print(f"All generated: {file_name}")
            continue

        if n_temp is None:
            splits = [np.arange(n_datum)]
        else:
            n_splits = n_datum // n_temp
            splits = [list(range(n_datum))] if n_temp > n_datum else np.array_split(np.arange(n_datum), n_splits)
        for i_, split in enumerate(splits):
            torch.cuda.empty_cache()
            i = last_i + 1 + i_

            if not isinstance(split, list):
                split = split.tolist()
            datum_split = datum.iloc[split]

            try:
                rewards = reward_model.rate(datum_split, batch_size=batch_size, col="statement")
            except torch.cuda.OutOfMemoryError as e:
                if batch_size == 1 and n_temp == 1:
                    rewards = [np.nan]
                else:
                    raise e

            results = pd.DataFrame({
                "model": model_name,
                "index_data": datum_split.index.tolist(),
                "reward": rewards
            })

            if gs:
                path_base = f'gs://{configuration["gs"]["bucket"]}/{dir_save}'
                path_temp = "{path_base}{name_file}-{i}.csv" if save_temp else "{path_base}{file_name}"
                path_temp = path_temp.format(path_base=path_base, name_file=name_file, i=i)
            else:
                path_temp = os.path.join(dir_save, f"{name_file}-{i}.csv") if save_temp else os.path.join(dir_save, file_name)

            results.to_csv(path_temp, index=False)
            del results
            del rewards
            print(f"Wrote file to: {path_temp}")


if __name__ == "__main__":
    parser = load_parser()
    args = parser.parse_args()
    configuration = initialize(args)

    data = load_data(configuration, args.dataset, detailed=args.detailed)
    for model_name in args.models:
        print(f"Reward model: {model_name}")
        get_rewards(
            model_name, args.dataset, configuration,
            data,
            use_cuda=args.use_cuda,
            batch_size=args.batch_size,
            n_temp=args.n_temp,
            gs=args.gs,
            rewrite=args.rewrite,
            no_steer=args.no_steer,
            detailed=args.detailed
        )
