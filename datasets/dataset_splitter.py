import torch
from torch.utils.data import random_split


def split_dataset(dataset, num_clients):

    dataset_size = len(dataset)

    client_size = dataset_size // num_clients

    lengths = [client_size] * num_clients

    lengths[-1] += dataset_size - sum(lengths)

    client_datasets = random_split(dataset, lengths)

    return client_datasets