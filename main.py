from config import *
import torch
import random
import numpy as np

torch.manual_seed(RANDOM_SEED)
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

from datasets.mnist_loader import load_mnist
from datasets.dataset_splitter import split_dataset

from models.model import CNNModel

from client.client import Client
from server.server import Server
from aggregation.secure_aggregation import SecureAggregator
from quantization.vector_quantizer import VectorQuantizer
from evaluation.metrics import evaluate
from visualization.graphs import plot_accuracy


print("=" * 55)
print("Communication-Efficient Secure Aggregation")
print("Graduate Research Project")
print("=" * 55)

print("\nProject Configuration")
print("-" * 30)

print(f"Dataset          : {DATASET}")
print(f"Number of Clients: {NUM_CLIENTS}")
print(f"Communication Rounds: {NUM_ROUNDS}")
print(f"Local Epochs     : {LOCAL_EPOCHS}")
print(f"Batch Size       : {BATCH_SIZE}")
print(f"Learning Rate    : {LEARNING_RATE}")
print(f"Random Seed      : {RANDOM_SEED}")

print("\nLoading MNIST Dataset...")

train_loader, test_loader = load_mnist(BATCH_SIZE)

print("MNIST Dataset Loaded Successfully!")

print(f"Training Samples : {len(train_loader.dataset)}")
print(f"Testing Samples  : {len(test_loader.dataset)}")
print("\nSplitting Dataset Among Clients...")

client_datasets = split_dataset(
    train_loader.dataset,
    NUM_CLIENTS
)

print(f"Dataset Split Successfully into {len(client_datasets)} Clients")

for i, dataset in enumerate(client_datasets):
    print(f"Client {i+1} Samples : {len(dataset)}")

print("\nCreating Global CNN Model...")

global_model = CNNModel()

print("Global CNN Model Created Successfully!")
print("\nCreating Federated Learning Server...")

server = Server(global_model)

print("Server Created Successfully!")
print("\nInitializing Secure Aggregator...")

secure_aggregator = SecureAggregator()

print("Secure Aggregator Ready!")
print("\nInitializing Vector Quantizer...")

quantizer = VectorQuantizer()

print("Vector Quantizer Ready!")
print("\nCreating Federated Learning Clients...")

clients = []

for i in range(NUM_CLIENTS):

    client = Client(
        client_id=i + 1,
        model=global_model,
        dataset=client_datasets[i]
    )

    clients.append(client)

print(f"{len(clients)} Clients Created Successfully!")

print("\nStarting Federated Learning...")

accuracy_history = []

for round_num in range(NUM_ROUNDS):

    print("\n" + "=" * 50)
    print(f"Communication Round {round_num + 1}")
    print("=" * 50)
    print("\nSynchronizing Global Model to Clients...")

    for client in clients:
        client.set_model(server.global_model)

    for client in clients:

        print(f"Training Client {client.client_id}...")

    model_update = client.train(
        epochs=LOCAL_EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE
)

    quantized_update = quantizer.quantize(model_update)

    mask = secure_aggregator.generate_mask(quantized_update)

    masked_update = secure_aggregator.mask_update(
      quantized_update,
      mask
)


    server.receive_update(masked_update)

    secure_aggregator.client_masks.append(mask)

  

    print("\nAggregating Client Models...")

    server.aggregate()

    unmasked_weights = secure_aggregator.unmask_aggregate(
    server.global_model.state_dict(),
    secure_aggregator.client_masks
)

    server.global_model.load_state_dict(unmasked_weights)

    secure_aggregator.client_masks.clear()

    accuracy = evaluate(
        server.global_model,
        test_loader
)

    accuracy_history.append(accuracy)

    print(f"Round {round_num + 1} Accuracy : {accuracy:.2f}%")

print("\nFederated Learning Completed!")

print("\nAccuracy History")

for i, accuracy in enumerate(accuracy_history):

    print(f"Round {i+1} : {accuracy:.2f}%")
print("\nGenerating Accuracy Graph...")

plot_accuracy(accuracy_history)

print("Accuracy Graph Saved Successfully!")