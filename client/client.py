import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class Client:

    def __init__(self, client_id, model, dataset):
        self.client_id = client_id
        self.model = copy.deepcopy(model)
        self.dataset = dataset

    def train(self, epochs, batch_size, learning_rate):

        train_loader = DataLoader(
            self.dataset,
            batch_size=batch_size,
            shuffle=True
        )

        criterion = nn.CrossEntropyLoss()

        optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=learning_rate
        )

        self.model.train()

        for epoch in range(epochs):

            for images, labels in train_loader:

                optimizer.zero_grad()

                outputs = self.model(images)

                loss = criterion(outputs, labels)

                loss.backward()

                optimizer.step()

        return self.model.state_dict()

    def set_model(self, model):
        self.model = copy.deepcopy(model)