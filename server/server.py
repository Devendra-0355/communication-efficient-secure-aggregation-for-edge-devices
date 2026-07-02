import copy


class Server:

    def __init__(self, model):

        self.global_model = copy.deepcopy(model)

        self.client_updates = []

    def receive_update(self, model_update):

        self.client_updates.append(model_update)

    def aggregate(self):

        if len(self.client_updates) == 0:
            return

        global_weights = copy.deepcopy(self.client_updates[0])

        for key in global_weights.keys():

            for i in range(1, len(self.client_updates)):

                global_weights[key] += self.client_updates[i][key]

            global_weights[key] = global_weights[key] / len(self.client_updates)

        self.global_model.load_state_dict(global_weights)

        self.client_updates = []