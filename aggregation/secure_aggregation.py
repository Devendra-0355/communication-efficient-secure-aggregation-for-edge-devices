import copy
import torch


class SecureAggregator:

    def __init__(self):
        self.client_masks = []

    def generate_mask(self, model_update):

        mask = {}

        for key in model_update.keys():
            mask[key] = torch.randn_like(model_update[key])

        return mask

    def mask_update(self, model_update, mask):

        masked = copy.deepcopy(model_update)

        for key in masked.keys():
            masked[key] += mask[key]

        return masked

    def unmask_aggregate(self, aggregated_update, masks):

        result = copy.deepcopy(aggregated_update)

        for key in result.keys():

            total_mask = torch.zeros_like(result[key])

            for mask in masks:
                total_mask += mask[key]

            total_mask /= len(masks)

            result[key] -= total_mask

        return result