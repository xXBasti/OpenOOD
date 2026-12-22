from itertools import product
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from .base_postprocessor import BasePostprocessor
from .info import num_classes_dict
from .sisom.dsc import DSC
from .sisom.subset_selection import radius_graph_selection


class SisomPostprocessor(BasePostprocessor):
    """SISOM and SISOM-E.

    Scores a sample by the ratio between its distance to a same-class
    training sample and the distance of that training sample to the closest
    sample of another class, measured in a gradient-weighted neuron space.
    The ratio can be blended with the energy score.

    The configs ``sisom.yml`` and ``sisom_e.yml`` hold one block of
    hyperparameters per ID dataset under ``dataset_args``:

        selection: how the stored training samples are chosen:
            ``radius_graph`` (class-balanced greedy cover), ``random``
            (random subset) or ``full`` (whole training set).
        build_ratio: fraction of the training set to store.
        graph_radius: radius used by ``radius_graph``.
        energy_weight: weight of the energy score in the final score.
            ``null`` uses the distance ratio only, ``auto`` uses the mean
            distance ratio of the stored samples.
        sigmoid_alpha: layer name -> sigmoid steepness of the neuron states.
        sigmoid_search: optional grid (layer name -> list of values). If
            given, the combination with the lowest mean distance ratio on the
            stored samples replaces ``sigmoid_alpha``.
    """
    def __init__(self, config):
        super().__init__(config)
        self.args = self.config.postprocessor.postprocessor_args
        dataset = self.config.dataset.name
        if dataset not in self.args.dataset_args:
            raise ValueError(
                f'No SISOM hyperparameters are configured for {dataset}. '
                'Please add a block to dataset_args in the config.')
        self.dataset_args = self.args.dataset_args[dataset]
        self.num_classes = num_classes_dict[dataset]

    def setup(self, net: nn.Module, id_loader_dict, ood_loader_dict):
        # the given loader may be shuffled, so the training set is always
        # read in its original order
        train_loader = id_loader_dict['train']
        loader_kwargs = {
            'batch_size': train_loader.batch_size,
            'shuffle': False,
            'num_workers': train_loader.num_workers
        }
        train_set = train_loader.dataset
        indices = self.select_subset(net, DataLoader(train_set,
                                                     **loader_kwargs))
        loader = DataLoader(Subset(train_set, indices), **loader_kwargs)

        sigmoid_alpha = dict(self.dataset_args.sigmoid_alpha)
        sigmoid_search = self.dataset_args.get('sigmoid_search', None)
        if sigmoid_search:
            sigmoid_alpha = self.search_sigmoid_alpha(net, loader,
                                                      dict(sigmoid_search))

        self.dsc = DSC(net, sigmoid_alpha, self.args.num_ref_classes)
        self.dsc.build(loader)
        ratio, energy = self.train_statistics(self.dsc, loader)
        self.ratio_mean, self.ratio_std = ratio.mean(), ratio.std()
        self.energy_mean, self.energy_std = energy.mean(), energy.std()

        self.energy_weight = self.dataset_args.energy_weight
        if self.energy_weight == 'auto':
            self.energy_weight = float(self.ratio_mean.clamp(0, 1))

    def select_subset(self, net, train_loader):
        """Choose the training samples that are stored for the scoring."""
        num_samples = len(train_loader.dataset)
        subset_size = int(self.dataset_args.build_ratio * num_samples)
        selection = self.dataset_args.selection
        if selection == 'full':
            return list(range(num_samples))
        if selection == 'random':
            generator = torch.Generator().manual_seed(0)
            return torch.randperm(num_samples,
                                  generator=generator)[:subset_size].tolist()
        if selection == 'radius_graph':
            device = next(net.parameters()).device
            feats, labels = [], []
            with torch.no_grad():
                for batch in tqdm(train_loader, desc='SISOM features'):
                    _, feat = net(batch['data'].to(device),
                                  return_feature=True)
                    feats.append(feat.cpu())
                    labels.append(batch['label'])
            return radius_graph_selection(torch.cat(feats), torch.cat(labels),
                                          subset_size,
                                          self.dataset_args.graph_radius,
                                          self.num_classes, device).tolist()
        raise ValueError(f'Unknown selection {selection}.')

    @staticmethod
    def train_statistics(dsc, loader):
        """Distance ratio and energy of the stored samples.

        The stored samples are their own nearest neighbours, so the second
        nearest same-class sample is used as reference.
        """
        ratios, energies = [], []
        for batch in tqdm(loader, desc='SISOM statistics'):
            ratio, energy, _ = dsc.score(batch['data'].to(dsc.device),
                                         batch['label'],
                                         nearest=False)
            ratios.append(ratio)
            energies.append(energy)
        return torch.cat(ratios), torch.cat(energies)

    def search_sigmoid_alpha(self, net, loader, grid):
        """Pick the sigmoid steepness with the lowest mean distance ratio."""
        best_alpha, best_mean = None, float('inf')
        for values in product(*grid.values()):
            sigmoid_alpha = dict(zip(grid.keys(), values))
            dsc = DSC(net, sigmoid_alpha, self.args.num_ref_classes)
            dsc.build(loader, progress=False)
            ratio, _ = self.train_statistics(dsc, loader)
            if ratio.mean() < best_mean:
                best_alpha, best_mean = sigmoid_alpha, ratio.mean()
        return best_alpha

    def postprocess(self, net: nn.Module, data: Any):
        ratio, energy, pred = self.dsc.score(
            data, nearest=self.args.nearest_reference)
        score = (ratio - self.ratio_mean) / self.ratio_std
        if self.energy_weight is not None:
            energy = (energy - self.energy_mean) / self.energy_std
            score = self.energy_weight * energy + (1 -
                                                   self.energy_weight) * score
        return pred, -score
