import math

import numpy as np
import torch


def radius_graph_selection(feats,
                           labels,
                           subset_size,
                           radius,
                           num_classes,
                           device,
                           batch_size=500):
    """Class-balanced greedy selection of representative samples.

    For every class a directed graph is built in which two samples are
    connected if their feature distance is below ``radius``. Samples are then
    picked greedily by the number of not yet covered neighbours, as proposed
    for ProbCover (Yehuda et al., NeurIPS 2022).

    Args:
        feats (torch.Tensor): [num_samples, feature_dim]
        labels (torch.Tensor): [num_samples]
        subset_size (int): total number of samples to select.
        radius (float): distance below which two samples are connected.
        num_classes (int): number of classes, defines the quota per class.
        device (torch.device): device used for the distance computation.
        batch_size (int): number of source samples per distance computation.

    Returns:
        np.ndarray: indices of the selected samples. Fewer than
            ``subset_size`` if a class is fully covered before its quota is
            reached.
    """
    quota = math.ceil(subset_size / num_classes)
    selected = []
    for label in torch.unique(labels):
        indices = (labels == label).nonzero().flatten()
        class_feats = feats[indices].to(device)

        sources, targets = [], []
        for start in range(0, len(class_feats), batch_size):
            batch = class_feats[start:start + batch_size]
            source, target = (torch.cdist(batch, class_feats) <
                              radius).nonzero().T
            sources.append(source.cpu() + start)
            targets.append(target.cpu())
        sources = torch.cat(sources).numpy()
        targets = torch.cat(targets).numpy()

        for _ in range(quota):
            degrees = np.bincount(sources, minlength=len(indices))
            pick = degrees.argmax()
            if degrees[pick] == 0:
                # every sample of the class is already covered
                break
            covered = targets[sources == pick]
            keep = ~np.isin(targets, covered)
            sources, targets = sources[keep], targets[keep]
            selected.append(int(indices[pick]))

    return np.array(selected)
