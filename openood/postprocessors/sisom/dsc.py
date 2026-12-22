import torch
from tqdm import tqdm

from .layer_utils import energy_score, extract_states


class DSC:
    """Distance-based Surprise Coverage.

    Stores the neuron states of a set of training samples per class. A query
    is scored by the ratio between its distance to a reference sample of the
    same class and the distance of that reference sample to the closest
    sample of any other class.

    Args:
        net (nn.Module): classifier.
        sigmoid_alpha (dict): layer name -> sigmoid steepness, see
            ``layer_utils.extract_states``.
        num_ref_classes (int): only the first ``num_ref_classes`` classes are
            searched for the other-class distance. ``None`` uses all classes.
    """
    def __init__(self, net, sigmoid_alpha, num_ref_classes=None):
        self.net = net
        self.sigmoid_alpha = sigmoid_alpha
        self.num_ref_classes = num_ref_classes
        self.device = next(net.parameters()).device
        self.states = {}
        self.other_class_dist = {}

    def build(self, data_loader, progress=True):
        """Collect the neuron states of all samples in ``data_loader``."""
        states = {}
        for batch in tqdm(data_loader, desc='DSC build', disable=not progress):
            data = batch['data'].to(self.device)
            label = batch['label'].to(self.device)
            state, _ = extract_states(self.net, data, self.sigmoid_alpha)
            valid = torch.isfinite(state).all(dim=1)
            for s, c in zip(state[valid], label[valid].tolist()):
                states.setdefault(c, []).append(s)
        self.states = {c: torch.stack(s) for c, s in states.items()}
        self.other_class_dist = {}

    def _other_class_distance(self, label, index):
        """Distance of a stored sample to the closest other-class sample."""
        key = (label, index)
        if key not in self.other_class_dist:
            reference = self.states[label][index]
            dists = [
                torch.linalg.norm(reference - states, dim=1).min()
                for c, states in self.states.items() if c != label and (
                    self.num_ref_classes is None or c < self.num_ref_classes)
            ]
            self.other_class_dist[key] = float(torch.stack(dists).min())
        return self.other_class_dist[key]

    def score(self, data, label=None, nearest=True):
        """Compute distance ratio and energy for a batch.

        Args:
            data (torch.Tensor): input batch.
            label (torch.Tensor): class used to pick the reference samples.
                ``None`` uses the prediction of the classifier.
            nearest (bool): use the nearest same-class sample as reference.
                ``False`` uses the second nearest, which is required when the
                queries are themselves part of the stored samples.

        Returns:
            ratio (torch.Tensor): [batch_size], float64
            energy (torch.Tensor): [batch_size], float64
            pred (torch.Tensor): [batch_size], predicted classes
        """
        state, logits = extract_states(self.net, data, self.sigmoid_alpha)
        pred = logits.argmax(dim=1)
        if label is None:
            label = pred

        ratio = []
        for s, c in zip(state, label.tolist()):
            if c not in self.states:
                ratio.append(0.0)
                continue
            dist_a = torch.linalg.norm(s - self.states[c], dim=1)
            if nearest or len(dist_a) < 2:
                index = int(torch.argmin(dist_a))
            else:
                index = int(torch.topk(dist_a, 2, largest=False)[1][1])
            dist_b = self._other_class_distance(c, index)
            ratio.append(float(dist_a[index]) / dist_b if dist_b > 0 else 1e-6)

        ratio = torch.tensor(ratio, dtype=torch.float64)
        energy = energy_score(logits).double().cpu()
        return ratio, energy, pred.cpu()
