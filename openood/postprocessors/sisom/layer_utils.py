import torch


def energy_score(logits):
    """Negative free energy of the logits (lower means more ID-like)."""
    return -torch.logsumexp(logits, dim=1)


def kl_gradient(activation, logits):
    """Gradient of KL(uniform || softmax(logits)) w.r.t.

    a layer activation.

    Follows https://github.com/deeplearning-wisc/gradnorm_ood.
    """
    targets = torch.ones_like(logits) / logits.shape[-1]
    loss = torch.sum(-targets * torch.log_softmax(logits, dim=-1), dim=-1)
    return torch.autograd.grad(loss.sum(), activation, retain_graph=True)[0]


def extract_states(net, data, sigmoid_alpha):
    """Compute the gradient-weighted neuron states used by SISOM.

    For every selected layer the channel-wise mean activation is multiplied
    with the channel-wise mean KL gradient and squashed by a sigmoid whose
    steepness is given per layer.

    Args:
        net (nn.Module): classifier whose sub-modules are named as the keys
            of ``sigmoid_alpha`` (e.g. ``layer1`` or ``avgpool`` of a ResNet).
        data (torch.Tensor): input batch.
        sigmoid_alpha (dict): layer name -> sigmoid steepness. The states of
            the layers are concatenated in the order of this dict.

    Returns:
        states (torch.Tensor): [batch_size, num_neurons]
        logits (torch.Tensor): [batch_size, num_classes]
    """
    outputs = {}

    def save_output(name):
        def hook(module, inputs, output):
            outputs[name] = output

        return hook

    hooks = []
    for name in sigmoid_alpha:
        if not hasattr(net, name):
            raise ValueError(f'The network has no sub-module named {name}.')
        hooks.append(
            getattr(net, name).register_forward_hook(save_output(name)))

    try:
        with torch.enable_grad():
            logits = net(data)
            states = []
            for name, alpha in sigmoid_alpha.items():
                output = outputs[name]
                grad = kl_gradient(output, logits)
                state = output.mean((2, 3)) * grad.mean((2, 3))
                states.append(1 / (1 + torch.exp(-alpha * state)))
    finally:
        for hook in hooks:
            hook.remove()

    return torch.cat(states, dim=1).detach(), logits.detach()
