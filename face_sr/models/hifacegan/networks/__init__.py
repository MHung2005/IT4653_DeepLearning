"""HiFaceGAN network components.

Adapted from Face-Renovation's ``models/networks`` package.  The original
``find_network_using_name`` helper is preserved, but module lookup now uses
this package's own name instead of the upstream top-level ``models`` package.
"""

from . import util
from .base_network import BaseNetwork
from .discriminator import *  # noqa: F401,F403
from .encoder import *  # noqa: F401,F403
from .generator import *  # noqa: F401,F403
from .loss import *  # noqa: F401,F403


def find_network_using_name(target_network_name, filename):
    target_class_name = target_network_name + filename
    module_name = f"{__package__}.{filename}"
    network = util.find_class_in_module(target_class_name, module_name)

    assert issubclass(network, BaseNetwork), (
        f"Class {network} should be a subclass of BaseNetwork"
    )
    return network
