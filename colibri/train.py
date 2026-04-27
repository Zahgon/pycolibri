import torch
import time
from tqdm import tqdm


class Training:
    """
    Class for training a neural network model.
    """

    def __init__(
        self,
        model,
        train_loader,
        optimizer = None,
        loss_func = {"MSE": torch.nn.MSELoss()},
        losses_weights = [1.0],
        metrics = {},
        regularizers = {},
        regularizers_optics_mo = {},
        regularization_optics_weights_mo = {},
        regularizers_optics_ce = {},
        regularization_optics_weights_ce = {},
        regularization_weights = {},
        schedulers=[],
        callbacks=[],
        device="cpu",
    ):
        """
        Args:
            model (torch.nn.Module): Neural network model.
            train_loader (torch.utils.data.DataLoader): Training data loader.
            optimizer (torch.optim): Optimizer.
            loss_func (dict): Dictionary of loss functions, format: {"name_loss":function}.
            losses_weights (list): List of weights for each loss function.
            metrics (dict): Dictionary of metrics, format: {"name_metric":function}.
            regularizers (dict): Dictionary of regularizers, format: {"name_regularizer":function}.
            regularization_weights (list): List of weights for each regularizer.
            schedulers (list): List of learning rate schedulers.
            callbacks (list): List of callbacks.
            regularizers_optics(dict): Dictionary of regularizers for optics, format: {"name_regularizer":function}.
            device (str): Device to use for training.
        """
        self.model = model
        self.train_loader = train_loader
        self.loss_func = loss_func
        self.losses_weights = losses_weights

        if optimizer is None:
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        self.optimizer = optimizer
        self.metrics = metrics
        self.regularizers = regularizers
        self.regularizers_optics_mo = regularizers_optics_mo
        self.regularization_weights = regularization_weights
        self.regularization_optics_weights_mo = regularization_optics_weights_mo
        self.regularizers_optics_ce = regularizers_optics_ce
        self.regularization_optics_weights_ce = regularization_optics_weights_ce
        self.schedulers = schedulers
        self.callbacks = callbacks
        self.device = device

    def train_one_epoch(self, freq=1, steps_per_epoch=None, tq=None):
        """
        Train model for one epoch.

        Args:
            freq (int): Frequency for printing training progress.
            steps_per_epoch (int): Number of steps per epoch.
        Returns:
            dict: Dictionary of loss values.
        """
        pass

    def reg_decoder(self, verbose=False):
        """
        Weight regularization for one epoch.
        """
        pass

    def reg_optics_ce(self, x=None, verbose=False):
        pass

    def reg_optics_mo(self, x=None, verbose=False):
        pass

    def fit(self, n_epochs, verbose_reg=True, freq=1, steps_per_epoch=None):
        """
        Train model

        Args:
            n_epochs (int): Number of epochs.
            freq (int): Frequency for printing training progress.
            steps_per_epoch (int): Number of steps per epoch.
        Returns:
            dict: Dictionary of loss values.
        """
        pass
