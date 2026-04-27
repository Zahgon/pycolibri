import torch

from .transforms import DCT2D


class Sparsity(torch.nn.Module):
    r"""
        Sparsity prior 
        
        .. math::
        
            g(\mathbf{x}) = \| \transform \textbf{x}\|_1
        
        where :math:`\transform` is the sparsity basis and :math:`\textbf{x}` is the input tensor.

    """
    def __init__(self, basis=None):
        r"""
        Args:
            basis (str): Basis function. 'dct', 'None'. Default is None.
        """
        super(Sparsity, self).__init__()

        if basis == 'dct':
            self.transform = DCT2D()
        else:
            self.transform = None

    def forward(self, x):
        r"""
        Compute sparsity term.

        Args:
            x (torch.Tensor): Input tensor.
        
        Returns:
            torch.Tensor: Sparsity term.
        """
        pass
    
    def prox(self, x, _lambda, type="soft"):
        r"""
        Compute proximal operator of the sparsity term.

        Args:
            x (torch.Tensor): Input tensor.
            _lambda (float): Regularization parameter.
            type (str): String, it can be "soft" or "hard".
        
        Returns:
            torch.Tensor: Proximal operator of the sparsity term.
        """
        pass
        
    def transform(self, x):
        
        pass
    
    def inverse(self, x):
        
        pass
        
        
    

    

