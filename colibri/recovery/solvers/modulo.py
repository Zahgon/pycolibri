import torch

from colibri.optics import Modulo
from colibri.optics.functional import modulo
from colibri.optics.utils import BaseOpticsLayer
from .core import Solver

import torch.nn.functional as F
import torch_dct as dct


center_modulo = lambda x, t: modulo(x  + t/2, t) - t/2

class L2L2SolverModulo(Solver):
    r"""
        Solver for the Modulo acquisition model.

        It describes the closed-form solution of the optimization problem.

        .. math::
                
                    \min_{\mathbf{x}} \frac{1}{2}|| \mathcal{M}_{t}( \Delta \mathbf{y} ) -  \Delta \mathbf{x}  ||_2^2 + \rho||\mathbf{x} - \tilde{\mathbf{x}}||_2^2
    
        where :math:`\mathbf{x}` is the tensor to be recovered, :math:`\mathbf{y}` is the input tensor, and :math:`\mathcal{M}_{t}` is the modulo operator with threshold :math:`t`.

        The solution of the optimization problem is given by:
        
        .. math::        
                \hat{\mathbf{x}}_{mn+n} = \mathcal{D}^{-1} \Bigg(                  
                \frac{ \mathcal{D}(  \Delta^{\top} \mathcal{M}_{t}(\Delta \mathbf{y} ) + (\rho/2)\tilde{\mathbf{x}} )_{mn+n} }
                { 2(2 + \rho/4 - \cos(\pi m /M)  - \cos(\pi n /N) ) }  \Bigg) 

        where :math:`\mathcal{D}` is the 2D Discrete Cosine Transform, :math:`\Delta` is the discrete gradient operator. When the parameter :math:`\rho` is set to zero, the problem can be interpreted as the discretization of the Poisson's equation with Neumann boundary conditions.
 
    """

    def __init__(self, y, acquisition_model: Modulo):
        r"""

        Args:
            y (torch.Tensor): Input tensor with shape (B, L, M, N)
            acquisition_model (Modulo): Acquisition model

        """
        
        threshold = acquisition_model.threshold

        Mdx_y = F.pad( center_modulo(torch.diff(y, 1, dim=-1), threshold), (1, 0), mode='constant')
        Mdy_y = F.pad( center_modulo(torch.diff(y, 1, dim=-2), threshold), (0, 0, 1, 0), mode='constant')

        DTMDy =  - ( torch.diff(F.pad(Mdx_y, (0, 1)), 1, dim=-1) + torch.diff(F.pad(Mdy_y, (0,0, 0, 1)), 1, dim=-2) )

        self.DTMDy = DTMDy
        self.threshold = threshold

    def solve(self, xtilde, rho, normalize=True):

        pass
