import torch

from colibri.optics import SPC, SD_CASSI
from colibri.optics.functional import forward_spc
from .core import Solver


class L2L2SolverSDCASSI(Solver):
    r"""
        Solver for the SPC acquisition model.

        This module provides a closed-form solution to the following optimization problem:

        .. math::

            \min_{\textbf{X}} \|\textbf{Y} - \textbf{H}\textbf{X}\|_2^2 + \rho\|\textbf{X} - \tilde{\textbf{X}}\|_2^2

        where:
            - :math:`\textbf{X}` is the signal (tensor) to be recovered,
            - :math:`\textbf{Y}` is the observed measurement tensor,
            - :math:`\textbf{H}` is the sensing matrix,
            - :math:`\rho` is the regularization parameter.

        In the context of the SD-CASSI (Spatial-Domain Coded Aperture Snapshot Spectral Imaging) acquisition model,
        :math:`\textbf{X}` is a 3D tensor of shape :math:`(L, M, N)`, where:
            - :math:`L` is the number of spectral channels,
            - :math:`M` and :math:`N` are the spatial dimensions (height and width).

        Here, :math:`\textbf{X}` is vectorized along the spatial dimensions, assuming that the sensing matrix
        :math:`\textbf{H}` is broadcasted across the spectral channels.

        The closed-form solution to the optimization problem is:

        .. math::
            \hat{\textbf{X}} = (\textbf{H}^\top\textbf{H} + \rho \textbf{I})^{-1} \textbf{H}^\top \textbf{Y}

        This implementation follows the fast and efficient computational strategy described in:

        *Fast matrix inversion in compressive spectral imaging based on a tensorial representation*,
        Journal of Electronic Imaging, 33(1), 013034.
        https://doi.org/10.1117/1.JEI.33.1.013034

        Please cite this publication if you use this code in your research.
    """

    def __init__(self, y, acquisition_model: SD_CASSI):
        r"""
        Args:
            y (torch.Tensor): Input tensor with shape (B, K, M, N + L - 1)
            acquisition_model (SD_CASSI): Acquisition model
        """

        super(L2L2SolverSDCASSI, self).__init__(y, acquisition_model)

        self.acquisition_model = acquisition_model
        self.ca = acquisition_model.learnable_optics[0]
        self.Hty = acquisition_model(y, type_calculation="backward")
        self.P = self.computeP(acquisition_model.L)
        self.Q = self.computeQ(acquisition_model.L)

    def solve(self, xtilde, rho):
        pass

    def computeP(self, L):
        """
        Compute the matrix P that follows the equation (5) from the paper.
        Args:
            L (int): Integer, number of spectral bands.
        Returns:
            torch.Tensor: Matrix P with shape (S, S, M, N + L - 1)
        """
        pass

    def computeQ(self, L):
        """
        Compute the matrix Q that follows the equation (9) from the paper.
        Args:
            L (int): Integer, number of spectral bands.
        Returns:
            torch.Tensor: Matrix Q with shape (L, L, M, N)
        """
        pass

    def IMVM(self, y, P=None):
        """
        Compute the tensor matrix vector multiplication of P and y following the equation (7) from the paper.
        Args:
            y (torch.Tensor): Input tensor with shape (b, S, M, N + L - 1)
            P (torch.Tensor): Tensor P with shape (S, S, M, N + L - 1)
        Returns:
            torch.Tensor: Output tensor with shape (b, S, M, N + L - 1)
        """
        pass

    def IMVMS(self, x, Q=None):
        """
        Compute the tensor matrix vector multiplication of Q and x following the equation (11) from the paper.
        """
        pass

    def ComputePinv(self, rho, P=None):
        """
        Compute the inverse of the tensor (rhoI + P) following the subsection 6.1 from the paper.
        """
        pass

    def ComputeQinv(self, rho, Q=None):
        """
        Compute the inverse of the tensor (rhoI + Q) following the subsection 6.2 from the paper.
        """
        pass
