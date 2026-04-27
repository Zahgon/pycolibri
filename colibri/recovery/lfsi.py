import torch

class LFSI(torch.nn.Module):
    r"""
    Learned Filtered Spectral Initialization (LFSI).

    This layer implements the Learned Filtered Spectral Initialization method for estimating the optical field from coded measurements of a Coded Phase Imaging System.
    
    This algorithm approximates an initial guess of the optical field :math:`\mathbf{x}^{(0)}` by computing a filtered version of the leading eigenvector of the sensing matrix taking into account the measurements. For more information refer to: Learning spectral initialization for phase retrieval via deep neural networks https://doi.org/10.1364/AO.445085
        
    """
    def __init__(
            self, 
            max_iters:int , 
            filter: torch.Tensor = None,
            p: float = 0.6,
            k_size: int = 5, 
            sigma: float = 1.0, 
            train_filter: bool = False,
            dtype: torch.dtype = torch.float32,
            device: torch.device = torch.device("cpu")
        )->None:

        r"""
        Initializes the Filtered Spectral Initialization layer.

        Args:
            max_iters (int): The maximum number of iterations.
            filter (torch.Tensor, optional): The filter tensor. If None, a Gaussian kernel will be used. Default is None.
            p (float, optional): The percentage of the top values to keep. Default is 0.6.
            k_size (int, optional): The size of the Gaussian kernel. Default is 5.
            sigma (float, optional): The standard deviation of the Gaussian kernel. Default is 1.0.
            train_filter (bool, optional): If True, the filter will be trainable. Default is False.
            dtype (torch.dtype, optional): The data type of the filter tensor. Default is torch.float32.
            device (torch.device, optional): The device on which the filter tensor will be allocated. Default is CPU.

            Returns:
            None
        """
        super(LFSI, self).__init__()
        self.iter = max_iters
        self.p = p 


        if filter is None:
            filter = self.gaussian_kernel(size=k_size, sigma=sigma)
        self.filter = torch.nn.Parameter(filter, requires_grad=train_filter).unsqueeze(0).unsqueeze(0)
        self.filter = self.filter.to(dtype=dtype, device=device)

    def apply_filter(self, data: torch.Tensor, kernel: torch.Tensor)->torch.Tensor:
        pass

    def gaussian_kernel(self, size: int, sigma: float)->torch.Tensor:
        pass

    def get_ytr(self, y: torch.Tensor)->torch.Tensor:
        r"""

        This function generates a mask that keeps the top p% of the values of the input tensor.

        Args:
            y (torch.Tensor): The input tensor.
        
        Returns:
            torch.Tensor: The mask tensor
        """    
        pass

        
    def forward(self, inputs: torch.Tensor, optical_layer: torch.nn.Module)->torch.Tensor:
        r"""
        
        This function estimates the optical field from coded measurements of a Coded Phase Imaging System using the Filtered Spectral Initialization method.

        Args:
            inputs (torch.Tensor): The input tensor.
            optical_layer (torch.nn.Module): The optical layer that represents the Coded Phase Imaging System.
        
        Returns:
            torch.Tensor: The estimated optical field.
        """
        pass
    