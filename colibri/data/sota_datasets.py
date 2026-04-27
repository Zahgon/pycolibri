import requests
import zipfile
import os
import numpy as np
import PIL.Image as Image
import torch


class CaveDataset():
    r"""

    Class to handle the CAVE dataset.

    The CAVE dataset is a database of multispectral images that were used to emulate the GAP camera. The images are of a wide variety of real-world materials and objects.

    URL: https://www.cs.columbia.edu/CAVE/databases/multispectral/
    """
    def __init__(self, path: str, download: bool = True, url : str ='https://cave.cs.columbia.edu/old/databases/multispectral/zip/complete_ms_data.zip'):
        self.url = url
        self.tmp_name = 'cave_dataset'
        self.path = os.path.join(path, self.tmp_name)
        self.num_channels = 31
        if download:
            self.download()

    def download(self):
        r"""
        Downloads the dataset from the specified URL and extracts it to the specified path.
        """
        pass

    def get_list_paths(self):
        r"""
        Returns a list of cave filenames in the given path.

        Args:
            path (str): The path to the directory containing the cave files.
        Returns:
            list: A list of cave filenames.
        """
        pass

    def load_item(self, filename: str) -> dict:
        r"""
        Load a sample from the CAVE dataset.
        Args:
            filename (str): The filename of the sample.
        Returns:
            dict: A dictionary containing the input and output data of the sample.
        """
        pass
