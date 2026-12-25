"""
PyHealth dataset for the ChestX-ray14 dataset.

Dataset link:
    https://nihcc.app.box.com/v/ChestXray-NIHCC/folder/36938765345

Dataset paper: (please cite if you use this dataset)
    Xiaosong Wang, Yifan Peng, Le Lu, et al. "ChestX-ray8: Hospital-scale Chest
    X-ray Database and Benchmarks on Weakly-Supervised Classification and
    Localization of Common Thorax Diseases." 2017 IEEE Conference on Computer
    Vision and Pattern Recognition (CVPR), pp. 3462-3471.

Dataset paper link:
    https://arxiv.org/abs/1705.02315

Author:
    Eric Schrock (ejs9@illinois.edu)
"""
from functools import wraps
import hashlib
import logging
import os
from pathlib import Path
import requests
import tarfile
from typing import List, Optional

import pandas as pd

from pyhealth.datasets import BaseDataset
from pyhealth.processors import ImageProcessor
from pyhealth.tasks import ChestXray14MultilabelClassification
from pyhealth.utils import download_file

logger = logging.getLogger(__name__)

class ChestXray14Dataset(BaseDataset):
    """Dataset class for the NIH ChestX-ray14 dataset.

    Getting the data:
        - Source: https://nihcc.app.box.com/v/ChestXray-NIHCC (also mirrored at
          https://www.kaggle.com/datasets/nih-chest-xrays/data)
        - Access: open, no account needed.
        - Download: pass ``download=True`` (``partial=True`` fetches only the first
          of the 12 image archives).
        - ``root``: the folder holding ``Data_Entry_2017_v2020.csv`` and
          ``images/``.

    Reusing the image listing:
        Listing 112,120 images on a busy network drive is slow. Set the
        ``PYHEALTH_LISTING_CACHE`` environment variable to a folder to save the
        image file names there and read them back in later runs. Delete that
        folder after adding or removing images, or the saved names are stale.

    Attributes:
        root (str): Root directory of the raw data.
        dataset_name (str): Name of the dataset.
        config_path (str): Path to the configuration file.
        classes (List[str]): List of diseases that appear in the dataset.

    Examples:
        >>> from pyhealth.datasets import ChestXray14Dataset
        >>> dataset = ChestXray14Dataset(  # doctest: +SKIP
        ...     root="./chestxray14", download=True, partial=True
        ... )
        >>> dataset.stats()  # doctest: +SKIP
    """
    classes: List[str] = ["atelectasis", "cardiomegaly", "consolidation",
               "edema", "effusion", "emphysema",
               "fibrosis", "hernia", "infiltration",
               "mass", "nodule", "pleural_thickening",
               "pneumonia", "pneumothorax"]

    def __init__(self,
                 root: str = ".",
                 config_path: Optional[str] = str(Path(__file__).parent / "configs" / "chestxray14.yaml"),
                 download: bool = False,
                 partial: bool = False,
                 **kwargs) -> None:
        """Initializes the ChestX-ray14 dataset.

        Args:
            root (str): Root directory of the raw data. Defaults to the working directory.
            config_path (Optional[str]): Path to the configuration file. Defaults to "../configs/chestxray14.yaml"
            download (bool): Whether to download the dataset or use an existing copy. Defaults to False.
            partial (bool): Whether to download only a subset of the dataset (specifically, the first image archive). Defaults to False.

        Raises:
            ValueError: If the MD5 checksum check fails during the download.
            ValueError: If an unexpected number of images are downloaded.
            FileNotFoundError: If the dataset path does not exist.
            FileNotFoundError: If the dataset path does not contain 'Data_Entry_2017_v2020.csv'.
            FileNotFoundError: If the dataset path does not contain the 'images' directory.
            ValueError: If the dataset 'images' directory does not contain any PNG files.

        Example::
            >>> dataset = ChestXray14Dataset(root="./data")
        """
        self._label_path: str = os.path.join(root, "Data_Entry_2017_v2020.csv")
        self._image_path: str = os.path.join(root, "images")

        if download:
            self._download(root, partial)

        self._verify_data(root)
        self._index_data(root)

        super().__init__(
            root=root,
            tables=["chestxray14"],
            dataset_name="ChestX-ray14",
            config_path=config_path,
            **kwargs
        )

    @property
    def default_task(self) -> ChestXray14MultilabelClassification:
        """Returns the default task for this dataset.

        Returns:
            ChestXray14MultilabelClassification: The default classification task.

        Example::
            >>> dataset = ChestXray14Dataset()
            >>> task = dataset.default_task
        """
        return ChestXray14MultilabelClassification()

    @wraps(BaseDataset.set_task)
    def set_task(self, *args, **kwargs):
        input_processors = kwargs.get("input_processors", None)

        if input_processors is None:
            input_processors = {}

        if "image" not in input_processors:
            input_processors["image"] = ImageProcessor(mode='L')

        kwargs["input_processors"] = input_processors

        return super().set_task(*args, **kwargs)

    set_task.__doc__ = (
        f"{set_task.__doc__}\n"
        "        Note:\n"
        "            If no image processor is provided, a default grayscale `ImageProcessor(mode='L')` is injected. "
        "This is needed because the ChestX-ray14 dataset images do not all have the same number of channels, "
        "causing the default PyHealth image processor to fail."
    )

    def _download(self, root: str, partial: bool) -> None:
        """Downloads and verifies the ChestX-ray14 dataset files.

        This method performs the following steps:
        1. Downloads the label CSV file from the shared NIH Box folder.
        2. Downloads compressed image archives from static NIH Box links.
        3. Verifies the integrity of each downloaded file using its MD5 checksum.
        4. Extracts the image archives to the dataset directory.
        5. Removes the original compressed files after successful extraction.
        6. Validates that the expected number of images are present in the image directory.

        Args:
            root (str): Root directory of the raw data.
            partial (bool): Whether to download only a subset of the dataset (specifically, the first image archive).

        Raises:
            ValueError: If the MD5 checksum check fails during the download.
            ValueError: If an image tar file contains an unsafe path.
            ValueError: If an unexpected number of images are downloaded.
        """
        response = requests.get(
            url=(
                "https://nihcc.app.box.com/index.php"
                "?rm=box_download_shared_file"
                "&vanity_name=ChestXray-NIHCC"
                "&file_id=f_219760887468"
            ),
            allow_redirects=True,
            timeout=60,
        )
        response.raise_for_status()

        with open(self._label_path, "wb") as f:
            f.write(response.content)

        # https://nihcc.app.box.com/v/ChestXray-NIHCC/file/371647823217
        links = [
            'https://nihcc.box.com/shared/static/vfk49d74nhbxq3nqjg0900w5nvkorp5c.gz',
            'https://nihcc.box.com/shared/static/i28rlmbvmfjbl8p2n3ril0pptcmcu9d1.gz',
            'https://nihcc.box.com/shared/static/f1t00wrtdk94satdfb9olcolqx20z2jp.gz',
            'https://nihcc.box.com/shared/static/0aowwzs5lhjrceb3qp67ahp0rd1l1etg.gz',
            'https://nihcc.box.com/shared/static/v5e3goj22zr6h8tzualxfsqlqaygfbsn.gz',
            'https://nihcc.box.com/shared/static/asi7ikud9jwnkrnkj99jnpfkjdes7l6l.gz',
            'https://nihcc.box.com/shared/static/jn1b4mw4n6lnh74ovmcjb8y48h8xj07n.gz',
            'https://nihcc.box.com/shared/static/tvpxmn7qyrgl0w8wfh9kqfjskv6nmm1j.gz',
            'https://nihcc.box.com/shared/static/upyy3ml7qdumlgk2rfcvlb9k6gvqq2pj.gz',
            'https://nihcc.box.com/shared/static/l6nilvfa9cg3s28tqv1qc1olm3gnz54p.gz',
            'https://nihcc.box.com/shared/static/hhq8fkdgvcari67vfhs7ppg2w6ni4jze.gz',
            'https://nihcc.box.com/shared/static/ioqwiy20ihqwyr8pf4c24eazhh281pbu.gz'
        ]

        # https://nihcc.app.box.com/v/ChestXray-NIHCC/file/249502714403
        md5_checksums = [
            'fe8ed0a6961412fddcbb3603c11b3698',
            'ab07a2d7cbe6f65ddd97b4ed7bde10bf',
            '2301d03bde4c246388bad3876965d574',
            '9f1b7f5aae01b13f4bc8e2c44a4b8ef6',
            '1861f3cd0ef7734df8104f2b0309023b',
            '456b53a8b351afd92a35bc41444c58c8',
            '1075121ea20a137b87f290d6a4a5965e',
            'b61f34cec3aa69f295fbb593cbd9d443',
            '442a3caa61ae9b64e61c561294d1e183',
            '09ec81c4c31e32858ad8cf965c494b74',
            '499aefc67207a5a97692424cf5dbeed5',
            'dc9fda1757c2de0032b63347a7d2895c'
        ]

        if partial:
            links = links[:1]
            md5_checksums = md5_checksums[:1]

        for idx, link in enumerate(links):
            fn = os.path.join(root, f"images_{idx+1:02d}.tar.gz")

            logger.info(f'Downloading {fn}...')
            download_file(link, fn)

            logger.info(f"Checking MD5 checksum for {fn}...")
            with open(fn, "rb") as f:
                file_md5 = hashlib.file_digest(f, "md5").hexdigest()

            if file_md5 != md5_checksums[idx]:
                msg = "Invalid MD5 checksum!"
                logger.error(msg)
                raise ValueError(msg)

            logger.info(f"Extracting {fn}...")
            with tarfile.open(fn, 'r:gz') as tar:
                def is_within_directory(directory, target):
                    abs_directory = os.path.abspath(directory)
                    abs_target = os.path.abspath(target)
                    return os.path.commonpath([abs_directory]) == os.path.commonpath([abs_directory, abs_target])

                for member in tar.getmembers():
                    member_path = os.path.join(root, member.name)
                    if not is_within_directory(root, member_path):
                        msg = f"Unsafe path detected in tar file: '{member.name}'!"
                        logger.error(msg)
                        raise ValueError(msg)

                tar.extractall(path=root, filter="data")

            logger.info(f"Deleting {fn}...")
            os.remove(fn)

        num_images = len([f for f in os.listdir(self._image_path) if os.path.isfile(os.path.join(self._image_path, f))])
        num_images_expected = 4999 if partial else 112120
        if num_images != num_images_expected:
            msg = f"Expected {num_images_expected} images but found {num_images}!"
            logger.error(msg)
            raise ValueError(msg)

        logger.info("Download complete")

    def _verify_data(self, root: str) -> None:
        """Verifies the presence and structure of the dataset directory.

        Checks for the existence of the dataset root path, the CSV file containing
        image labels, the image directory, and at least one PNG image file.

        This method ensures that the dataset has been properly downloaded and extracted
        before any further processing.

        Args:
            root (str): Root directory of the raw data.

        Raises:
            FileNotFoundError: If the dataset path does not exist.
            FileNotFoundError: If the dataset path does not contain 'Data_Entry_2017_v2020.csv'.
            FileNotFoundError: If the dataset path does not contain the 'images' directory.
            ValueError: If the dataset 'images' directory does not contain any PNG files.
        """
        if not os.path.exists(root):
            msg = "Dataset path does not exist!"
            logger.error(msg)
            raise FileNotFoundError(msg)

        if not os.path.isfile(self._label_path):
            msg = "Dataset path must contain 'Data_Entry_2017_v2020.csv'!"
            logger.error(msg)
            raise FileNotFoundError(msg)

        if not os.path.exists(self._image_path):
            msg = "Dataset path must contain an 'images' directory!"
            logger.error(msg)
            raise FileNotFoundError(msg)

        if os.environ.get("PYHEALTH_LISTING_CACHE"):
            has_images = bool(self._image_names())
        else:
            has_images = bool(list(Path(self._image_path).glob("*.png")))
        if not has_images:
            msg = "Dataset 'images' directory must contain PNG files!"
            logger.error(msg)
            raise ValueError(msg)

    def _image_names(self) -> set:
        """Names of the PNG files in the image folder.

        Listing 112,120 files on a busy network drive can take an hour, and every
        dataset construction needs it. When ``PYHEALTH_LISTING_CACHE`` names a
        folder, the names are saved there once and read back afterwards.
        """
        folder = os.environ.get("PYHEALTH_LISTING_CACHE")
        cached = None
        if folder:
            key = hashlib.sha256(self._image_path.encode()).hexdigest()[:16]
            cached = Path(folder) / f"{key}.txt"
            if cached.exists():
                return set(cached.read_text().splitlines())
        # scandir reads each entry's type with the listing; a stat per file takes
        # over half an hour for the 112,120 images on a network drive
        with os.scandir(self._image_path) as entries:
            names = {e.name for e in entries if e.name.endswith(".png") and e.is_file()}
        if cached is not None and names:
            cached.parent.mkdir(parents=True, exist_ok=True)
            pending = cached.with_suffix(f".{os.getpid()}.tmp")
            pending.write_text("\n".join(sorted(names)))
            os.replace(pending, cached)
        return names

    def _index_data(self, root: str) -> pd.DataFrame:
        """Parses and indexes metadata for all available images in the dataset.

        Args:
            root (str): Root directory of the raw data.

        Returns:
            pd.DataFrame: Table of image paths and metadata.

        Raises:
            FileNotFoundError: If the label CSV file does not exist.
            ValueError: If no matching image files are found in the CSV.
        """
        df = pd.read_csv(self._label_path)
        df = df[df["Image Index"].isin(self._image_names())]

        for _class in self.classes:
            df[_class] = df['Finding Labels'].str.contains(_class, case=False).astype(int)

        df.drop(columns=["Finding Labels"], inplace=True)
        df.rename(columns={'Image Index': 'path',
                           'Follow-up #': 'visit_id',
                           'Patient ID': 'patient_id',
                           'Patient Age': 'patient_age',
                           'Patient Sex': 'patient_sex',
                           'View Position': 'view_position',
                           'OriginalImage[Width': 'original_image_width',
                           'Height]': 'original_image_height',
                           'OriginalImagePixelSpacing[x': 'original_image_pixel_spacing_x',
                           'y]': 'original_image_pixel_spacing_y'}, inplace=True)
        df['path'] = df['path'].apply(lambda p: os.path.join(self._image_path, p))
        # leave an up-to-date index alone: the root may be a shared copy of the data
        index_path = os.path.join(root, "chestxray14-metadata-pyhealth.csv")
        text = df.to_csv(index=False)
        current = None
        if os.path.exists(index_path):
            with open(index_path, newline="") as file:
                current = file.read()
        if current != text:
            with open(index_path, "w", newline="") as file:
                file.write(text)

        return df
