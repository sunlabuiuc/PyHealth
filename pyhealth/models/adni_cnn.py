import torch
import torch.nn as nn
import numpy as np
from pyhealth.models import BaseModel
from monai.transforms import GaussianSmooth

class ADNICNN(BaseModel):
    """3D CNN for CN, MCI, and AD classification from T1-weighted brain MRI. Implements backbone architecture of Liu et al. (2019) without optional age encoding.

    Paper: Sheng Liu, Chhavi Yadav, Carlos Fernandez-Granda, Narges Razavian. "On the design of convolutional neural networks for automatic detection of Alzheimer's disease." Machine Learning for Health Workshop, NeurIPS 2019, PMLR 116:184–201. arXiv:1911.03740.

    Architecture (k=kernel size, c=channels, p=padding, d=dilation, f=widening factor, s=stride):
        Block 1: Conv3D (k=1,c=4*f,p=0,s=1,d=1) -> InstanceNorm3D -> ReLU -> MaxPool3D (k=3,s=2)
        Block 2: Conv3D (k=3,c=32*f,p=0,s=1,d=1) -> InstanceNorm3D -> ReLU -> MaxPool3D (k=3,s=2)
        Block 3: Conv3D (k=5,c=64*f,p=2,s=1,d=2) -> InstanceNorm3D -> ReLU -> MaxPool3D (k=3,s=2)
        Block 4: Conv3D (k=3,c=64*f,p=1,s=1,d=2) -> InstanceNorm3D -> ReLU -> MaxPool3D (k=5,s=2)
        FC1: Linear (64*f -> 1024)
        FC2: Linear (1024 -> num_classes)
        softmax


    This model works with PyTorch DataLoader whose batches are dicts containing 'feature_key' (a B x C x D x H x W
    tensor) and 'label_key' (B integer labels).

    Args:
        dataset: the dataset to train the model
        in_channels: number of input channels of the MRI volume.
        widening_factor: channel multiplier f.
        crop: model input image dimensions after cropping. The scans will be cropped to shape crop x crop x crop.
        num_classes: number of output classes
        feature_key: batch key holding the image tensor
        label_key: batch key holding the integer label

    Examples:
        >>> import torch
        >>> from pyhealth.models import ADNICNN
        >>> model = ADNICNN(widening_factor=1, feature_key="nifti").eval()
        >>> batch = {key: torch.rand(2, 1, 96, 96, 96),'label': torch.tensor([0,2])}
        >>> model(**batch)["y_prob"].shape
        torch.Size([2, 3]
    """

    def __init__(self,
                 dataset=None,
                 in_channels:int = 1,
                 widening_factor:int = 8,
                 crop:int = 96,
                 num_classes:int = 3,
                 feature_key:str = "image",
                 label_key:str = "label",):
        super().__init__(dataset=dataset)

        if not self.feature_keys:
            self.feature_keys = [feature_key]
        if not self.label_keys:
            self.label_keys = [label_key]
        # self.mode = "multiclass"
        self.crop = crop

        f = widening_factor
        output_size = self.label_processor.output_size() if dataset is not None else num_classes

        def block(k, k_pool, p, d, c_in, c_out):
            block_layer = [nn.Conv3d(c_in, c_out, k, stride=1, padding=p, dilation=d),
                           nn.InstanceNorm3d(c_out, affine=True),
                           nn.ReLU(inplace=True),
                           nn.MaxPool3d(k_pool,2)
                           ]
            return block_layer

        self.model = nn.Sequential(
            *block(1, 3, 0, 1, in_channels, 4 * f),
            *block(3, 3, 0, 2, 4 * f, 32 * f),
            *block(5, 3, 2, 2, 32 * f, 64 * f),
            *block(3, 5, 1, 2, 64 * f, 64 * f),
            nn.Flatten(),
            nn.Linear(64*f, 1024),
            nn.Linear(1024, output_size)
        )

        self.loss_fn = nn.CrossEntropyLoss()

    @property
    def mode(self) -> str:
        return 'multiclass'

    def preprocess(self, x):
        """Clean, augment and crop a batch of MRI data. If training, applies Gaussian Blur and random crop."""
        x = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)

        scan_list = []

        for scan in x:
            if self.training:
                sigma = np.random.uniform(0.0, 1.5)
                if sigma > 1e-3:
                    scan = GaussianSmooth(sigma=sigma, approx='sampled')(scan)

            _, input_x, input_y, input_z = scan.shape

            if self.training:  # random crop
                x = np.random.randint(0, input_x - self.crop + 1)
                y = np.random.randint(0, input_y - self.crop + 1)
                z = np.random.randint(0, input_z - self.crop + 1)
            else:
                x = (input_x - self.crop) // 2
                y = (input_y - self.crop) // 2
                z = (input_z - self.crop) // 2

            scan_list.append(scan[:, x:x + self.crop, y:y + self.crop, z:z + self.crop])
        return torch.stack(scan_list)

    def forward(self, **kwargs) -> dict:
        """PyHealth forward pass"""
        x = kwargs[self.feature_keys[0]].to(self.device,non_blocking=True)
        x = self.preprocess(x)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            logits = self.model(x)
        logits = logits.float()

        y_true = kwargs[self.label_keys[0]].to(self.device).long()
        loss = self.loss_fn(logits, y_true)
        y_prob = torch.softmax(logits, dim=1)
        return {"loss": loss, "y_prob": y_prob, "y_true": y_true, "logit": logits}
