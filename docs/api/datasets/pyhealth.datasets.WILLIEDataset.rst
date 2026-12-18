pyhealth.datasets.WILLIEDataset
===============================

WILLIE wound benchmark: AZH and Medetec photos with a five-class wound label
(diabetic, pressure, surgical, venous, no wound) and FUSeg foot-ulcer photos
with binary wound masks, harmonised by the WILLIE paper
(`arXiv:2610.05341 <https://arxiv.org/abs/2610.05341>`_). The loader reads the
public manifests and, optionally, the published 5-fold cross-validation split.

The images are not redistributed. Download ``data.tar.gz`` and the manifests
from `Hugging Face <https://huggingface.co/datasets/QianGroup/willie-benchmark>`_,
unpack them in a checkout of the
`WILLIE repository <https://github.com/Qian-Group-HRI/Willie>`_ and pass that
directory as ``root``. FUSeg is distributed under the FUSeg challenge
data-use agreement; AZH and Medetec keep their original terms.

Use it with :class:`~pyhealth.tasks.WILLIEClassification` or
:class:`~pyhealth.tasks.WILLIESegmentation`, and with
:class:`~pyhealth.models.WILLIEMini`.

.. autoclass:: pyhealth.datasets.WILLIEDataset
    :members:
    :undoc-members:
    :show-inheritance:
