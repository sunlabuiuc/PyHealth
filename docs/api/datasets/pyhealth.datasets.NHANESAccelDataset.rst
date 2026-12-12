pyhealth.datasets.NHANESAccelDataset
====================================

Overview
--------

Hip accelerometer data from the NHANES 2003-2004 and 2005-2006 cycles,
joined with demographics, BMI and the NCHS 2019 public-use linked mortality
files, as used by MotionAge to predict 5-year mortality from wearable
activity. Participants wore an ActiGraph monitor for 7 days, which recorded
one activity count per minute.

All files are public. Download ``DEMO_C``/``DEMO_D``, ``BMX_C``/``BMX_D`` and
``PAXRAW_C``/``PAXRAW_D`` (``.xpt``, or the zipped ``.xpt``) from the NHANES
site, and ``NHANES_2003_2004_MORT_2019_PUBLIC.dat`` and
``NHANES_2005_2006_MORT_2019_PUBLIC.dat`` from the NCHS linked mortality page,
into one folder, and pass it as ``root``.

On first use the dataset finds non-wear time with the Choi et al. (2011)
algorithm and writes three tables under ``root/nhanes_accel/``: one
``demographics`` event and one ``mortality`` event per participant, and one
``activity`` event per 5-minute epoch with its mean counts and how many of
its minutes were worn.

Source: `NHANES <https://wwwn.cdc.gov/nchs/nhanes/>`_ and the
`NCHS linked mortality files
<https://www.cdc.gov/nchs/data-linkage/mortality-public.htm>`_.
Paper: Song, Yin, et al., `MotionAge: A Deep Learning Framework for
Biological Age Prediction from Wearable Activity
<https://openreview.net/pdf?id=xGw1o9acWa>`_.

API Reference
-------------

.. autoclass:: pyhealth.datasets.NHANESAccelDataset
    :members:
    :undoc-members:
    :show-inheritance:
