pyhealth.datasets.DSADataset
============================

Overview
--------

The UCI `Daily and Sports Activities <https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities>`_
dataset (Altun, Barshan and Tuncel, 2010): 8 subjects perform 19 activities
while wearing five inertial units (torso, right arm, left arm, right leg, left
leg), each with a 3-axis accelerometer, gyroscope and magnetometer sampled at
25 Hz. Every subject-activity recording is cut into 60 five-second segments,
giving 9,120 segment files of 125 x 45 values. All five units record the same
moment, so the segments of different sensors are paired; this is what IPD
transfer learning (:class:`~pyhealth.models.IPDTransfer`) uses.

Access is open (CC BY 4.0). Pass ``download=True`` to fetch the 160 MB archive,
or point ``root`` at a folder containing the ``a01`` ... ``a19`` activity
folders (directly or under ``data/``). Each subject is a patient; each segment
is an event of the ``segments`` table.

Source: `UCI Machine Learning Repository <https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities>`_

API Reference
-------------

.. autoclass:: pyhealth.datasets.DSADataset
    :members:
    :undoc-members:
    :show-inheritance:
