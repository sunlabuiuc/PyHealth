"""Regenerate the synthetic NHANES accelerometer XPORT fixture.

Run this script from the repo root. It implements only the numeric SAS XPORT V5 records
needed by the fixture. (see: https://support.sas.com/techsup/technote/ts140.pdf)
"""

from pathlib import Path
from struct import pack_into


class _NumericXportV5:
    _RECORD_WIDTH = 80
    _NUMBER_WIDTH = 8
    _DESCRIPTOR_WIDTH = 140  # SAS XPORT V5 NAMESTR record size

    @staticmethod
    def header(kind: str, fields: str = "0" * 30) -> bytes:
        return f"HEADER RECORD*******{kind:8}HEADER RECORD!!!!!!!{fields}  ".encode(
            "ascii"
        )

    @classmethod
    def pad_records(cls, data: bytes) -> bytes:
        return data + b" " * (-len(data) % cls._RECORD_WIDTH)

    @classmethod
    def descriptor(cls, name: str, index: int) -> bytes:
        """Write the NAMESTR fields at their SAS-defined byte offsets."""

        descriptor = bytearray(cls._DESCRIPTOR_WIDTH)
        numeric_type = 1  # SAS type code for a numeric column
        column_number = index + 1  # SAS numbers columns starting at 1
        row_offset = index * cls._NUMBER_WIDTH

        pack_into(">h", descriptor, 0, numeric_type)
        pack_into(">h", descriptor, 4, cls._NUMBER_WIDTH)
        pack_into(">h", descriptor, 6, column_number)
        pack_into("8s", descriptor, 8, name.encode("ascii").ljust(8))
        pack_into(">i", descriptor, 84, row_offset)

        # Unused text fields are filled with spaces
        descriptor[16:56] = b" " * 40  # label
        descriptor[56:64] = b" " * 8  # output format name
        descriptor[72:80] = b" " * 8  # input format name
        return bytes(descriptor)

    @classmethod
    def ibm_number(cls, value: int) -> bytes:
        """Encode the fixture's small nonnegative integers as IBM floats."""

        if value == 0:
            return bytes(cls._NUMBER_WIDTH)

        # IBM floats store a base-16 exponent (bias 64) and a 56-bit fraction
        exponent = (value.bit_length() + 3) // 4
        fraction = value << (56 - 4 * exponent)
        return bytes([64 + exponent]) + fraction.to_bytes(7, "big")

    @classmethod
    def encode(cls, columns: dict[str, tuple[int, ...]]) -> bytes:
        timestamp = "01JAN00:00:00:00"
        metadata = f"{'6.06':8}{'':32}{timestamp}"
        # XPORT stores each identifier in an eight-byte, space-padded slot
        library_metadata = f"{'SAS':8}{'SAS':8}{'SASLIB':8}{metadata}".encode("ascii")
        member_metadata = f"{'SAS':8}{'PAXRAW_C':8}{'SASDATA':8}{metadata}".encode(
            "ascii"
        )
        modified = cls.pad_records(timestamp.encode("ascii"))
        names = b"".join(
            cls.descriptor(name, index) for index, name in enumerate(columns)
        )
        observations = b"".join(
            cls.ibm_number(value)
            for row in zip(*columns.values(), strict=True)
            for value in row
        )
        member_metadata_size = len(member_metadata) + len(modified)
        member_layout = (
            f"{'0' * 15}"  # unused leading digits
            f"{member_metadata_size:05d}"  # member metadata and modification record
            f"{'0' * 5}"  # unused digits between the sizes
            f"{cls._DESCRIPTOR_WIDTH:05d}"  # size of one NAMESTR column descriptor
        )
        namestr_layout = (
            f"{'0' * 6}"  # unused leading digits
            f"{len(columns):04d}"  # number of column descriptors
            f"{'0' * 20}"  # unused trailing digits
        )
        return b"".join(
            (
                cls.header("LIBRARY"),
                library_metadata,
                modified,
                cls.header("MEMBER", member_layout),
                cls.header("DSCRPTR"),
                member_metadata,
                modified,
                cls.header("NAMESTR", namestr_layout),
                cls.pad_records(names),
                cls.header("OBS"),
                cls.pad_records(observations),
            )
        )


if __name__ == "__main__":
    columns = {
        "SEQN": (101, 101, 101, 202, 303, 404),
        "PAXN": (1, 2, 4, 1, 1, 1),
        "PAXDAY": (7, 7, 1, 2, 3, 4),
        "PAXHOUR": (23, 23, 0, 8, 12, 15),
        "PAXMINUT": (58, 59, 1, 20, 35, 0),
        "PAXINTEN": (12, 0, 0, 45, 90, 60),
        "PAXSTAT": (1, 1, 2, 1, 1, 1),
        "PAXCAL": (1, 2, 1, 1, 2, 1),
    }
    Path(__file__).with_name("accelerometer_data.xpt").write_bytes(
        _NumericXportV5.encode(columns)
    )
