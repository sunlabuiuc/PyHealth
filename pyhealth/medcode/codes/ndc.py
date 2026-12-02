from pyhealth.medcode.inner_map import InnerMap


class NDC(InnerMap):
    """National Drug Code.

    Examples:
        >>> NDC.standardize("0527-0512-10")
        '00527051210'
    """

    def __init__(self, **kwargs):
        super(NDC, self).__init__(vocabulary="NDC", **kwargs)

    @staticmethod
    def standardize(code: str) -> str:
        """Convert a supported hyphenated NDC to its zero-padded key.

        Args:
            code: A product or package NDC.

        Returns:
            The 9-digit product key or 11-digit package key for supported
            layouts. All other inputs are returned as supplied.

        Examples:
            >>> NDC.standardize("0002-0800")
            '000020800'
        """
        if not isinstance(code, str) or "-" not in code:
            return code

        segments = code.strip().split("-")
        widths = tuple(len(segment) for segment in segments)
        valid_widths = (
            (4, 4),
            (5, 3),
            (5, 4),
            (4, 4, 2),
            (5, 3, 2),
            (5, 4, 1),
            (5, 4, 2),
        )
        if widths not in valid_widths or not all(
            segment.isascii() and segment.isdigit() for segment in segments
        ):
            return code

        target_widths = (5, 4) if len(segments) == 2 else (5, 4, 2)
        return "".join(
            segment.zfill(width) for segment, width in zip(segments, target_widths)
        )


if __name__ == "__main__":
    code_sys = NDC(refresh_cache=True)
    code_sys.stat()
    print("00527051210" in code_sys)
    print(code_sys.lookup("00527051210"))
    print(code_sys.get_ancestors("00527051210"))
    print(code_sys.get_descendants("00527051210"))
