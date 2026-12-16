import unittest
import sys
import os
from pyhealth.tokenizer import Tokenizer

token_space = ['A01A', 'A02A', 'A02B', 'A02X', 'A03A', 'A03B', 'A03C', 'A03D', 'A03E', \
          'A03F', 'A04A', 'A05A', 'A05B', 'A05C', 'A06A', 'A07A', 'A07B', 'A07C', \
          'A07D', 'A07E', 'A07F', 'A07X', 'A08A', 'A09A', 'A10A', 'A10B', 'A10X', \
          'A11A', 'A11B', 'A11C', 'A11D', 'A11E', 'A11G', 'A11H', 'A11J', 'A12A', \
          'A12B', 'A12C', 'A13A', 'A14A', 'A14B', 'A16A']


class Test1D(unittest.TestCase):
    def setUp(self):
        self.tokenizer = Tokenizer(tokens=token_space, special_tokens=["<pad>", "<unk>"])
    
    def test_voc_size(self):
        self.assertEqual(
            self.tokenizer.get_vocabulary_size(),
            44,
            msg="get_vocabulary_size function failed"
        )
    
    def test_encode(self):
        tokens = ['A03C', 'A03D', 'A03E', 'A03F', 'A04A', 'A05A', 'A05B', 'B035', 'C129']
        indices = self.tokenizer.convert_tokens_to_indices(tokens)
        self.assertEqual(
            indices,
            [8, 9, 10, 11, 12, 13, 14, 1, 1],
            msg="convert_tokens_to_indices function failed"
        )

    def test_decode(self):
        indices = [0, 1, 2, 3, 4, 5]
        tokens = self.tokenizer.convert_indices_to_tokens(indices)
        self.assertEqual(
            tokens,
            ['<pad>', '<unk>', 'A01A', 'A02A', 'A02B', 'A02X'],
            msg="convert_indices_to_tokens function failed"
        )


class Test2D(unittest.TestCase):
    def setUp(self):
        self.tokenizer = Tokenizer(tokens=token_space, special_tokens=["<pad>", "<unk>"])

    def test_encode(self):
        tokens = [
            ['A03C', 'A03D', 'A03E', 'A03F'],
            ['A04A', 'B035', 'C129']
        ]

        self.assertEqual(
            self.tokenizer.batch_encode_2d(tokens),
            [[8, 9, 10, 11], [12, 1, 1, 0]],
            msg="batch_encode_2d function failed"
        )        

        self.assertEqual(
            self.tokenizer.batch_encode_2d(tokens, padding=False),
            [[8, 9, 10, 11], [12, 1, 1]],
            msg="batch_encode_2d function - set padding failed"
        )   

        self.assertEqual(
            self.tokenizer.batch_encode_2d(tokens, max_length=3),
            [[9, 10, 11], [12, 1, 1]],
            msg="batch_encode_2d function - set max length failed"
        )

    def test_encode_empty_batch(self):
        # An empty batch has nothing to pad: it used to raise
        # ValueError: max() iterable argument is empty.
        self.assertEqual(
            self.tokenizer.batch_encode_2d([]),
            [],
            msg="batch_encode_2d function - empty batch failed",
        )
        self.assertEqual(
            self.tokenizer.batch_encode_2d([], padding=False),
            [],
            msg="batch_encode_2d function - empty batch without padding failed",
        )
        # A visit with no codes pads to all-<pad>, like any short sequence.
        self.assertEqual(
            self.tokenizer.batch_encode_2d([[], ["A01A"]]),
            [[0], [2]],
            msg="batch_encode_2d function - empty sequence failed",
        )

    def test_encode_max_length_zero(self):
        # max_length=0 keeps zero tokens. tokens[-0:] is tokens[0:], the
        # whole list, because -0 == 0, so this used to return everything.
        self.assertEqual(
            self.tokenizer.batch_encode_2d(
                [["A03C", "A03D"]], max_length=0, padding=False
            ),
            [[]],
            msg="batch_encode_2d function - max_length=0 failed",
        )
        self.assertEqual(
            self.tokenizer.batch_encode_2d([["A03C", "A03D"]], max_length=0),
            [[]],
            msg="batch_encode_2d function - max_length=0 with padding failed",
        )

    def test_decode(self):
        indices = [
            [8, 9, 10, 11],
            [12, 1, 1, 0]
        ]

        self.assertEqual(
            self.tokenizer.batch_decode_2d(indices),
            [['A03C', 'A03D', 'A03E', 'A03F'], ['A04A', '<unk>', '<unk>']],
            msg="batch_decode_2d function failed"
        )   

        self.assertEqual(
            self.tokenizer.batch_decode_2d(indices, padding=True),
            [['A03C', 'A03D', 'A03E', 'A03F'], ['A04A', '<unk>', '<unk>', '<pad>']],
            msg="batch_decode_2d function - set padding failed"
        )


class Test3D(unittest.TestCase):
    def setUp(self):
        self.tokenizer = Tokenizer(tokens=token_space, special_tokens=["<pad>", "<unk>"])

    def test_encode(self):
        tokens = [
            [
                ['A03C', 'A03D', 'A03E', 'A03F'],
                ['A08A', 'A09A'],
            ],
            [
                ['A04A', 'B035', 'C129'],
            ]
        ]

        self.assertEqual(
            self.tokenizer.batch_encode_3d(tokens),
            [[[8, 9, 10, 11], [24, 25, 0, 0]], [[12, 1, 1, 0], [0, 0, 0, 0]]],
            msg="batch_encode_3d function failed"
        )

        self.assertEqual(
            self.tokenizer.batch_encode_3d(tokens, padding=(False, True)),
            [[[8, 9, 10, 11], [24, 25, 0, 0]], [[12, 1, 1, 0]]],
            msg="batch_encode_3d function (no padding on the first dimension) failed"
        )

        self.assertEqual(
            self.tokenizer.batch_encode_3d(tokens, padding=(True, False)),
            [[[8, 9, 10, 11], [24, 25]], [[12, 1, 1], [0]]],
            msg="batch_encode_3d function (no padding on the second dimension) failed"
        )

        self.assertEqual(
            self.tokenizer.batch_encode_3d(tokens, padding=(False, False)),
            [[[8, 9, 10, 11], [24, 25]], [[12, 1, 1]]],
            msg="batch_encode_3d function (no padding on both dimension) failed"
        )

        self.assertEqual(
            self.tokenizer.batch_encode_3d(tokens, max_length=(2,2)),
            [[[10, 11], [24, 25]], [[1, 1], [0, 0]]],
            msg="batch_encode_3d function (truncation) failed"
        )

    def test_encode_empty_batch(self):
        # An empty batch has nothing to pad: it used to raise
        # ValueError: max() iterable argument is empty.
        self.assertEqual(
            self.tokenizer.batch_encode_3d([]),
            [],
            msg="batch_encode_3d function - empty batch failed",
        )
        self.assertEqual(
            self.tokenizer.batch_encode_3d([], padding=(False, False)),
            [],
            msg="batch_encode_3d function - empty batch without padding failed",
        )

    def test_encode_zero_visit_patient(self):
        # A patient with zero visits is legitimate EHR input (e.g. no
        # recorded visits in the window). With visit-count padding off,
        # the patient stays empty; with it on, the patient is padded like
        # any short patient, and batch_decode_3d drops the all-<pad> visit.
        self.assertEqual(
            self.tokenizer.batch_encode_3d(
                [[], [["A03C"]]], padding=(False, True)
            ),
            [[], [[8]]],
            msg="batch_encode_3d function - zero-visit patient failed",
        )
        self.assertEqual(
            self.tokenizer.batch_encode_3d(
                [[], [["A03C"]]], padding=(False, False)
            ),
            [[], [[8]]],
            msg="batch_encode_3d function - zero-visit patient without padding failed",
        )
        self.assertEqual(
            self.tokenizer.batch_encode_3d([[], [["A03C"]]]),
            [[[0]], [[8]]],
            msg="batch_encode_3d function - zero-visit patient with padding failed",
        )
        self.assertEqual(
            self.tokenizer.batch_decode_3d([[[0]], [[8]]]),
            [[], [["A03C"]]],
            msg="batch_decode_3d function - phantom all-pad visit failed",
        )

    def test_encode_max_length_zero(self):
        # max_length=0 keeps zero visits / zero tokens. tokens[-0:] is
        # tokens[0:], the whole list, because -0 == 0, so this used to
        # return everything untruncated.
        self.assertEqual(
            self.tokenizer.batch_encode_3d(
                [[["A01A", "A02A"], ["A03C"]]],
                max_length=(0, 2),
                padding=(False, False),
            ),
            [[]],
            msg="batch_encode_3d function - max_length=(0, 2) failed",
        )
        self.assertEqual(
            self.tokenizer.batch_encode_3d(
                [[["A01A", "A02A"], ["A03C"]]],
                max_length=(2, 0),
                padding=(False, False),
            ),
            [[[], []]],
            msg="batch_encode_3d function - max_length=(2, 0) failed",
        )

    def test_decode(self):
        indices = [
            [
                [8, 9, 10, 11], 
                [24, 25, 0, 0]
            ], 
            [
                [12, 1, 1, 0], 
                [0, 0, 0, 0]
            ]
        ]

        self.assertEqual(
            self.tokenizer.batch_decode_3d(indices),
            [[['A03C', 'A03D', 'A03E', 'A03F'], ['A08A', 'A09A']], [['A04A', '<unk>', '<unk>']]],
            msg="batch_decode_3d function failed"
        )

        self.assertEqual(
            self.tokenizer.batch_decode_3d(indices, padding=True),
            [[['A03C', 'A03D', 'A03E', 'A03F'], ['A08A', 'A09A', '<pad>', '<pad>']], [['A04A', '<unk>', '<unk>', '<pad>'], ['<pad>', '<pad>', '<pad>', '<pad>']]],            
            msg="batch_decode_3d function - set padding failed"
        )


if __name__ == "__main__":
    unittest.main()
