from pyhealth.models.adni_cnn import ADNICNN
from pyhealth.models import BaseModel
import torch
import unittest

def mock_batch(n=2, size=96, key='image'):
    batch = {
        key: torch.rand(n, 1, size, size, size),
        'label': torch.tensor([0,2,1,0][:n])
    }
    return batch

class TestAdniCNN(unittest.TestCase):

    # Test model instantiation
    def test_model_instantiation(self):
        model = ADNICNN(
            in_channels=1, widening_factor=2, num_classes=3, feature_key="nifti"
        )
        linear_layers = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
        self.assertIsInstance(model, BaseModel)
        self.assertEqual(model.feature_keys, ['nifti'])
        self.assertEqual(model.label_keys, ['label'])
        self.assertEqual(model.mode, 'multiclass')
        self.assertEqual(linear_layers[0].in_features, 128)
        self.assertEqual(linear_layers[-1].out_features,3)

    # Test forward pass
    def test_forward_pass(self):
        model = ADNICNN(in_channels=1, widening_factor=1).eval()
        with torch.no_grad():
            out = model(**mock_batch())
        self.assertEqual(set(out), {'loss', 'y_prob', 'y_true', 'logit'})
        self.assertEqual(out['loss'].dim(),0)

    # Test output shapes
    def test_output_shapes(self):
        model = ADNICNN(in_channels=1, widening_factor=1).eval()
        with torch.no_grad():
            out = model(**mock_batch(n=2))
        self.assertEqual(tuple(out['logit'].shape),(2,3))
        self.assertEqual(tuple(out['y_prob'].shape),(2,3))
        self.assertEqual(out['y_true'].tolist(), [0,2])

    # Test gradient computation
    def test_gradient_computation(self):
        model = ADNICNN(in_channels=1, widening_factor=1).train()
        model.zero_grad()
        model(**mock_batch(n=1))['loss'].backward()

        for name, param in model.named_parameters():
            if name == '_dummy_param':
                continue
            else:
                self.assertIsNotNone(param.grad)
                self.assertTrue(torch.isfinite(param.grad).all())
                self.assertTrue(param.grad.abs().sum() > 0)

if __name__ == "__main__":
    unittest.main()