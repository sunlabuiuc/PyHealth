import unittest
import torch
import torch.nn as nn
from pyhealth.interpret.methods.basic_gradient import BasicGradientSaliencyMaps
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for testing
import matplotlib.pyplot as plt

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 1, kernel_size=3, padding=1)
        self.fc = nn.Linear(1024, 2)  # 32x32 -> 1024

    def forward(self, **kwargs):
        x = kwargs['image']
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return {'y_prob': torch.softmax(x, dim=1)}

class TestBasicGradient(unittest.TestCase):
    """Test basic gradient saliency methods with batch inputs."""

    def setUp(self):
        """Set up a sample model for testing."""
        self.model = SimpleCNN()
        self.model.eval()  # Set model to evaluation mode

    def test_gradient_saliency_map_basic(self):
        """Test basic saliency map computation with batch input."""
        # Create a single batch
        batch = {
            'image': torch.randn(2, 3, 32, 32),
            'disease': torch.randint(0, 2, (2,))
        }
        
        saliency = BasicGradientSaliencyMaps(self.model, input_batch=batch)
        
        # Get saliency maps
        batch_maps = saliency.get_gradient_saliency_maps()
        
        # Should have batch maps
        self.assertIsNotNone(batch_maps)
        self.assertEqual(len(batch_maps), 1)
        
        batch_result = batch_maps[0]
        
        # Check if all expected keys are present
        self.assertIn('saliency', batch_result)
        self.assertIn('image', batch_result)
        self.assertIn('label', batch_result)
        
        # Check shapes
        saliency_map = batch_result['saliency']
        self.assertEqual(saliency_map.shape[0], 2)  # Batch size
        self.assertEqual(len(saliency_map.shape), 3)  # [batch_size, height, width] after max over channels
        self.assertEqual(saliency_map.shape[1:], (32, 32))  # Height and width should match input
        
        # Check that saliency values are non-negative (due to abs())
        self.assertTrue(torch.all(saliency_map >= 0))
        
        # Check that gradients were computed (non-zero saliency)
        self.assertTrue(torch.any(saliency_map > 0))

    def test_input_batch_with_list(self):
        """Test saliency map computation with list input."""
        # Create batch as list
        images = torch.randn(2, 3, 32, 32)
        labels = torch.randint(0, 2, (2,))
        batch = [images, labels]
        
        saliency = BasicGradientSaliencyMaps(self.model, input_batch=batch)
        batch_maps = saliency.get_gradient_saliency_maps()
        
        self.assertIsNotNone(batch_maps)
        self.assertEqual(len(batch_maps), 1)
        batch_result = batch_maps[0]
        self.assertIn('saliency', batch_result)
        self.assertEqual(batch_result['saliency'].shape[0], 2)

    def test_input_batch_with_tensor(self):
        """Test saliency map computation with tensor input."""
        # Create batch as single tensor
        batch = torch.randn(2, 3, 32, 32)
        
        saliency = BasicGradientSaliencyMaps(self.model, input_batch=batch)
        batch_maps = saliency.get_gradient_saliency_maps()
        
        self.assertIsNotNone(batch_maps)
        self.assertEqual(len(batch_maps), 1)
        batch_result = batch_maps[0]
        self.assertIn('saliency', batch_result)
        self.assertEqual(batch_result['saliency'].shape[0], 2)

    def test_custom_keys(self):
        """Test saliency map computation with custom key names."""
        # Create batch with different key names
        batch = {
            'x_ray': torch.randn(2, 3, 32, 32),
            'condition': torch.randint(0, 2, (2,))
        }
        
        saliency = BasicGradientSaliencyMaps(
            self.model, 
            input_batch=batch,
            image_key='x_ray', 
            label_key='condition'
        )
        batch_maps = saliency.get_gradient_saliency_maps()
        
        self.assertIsNotNone(batch_maps)
        self.assertEqual(len(batch_maps), 1)
        batch_result = batch_maps[0]
        self.assertEqual(batch_result['saliency'].shape[0], 2)

    def test_attribute_method(self):
        """Test the attribute method from BaseInterpreter interface."""
        batch = {
            'image': torch.randn(2, 3, 32, 32),
            'disease': torch.randint(0, 2, (2,))
        }
        
        saliency = BasicGradientSaliencyMaps(self.model, input_batch=batch)
        
        # Test attribute method
        attributions = saliency.attribute(**batch)
        
        # Check that attributions is a dictionary
        self.assertIsInstance(attributions, dict)
        
        # Check that it contains the image key
        self.assertIn('image', attributions)
        
        # Check the shape of attributions
        attr_map = attributions['image']
        self.assertEqual(attr_map.shape[0], 2)  # Batch size
        self.assertEqual(len(attr_map.shape), 3)  # [batch_size, height, width]
        self.assertEqual(attr_map.shape[1:], (32, 32))  # Height and width
        
        # Check that attribution values are non-negative
        self.assertTrue(torch.all(attr_map >= 0))
        
        # Check that gradients were computed (non-zero attributions)
        self.assertTrue(torch.any(attr_map > 0))

    def test_attribute_method_callable(self):
        """Test that the class can be called directly via __call__ method."""
        batch = {
            'image': torch.randn(2, 3, 32, 32),
            'disease': torch.randint(0, 2, (2,))
        }
        
        saliency = BasicGradientSaliencyMaps(self.model, input_batch=batch)
        
        # Test calling the object directly (should invoke attribute via __call__)
        attributions = saliency(**batch)
        
        # Verify it returns proper attributions
        self.assertIsInstance(attributions, dict)
        self.assertIn('image', attributions)
        self.assertEqual(attributions['image'].shape[0], 2)

    def test_visualization(self):
        """Test visualization method."""
        batch = {
            'image': torch.randn(2, 3, 32, 32),
            'disease': torch.randint(0, 2, (2,))
        }
        
        saliency = BasicGradientSaliencyMaps(self.model, input_batch=batch)
        
        # Test that the method can be called without errors
        try:
            fig = plt.figure()
            saliency.visualize_saliency_map(
                plt, 
                image_index=0,
                title="Test", 
                id2label={0: "Class 0", 1: "Class 1"}
            )
            plt.close(fig)
        except Exception as e:
            self.fail(f"Visualization method raised an exception: {e}")
    
    def test_visualization_imagenet_normalized_input_not_darkened(self):
        """ImageNet-normalized RGB (max ~2.6) must not be rescaled as if 0-255."""
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        images = (torch.rand(2, 3, 32, 32) - mean) / std
        self.assertGreater(images.max().item(), 1.0)
        self.assertLess(images.max().item(), 255.0)
        batch = {'image': images, 'disease': torch.randint(0, 2, (2,))}

        saliency = BasicGradientSaliencyMaps(self.model, input_batch=batch)
        fig = plt.figure()
        saliency.visualize_saliency_map(plt, image_index=0)
        shown = plt.gca().images[0].get_array()
        self.assertAlmostEqual(float(shown.max()), 1.0, places=3)
        plt.close(fig)

    def test_visualization_with_different_indices(self):
        """Test visualization with different image indices."""
        batch = {
            'image': torch.randn(4, 3, 32, 32),
            'disease': torch.randint(0, 2, (4,))
        }
        
        saliency = BasicGradientSaliencyMaps(self.model, input_batch=batch)
        
        # Test visualization of different images
        for idx in [0, 1, 2]:
            try:
                fig = plt.figure()
                saliency.visualize_saliency_map(
                    plt, 
                    image_index=idx,
                    title=f"Test Image {idx}"
                )
                plt.close(fig)
            except Exception as e:
                self.fail(f"Visualization for index {idx} raised an exception: {e}")
    
    def test_invalid_input_type_raises_error(self):
        """Test that invalid input type raises error."""
        with self.assertRaises(ValueError):
            BasicGradientSaliencyMaps(self.model, input_batch="invalid")
    
    def test_invalid_image_index_raises_error(self):
        """Test that invalid image index raises error."""
        batch = {
            'image': torch.randn(2, 3, 32, 32),
            'disease': torch.randint(0, 2, (2,))
        }
        
        saliency = BasicGradientSaliencyMaps(self.model, input_batch=batch)
        
        with self.assertRaises((IndexError, ValueError)):
            saliency.visualize_saliency_map(plt, image_index=5)  # Out of range
    
    def test_optional_input_batch(self):
        """Test initialization without input_batch."""
        # Should be able to create instance without input_batch
        saliency = BasicGradientSaliencyMaps(self.model, input_batch=None)
        
        # Batch_saliency_maps should be empty
        self.assertEqual(len(saliency.Batch_saliency_maps), 0)
        
        # Should be able to use attribute method
        batch = {
            'image': torch.randn(2, 3, 32, 32),
            'disease': torch.randint(0, 2, (2,))
        }
        attributions = saliency.attribute(**batch)
        
        # Verify attributions returned
        self.assertIsInstance(attributions, dict)
        self.assertIn('image', attributions)
        
        # Batch_saliency_maps should still be empty (save_to_batch=False by default)
        self.assertEqual(len(saliency.Batch_saliency_maps), 0)
    
    def test_attribute_with_save_to_batch(self):
        """Test attribute method with save_to_batch=True."""
        # Create instance without input_batch
        saliency = BasicGradientSaliencyMaps(self.model, input_batch=None)
        
        batch = {
            'image': torch.randn(2, 3, 32, 32),
            'disease': torch.randint(0, 2, (2,))
        }
        
        # Call attribute with save_to_batch=True
        attributions = saliency.attribute(save_to_batch=True, **batch)
        
        # Verify attributions returned
        self.assertIsInstance(attributions, dict)
        self.assertIn('image', attributions)
        
        # Verify results saved to Batch_saliency_maps
        self.assertEqual(len(saliency.Batch_saliency_maps), 1)
        
        batch_result = saliency.Batch_saliency_maps[0]
        self.assertIn('saliency', batch_result)
        self.assertIn('image', batch_result)
        self.assertIn('label', batch_result)
        
        # Verify shapes match
        self.assertEqual(batch_result['saliency'].shape[0], 2)
        self.assertEqual(attributions['image'].shape, batch_result['saliency'].shape)
    
    def test_visualize_without_input_batch_raises_error(self):
        """Test that visualize_saliency_map raises error when input_batch is None."""
        saliency = BasicGradientSaliencyMaps(self.model, input_batch=None)
        
        with self.assertRaises(ValueError) as context:
            saliency.visualize_saliency_map(plt, image_index=0)
        
        self.assertIn("no input_batch", str(context.exception))
    
if __name__ == "__main__":
    unittest.main()
