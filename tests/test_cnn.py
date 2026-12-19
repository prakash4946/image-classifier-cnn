import unittest

import numpy as np

from src.data import augment, generate_dataset, train_test_split
from src.model import ShapeCNN, conv2d, maxpool2x2, relu, softmax
from src.torch_model import HAS_TORCH


class TestLayers(unittest.TestCase):
    def test_conv_identity_filter(self):
        X = np.random.default_rng(0).normal(size=(2, 1, 5, 5))
        identity = np.zeros((1, 1, 3, 3))
        identity[0, 0, 1, 1] = 1.0
        out = conv2d(X, identity, np.zeros(1))
        np.testing.assert_allclose(out, X, atol=1e-10)

    def test_conv_output_shape(self):
        X = np.zeros((3, 1, 16, 16))
        out = conv2d(X, np.zeros((8, 1, 3, 3)), np.zeros(8))
        self.assertEqual(out.shape, (3, 8, 16, 16))

    def test_relu_and_pool(self):
        X = np.array([[[[1.0, -2.0], [3.0, 0.5]]]])
        self.assertEqual(maxpool2x2(relu(X))[0, 0, 0, 0], 3.0)

    def test_softmax_rows_sum_to_one(self):
        probs = softmax(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-10)


class TestDataAndModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X, y = generate_dataset(n_per_class=150, seed=11)
        cls.X_train, cls.y_train, cls.X_test, cls.y_test = train_test_split(X, y)
        X_aug, y_aug = augment(cls.X_train, cls.y_train)
        cls.cnn = ShapeCNN().fit_head(
            np.concatenate([cls.X_train, X_aug]),
            np.concatenate([cls.y_train, y_aug]),
            epochs=200,
        )

    def test_augmentation_preserves_labels_and_shape(self):
        X_aug, y_aug = augment(self.X_train, self.y_train)
        self.assertEqual(X_aug.shape, self.X_train.shape)
        np.testing.assert_array_equal(y_aug, self.y_train)

    def test_feature_dimension(self):
        feats = self.cnn.features(self.X_test[:5])
        self.assertEqual(feats.shape, (5, 8 * 4 * 4))

    def test_accuracy_well_above_chance(self):
        self.assertGreater(self.cnn.accuracy(self.X_test, self.y_test), 0.70)

    def test_training_loss_decreases(self):
        self.assertLess(self.cnn.loss_history[-1], self.cnn.loss_history[0])

    def test_torch_module_import_is_safe(self):
        # Whether or not torch exists, importing must not raise.
        self.assertIsInstance(HAS_TORCH, bool)


if __name__ == "__main__":
    unittest.main()
