import unittest
from src.model_training import train_model, split_data

class TestModelTraining(unittest.TestCase):

    def setUp(self):
        self.data = {
            'feature1': [1, 2, 3, 4, 5],
            'feature2': [5, 4, 3, 2, 1],
            'target': [0, 1, 0, 1, 0]
        }
        self.features = ['feature1', 'feature2']
        self.target = 'target'

    def test_split_data(self):
        train_features, test_features, train_target, test_target = split_data(self.data, self.features, self.target)
        self.assertEqual(len(train_features), 4)
        self.assertEqual(len(test_features), 1)

    def test_train_model(self):
        model = train_model(self.data, self.features, self.target)
        self.assertIsNotNone(model)

if __name__ == '__main__':
    unittest.main()