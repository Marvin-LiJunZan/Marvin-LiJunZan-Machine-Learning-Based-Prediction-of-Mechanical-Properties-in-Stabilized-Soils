import pandas as pd
import numpy as np
from pathlib import Path
import os

class DataLoader:
    def __init__(self, random_seed=42):
        """
        Initialize data loader with preset data path and variable selection
        
        Parameters:
        random_seed: int, random seed for data shuffling, default is 42
        """
        # 使用完整的绝对路径

        self.data_path = r"datasets\Machine Learning-Based Prediction of Mechanical Properties in Stabilized Soils.xlsx"
        # self.data_path = r"datasets\Machine learning-driven prediction of mechanical properties for 3D printed concrete.xlsx"
        
        # 确保文件存在
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Data file does not exist: {self.data_path}")
            
        # Preset columns for independent and dependent variables
        self.feature_columns = slice(0, -1)  # From 1st column to second-to-last as features
        self.target_column = -1  # Last column as target variable
        self.X = None
        self.y = None
        self.feature_names = None
        self.target_name = None
        self.random_seed = random_seed
        
    def load_data(self, shuffle=True):
        """
        Load preset data
        
        Parameters:
        shuffle: bool, whether to shuffle data order, default is True
        
        Returns:
        X: feature matrix
        y: target variable
        """
        # Load data
        data = pd.read_excel(self.data_path)
        
        # Print column names for verification
        print("Data column names:")
        print(data.columns.tolist())
        
        # Extract features and target variable
        self.X = data.iloc[:, self.feature_columns].values
        self.y = data.iloc[:, self.target_column].values.ravel()
        
        # Save feature names and target variable name
        self.feature_names = data.columns[self.feature_columns].tolist()
        self.target_name = data.columns[self.target_column]
        
        # Shuffle data order
        if shuffle:
            np.random.seed(self.random_seed)
            indices = np.random.permutation(len(self.X))
            self.X = self.X[indices]
            self.y = self.y[indices]
            print("\nData has been randomly shuffled")
        
        # Print feature count for verification
        print(f"\nNumber of features: {len(self.feature_names)}")
        print(f"Feature names: {self.feature_names}")
        print(f"Target variable: {self.target_name}")
        print(f"Data shape: X: {self.X.shape}, y: {self.y.shape}")
            
        return self.X, self.y
    
    def get_feature_names(self):
        """Get list of feature names"""
        return self.feature_names
    
    def get_target_name(self):
        """Get target variable name"""
        return self.target_name
    
    def get_data_info(self):
        """Get basic data information"""
        if self.X is None or self.y is None:
            raise ValueError("Please load data first")
            
        info = {
            "sample_count": self.X.shape[0],
            "feature_count": self.X.shape[1],
            "feature_names": self.feature_names,
            "target_variable": self.target_name,
            "data_shape": f"X: {self.X.shape}, y: {self.y.shape}"
        }
        return info