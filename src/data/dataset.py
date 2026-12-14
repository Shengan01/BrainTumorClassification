import os
import kagglehub
import torch
from torchvision import datasets
from torch.utils.data import DataLoader, Subset, random_split
from src.data.transforms import get_transforms
from src.config import IMG_SIZE

def get_data_path():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'brain-tumor-mri-dataset')
    print(f"Using local dataset path: {path}")
    return path





def get_bangladesh_data_path():
    """Download Bangladesh Brain Cancer MRI dataset for 3-class cross-dataset evaluation.
    Maps: brain_glioma -> Glioma (0), brain_menin -> Meningioma (1), brain_tumor -> Pituitary (3)
    No 'No Tumor' class available in this dataset.
    """
    print("Checking/Downloading Bangladesh Brain Cancer MRI dataset...")
    try:
        path = kagglehub.dataset_download("orvile/brain-cancer-mri-dataset")
        # Navigate to correct subfolder
        data_path = os.path.join(path, "Brain_Cancer raw MRI data", "Brain_Cancer")
        print(f"Bangladesh dataset path: {data_path}")
        return data_path
    except Exception as e:
        print(f"Error downloading Bangladesh dataset: {e}")
        return None


# Bangladesh dataset class mapping to our training order
# brain_glioma -> Glioma (0), brain_menin -> Meningioma (1), brain_tumor -> Pituitary (3)
# Note: No 'No Tumor' class available
BANGLADESH_CLASS_MAP = {
    'brain_glioma': 0,   # Glioma
    'brain_menin': 1,    # Meningioma  
    'brain_tumor': 3,    # Pituitary (confirmed)
}


class BangladeshDataset(torch.utils.data.Dataset):
    """Custom dataset for Bangladesh Brain Cancer MRI that maps 3 categories to our classes."""
    
    def __init__(self, root_path, transform=None):
        self.root_path = root_path
        self.transform = transform
        self.samples = []
        self.classes = ['Glioma', 'Meningioma', 'Pituitary']  # 3-class evaluation
        self.class_to_idx = {0: 0, 1: 1, 3: 2}  # Map our indices to 0,1,2 for evaluation
        
        # Collect all images from matching folders
        for folder, class_idx in BANGLADESH_CLASS_MAP.items():
            folder_path = os.path.join(root_path, folder)
            if not os.path.isdir(folder_path):
                print(f"  Warning: folder {folder} not found")
                continue
            
            # Add all images from this folder
            for img_name in os.listdir(folder_path):
                img_path = os.path.join(folder_path, img_name)
                if os.path.isfile(img_path):
                    # Map to evaluation index (0, 1, 2 for 3-class)
                    eval_idx = self.class_to_idx[class_idx]
                    self.samples.append((img_path, eval_idx))
        
        print(f"Bangladesh: Loaded {len(self.samples)} images across 3 classes")
        # Print per-class counts
        class_counts = {0: 0, 1: 0, 2: 0}
        for _, label in self.samples:
            class_counts[label] += 1
        for idx, name in enumerate(self.classes):
            print(f"  {name}: {class_counts[idx]} images")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        from PIL import Image
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label



def get_datasets(data_dir, img_size=None, channels=1, seed=42):
    if img_size is None:
        img_size = IMG_SIZE  # Use config value
    train_transform, test_transform = get_transforms(img_size, channels)
    
    # Check if directories exist
    train_dir = os.path.join(data_dir, 'Training')
    test_dir = os.path.join(data_dir, 'Testing')
    
    if not os.path.exists(train_dir):
        raise FileNotFoundError(f"Training directory not found at {train_dir}")
    
    # Load separate instances for train (aug) and validation (clean)
    full_dataset_train_aug = datasets.ImageFolder(train_dir, transform=train_transform)
    full_dataset_val_clean = datasets.ImageFolder(train_dir, transform=test_transform)
    
    # Split
    total_size = len(full_dataset_train_aug)
    val_size = int(0.1 * total_size)
    train_size = total_size - val_size
    
    generator = torch.Generator().manual_seed(seed)
    train_indices, val_indices = random_split(range(total_size), [train_size, val_size], generator=generator)
    
    # Create Subsets
    train_ds = Subset(full_dataset_train_aug, train_indices.indices)
    val_ds = Subset(full_dataset_val_clean, val_indices.indices) # Uses clean dataset with val indices
    
    if os.path.exists(test_dir):
        test_ds = datasets.ImageFolder(test_dir, transform=test_transform)
    else:
        print("Warning: Test directory not found. Using Val set as Test set.")
        test_ds = val_ds

    return train_ds, val_ds, test_ds

def get_dataloaders(train_ds, val_ds, test_ds, batch_size=64, num_workers=2, shuffle_test=False):
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, 
        num_workers=num_workers, pin_memory=True, drop_last=True 
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, 
        num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=shuffle_test, 
        num_workers=num_workers, pin_memory=True
    )
    
    return train_loader, val_loader, test_loader
