import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_loaders(data_dir, batch_size=32, img_size=128):
    """
    Sets up the data loaders for training and validation.
    I've added some basic augmentation to help the model generalize a bit better.
    """
    
    # Defining transformations
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Loading datasets
    # Expects data_dir to have 'Training' and 'Testing' folders
    train_path = os.path.join(data_dir, 'Training')
    val_path = os.path.join(data_dir, 'Testing')
    
    train_dataset = datasets.ImageFolder(train_path, transform=train_transform)
    val_dataset = datasets.ImageFolder(val_path, transform=val_transform)

    # Creating loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, train_dataset.classes

if __name__ == "__main__":
    # This is just a placeholder path to show how I'd call it
    print("Data loader script initialized.")
