import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    """
    I'm starting with a basic CNN architecture to get a baseline. 
    Nothing too fancy yet, just 3 conv layers followed by some fully connected ones.
    """
    def __init__(self, num_classes=4):
        super(SimpleCNN, self).__init__()
        
        # Layer 1: In 3 (RGB), Out 32
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        
        # Layer 2: In 32, Out 64
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        # Layer 3: In 64, Out 128
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        self.pool = nn.MaxPool2d(2, 2)
        
        # Fully connected layers
        # Assuming input images are resized to 128x128
        # After 3 maxpools (2x2), size becomes 128 / 2^3 = 16
        self.fc1 = nn.Linear(128 * 16 * 16, 512)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        
        # Flatten the feature map
        x = x.view(-1, 128 * 16 * 16)
        
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

# Testing with a dummy input
if __name__ == "__main__":
    import torch
    model = SimpleCNN()
    dummy_input = torch.randn(1, 3, 128, 128)
    output = model(dummy_input)
    print(f"Output shape: {output.shape}") # Should be [1, 4]
