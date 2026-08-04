import torch
import torch.nn as nn
import torch.nn.functional as F

class CNNCostNet(nn.Module):
    def __init__(self, scene_height: int, scene_width: int, num_object_types: int, embedding_dim: int):
        """
        A CNN-based Cost Network for rearrangement planning.
        Infers the cost-to-go from a pair of (Current Scene, Target Scene).

        Args:
            scene_height (int): Height of the grid (e.g. 20)
            scene_width (int): Width of the grid (e.g. 10)
            num_object_types (int): Number of distinct object IDs/labels.
            embedding_dim (int): Dimension of embedding vector to represent each object ID.
        """
        super(CNNCostNet, self).__init__()
        
        self.scene_height = scene_height
        self.scene_width = scene_width
        
        # 1. Embedding Layer: Learns a dense vector for every object type.
        # +1 for background (0) if needed, but usually 0 is 'empty'.
        # Assuming ID 0 is empty background, IDs 1..N are objects.
        # Max ID is usually num_objects. But formulation uses specific categories.
        # Safe to set vocabulary size slightly larger or exact.
        # scene_manager: labels are 0..11, so 12 types. 
        # But table uses ID+1 logic (0 is empty). So 13 embeddings (0..12).
        self.num_embeddings = num_object_types + 1 
        self.embedding = nn.Embedding(self.num_embeddings, embedding_dim, padding_idx=0)
        
        # 2. Convolutional Layers
        # Input channels: embedding_dim (Current) + embedding_dim (Target) = 2 * embedding_dim
        input_channels = embedding_dim * 2
        
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)

        # Calculate size after flattening
        # We preserve spatial dims (padding=1), so HxW stays roughly same.
        self.flat_size = 64 * scene_height * scene_width
        
        # 3. Fully Connected Layers
        self.fc1 = nn.Linear(self.flat_size, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 1) # Single scalar cost

    def forward(self, current_scene, target_scene):
        """
        Args:
            current_scene: [Batch, H, W] LongTensor of object IDs.
            target_scene: [Batch, H, W] LongTensor of object IDs.
        
        Returns:
            cost: [Batch, 1] Cost estimate.
        """
        # Embed inputs: [B, H, W] -> [B, H, W, Emb]
        curr_emb = self.embedding(current_scene)
        targ_emb = self.embedding(target_scene)
        
        # Concatenate along channel dimension
        # Note: PyTorch expects [B, C, H, W], but embedding gives [B, H, W, C]
        # We concatenate last dim first: [B, H, W, 2*Emb]
        x = torch.cat((curr_emb, targ_emb), dim=3)
        
        # Permute to [B, C, H, W]
        x = x.permute(0, 3, 1, 2)
        
        # Convolutions with ReLU and BatchNorm
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        
        # Flatten
        x = x.reshape(x.size(0), -1)
        
        # MLP Head
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        
        return x
