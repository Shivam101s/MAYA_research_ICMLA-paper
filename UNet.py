import numpy as np
import cv2
import os
from PIL import Image
from torch.utils.data import Dataset as TorchDataset
from torch.utils.data import DataLoader
import torch
import monai
from statistics import mean
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from torchvision import transforms
from datasets import Dataset
from torch.utils.data import Dataset, DataLoader
import torch
from statistics import mean
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
import shutil

# Define the folder paths
images_folder = "/home/shivam/Desktop/maya_research/Resized/images"
masks_folder = "/home/shivam/Desktop/maya_research/Resized/masks"

# List all files in the images folder
image_files = [os.path.join(images_folder, file) for file in os.listdir(images_folder) if
               file.endswith(('.png', '.jpg', '.jpeg', '.gif'))]

# List all files in the masks folder
mask_files = [os.path.join(masks_folder, file) for file in os.listdir(masks_folder) if
              file.endswith(('.png', '.jpg', '.jpeg', '.gif'))]

# Sort both lists to ensure images and masks are loaded in the same order
image_files.sort()
mask_files.sort()

# Read images and masks together to preserve correspondence
images_and_masks = [(cv2.imread(image_file), cv2.imread(mask_file, cv2.IMREAD_GRAYSCALE))
                    for image_file, mask_file in zip(image_files, mask_files)]

# Resize images and masks to 256x256
resized_images_and_masks = [(cv2.resize(image, (256, 256)), cv2.resize(mask, (256, 256))) for image, mask in
                             images_and_masks]

# Unpack images and masks into separate lists
resized_images, resized_masks = zip(*resized_images_and_masks)

# Convert list of images to NumPy array
resized_images_array = np.array(resized_images)
resized_masks_array = np.array(resized_masks)

# Define functions and classes
def get_bounding_box(ground_truth_map):
    # get bounding box from mask
    y_indices, x_indices = np.where(ground_truth_map > 0)
    x_min, x_max = np.min(x_indices), np.max(x_indices)
    y_min, y_max = np.min(y_indices), np.max(y_indices)
    # add perturbation to bounding box coordinates
    H, W = ground_truth_map.shape
    x_min = max(0, x_min - np.random.randint(0, 20))
    x_max = min(W, x_max + np.random.randint(0, 20))
    y_min = max(0, y_min - np.random.randint(0, 20))
    y_max = min(H, y_max + np.random.randint(0, 20))
    bbox = [x_min, y_min, x_max, y_max]

    return bbox

class SAMDataset(TorchDataset):
    def __init__(self, images, masks):
        self.images = images
        self.masks = masks

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        mask = self.masks[idx]

        # get bounding box prompt
        prompt = get_bounding_box(mask)

        return {"image": image, "mask": mask, "prompt": prompt}

# Convert the NumPy arrays to Pillow images and store them in a dictionary
train_images, test_images, train_masks, test_masks = train_test_split(resized_images_array, resized_masks_array, test_size=0.2, random_state=42)

# Split training set into train and validation
train_images, val_images, train_masks, val_masks = train_test_split(train_images, train_masks, test_size=0.2, random_state=42)

train_dataset_dict = {
    "image": [Image.fromarray(img) for img in train_images],
    "mask": [Image.fromarray(mask) for mask in train_masks],
}

val_dataset_dict = {
    "image": [Image.fromarray(img) for img in val_images],
    "mask": [Image.fromarray(mask) for mask in val_masks],
}

test_dataset_dict = {
    "image": [Image.fromarray(img) for img in test_images],
    "mask": [Image.fromarray(mask) for mask in test_masks],
}

train_dataset = SAMDataset(images=train_images, masks=train_masks)
val_dataset = SAMDataset(images=val_images, masks=val_masks)
test_dataset = SAMDataset(images=test_images, masks=test_masks)

# Define data loaders for training and validation
train_dataloader = DataLoader(train_dataset, batch_size=2, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=2, shuffle=False)

import torch.nn as nn
import torch.nn.functional as F

class UNet(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UNet, self).__init__()
        self.encoder = monai.networks.nets.UNet(
            spatial_dims=2,  # specify the spatial dimensions
            in_channels=in_channels,
            out_channels=out_channels,  # Change this to 1 for binary segmentation
            channels=(32, 64, 128, 256),  # Increase channels in each layer
            strides=(2, 2, 2),
            num_res_units=2,
        )

    def forward(self, x):
        return self.encoder(x)

# Instantiate the model
model = UNet(in_channels=3, out_channels=1)

# Define loss function and optimizer
seg_loss = monai.losses.DiceCELoss(sigmoid=True, squared_pred=True, reduction='sum')
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# Training loop
num_epochs = 250
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

best_val_loss = float('inf')
best_model_state = None


# Lists to store losses
train_losses = []
val_losses = []

# Training loop
for epoch in range(num_epochs):
    model.train()
    epoch_train_losses = []

    # Training
    for batch in train_dataloader:
        images = batch["image"].float().to(device)
        masks = batch["mask"].to(device)

        # Reshape input tensor to match the expected shape [batch_size, in_channels, height, width]
        images = images.permute(0, 3, 1, 2)  # Assuming images are in shape [batch_size, height, width, channels]

        # Forward pass
        outputs = model(images)
        outputs = torch.squeeze(outputs, dim=1)  # Squeeze channel dimension
        loss = seg_loss(outputs, masks)

        # Backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_train_losses.append(loss.item())

    train_loss = mean(epoch_train_losses)
    train_losses.append(train_loss)

    # Validation
    model.eval()
    epoch_val_losses = []

    with torch.no_grad():
        for batch in val_dataloader:
            images = batch["image"].float().to(device)
            masks = batch["mask"].to(device)

            # Reshape input tensor to match the expected shape [batch_size, in_channels, height, width]
            images = images.permute(0, 3, 1, 2)

            # Forward pass
            outputs = model(images)
            outputs = torch.squeeze(outputs, dim=1)  
            loss = seg_loss(outputs, masks)

            epoch_val_losses.append(loss.item())

    val_loss = mean(epoch_val_losses)
    val_losses.append(val_loss)

    print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss}, Val Loss: {val_loss}')

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_model_state = model.state_dict()
        # Save the best model
        torch.save(best_model_state, "/home/shivam/Desktop/save/best_model_UNet_1.pth")

plt.plot(train_losses, label='Training Loss')
plt.plot(val_losses, label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training and Validation Losses')
plt.legend()
plt.savefig("/home/shivam/Desktop/save/training_validation_losses_plot_UNet_1.png")
plt.show()

# Save the trained model
#torch.save(model.state_dict(), "/home/shivam/Desktop/save/best_model_UNet.pth")

model.load_state_dict(torch.load("/home/shivam/Desktop/save/best_model_UNet_1.pth"))

import os
import numpy as np
import torch
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Calculate IoU and Dice Score

def calculate_iou(gt_mask, pred_mask):
    intersection = np.logical_and(gt_mask, pred_mask)
    union = np.logical_or(gt_mask, pred_mask)
    iou_score = np.sum(intersection) / np.sum(union)
    return iou_score

def calculate_dice(gt_mask, pred_mask):
    intersection = np.logical_and(gt_mask, pred_mask)
    dice_score = 2 * np.sum(intersection) / (np.sum(gt_mask) + np.sum(pred_mask))
    return dice_score

# Create a folder to save the results
output_folder = "/home/shivam/Desktop/save/results_sum_1"
os.makedirs(output_folder, exist_ok=True)

# Set the model to evaluation mode
model.eval()

# Iterate over the test dataset
iou_scores = []
dice_scores = []

for idx, sample in enumerate(test_dataset):
    image = sample["image"]
    ground_truth_mask = sample["mask"]
    
    # Ensure input image has 3 channels
    if len(image.shape) == 2:  # Grayscale image
        image = np.expand_dims(image, axis=-1)
        image = np.repeat(image, 3, axis=-1)
    elif image.shape[-1] == 1:  # Single-channel image
        image = np.repeat(image, 3, axis=-1)
    
    # Forward pass
    with torch.no_grad():
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float().to(device)
        output_mask = torch.sigmoid(model(image_tensor)).cpu().squeeze(0).numpy()
    output_mask = np.squeeze(output_mask)
    
    # Calculate IoU and Dice scores
    iou_score = calculate_iou(ground_truth_mask, output_mask > 0.5)
    dice_score = calculate_dice(ground_truth_mask, output_mask > 0.5)
    
    iou_scores.append(iou_score)
    dice_scores.append(dice_score)
    
    # Visualize and save images
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    axs[0].imshow(image)
    axs[0].set_title("Input Image")
    axs[1].imshow(ground_truth_mask, cmap='gray')
    axs[1].set_title("Ground Truth Mask")
    axs[2].imshow(output_mask, cmap='gray')
    axs[2].set_title("Predicted Mask")
    
    plt.savefig(os.path.join(output_folder, f"image_{idx}.png"))
    plt.close()

# Compute mean IoU and Dice scores
mean_iou = mean(iou_scores)
mean_dice = mean(dice_scores)
print(f"Mean IoU: {mean_iou}")
print(f"Mean Dice: {mean_dice}")
