import copy
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

# =====================================================
# PART 1 - KNOWING THE DATA
# =====================================================

transform = transforms.ToTensor()

train_data = datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=transform
)

test_data = datasets.MNIST(
    root="data",
    train=False,
    download=True,
    transform=transform
)

print("Training images:", len(train_data))
print("Test images:", len(test_data))

img, label = train_data[0]

print("Image shape:", img.shape)
print("Label:", label)

print("Minimum pixel value:", img.min().item())
print("Maximum pixel value:", img.max().item())

# Display first image
plt.imshow(img.squeeze(), cmap="Reds")
plt.title(f"Label = {label}")
plt.show()

# =====================================================
# PART 2 - TRAIN/VALIDATION SPLIT
# =====================================================

train_subset, val_subset = random_split(
    train_data,
    [50000, 10000]
)

train_loader = DataLoader(
    train_subset,
    batch_size=128,
    shuffle=True
)

val_loader = DataLoader(
    val_subset,
    batch_size=128,
    shuffle=False
)

test_loader = DataLoader(
    test_data,
    batch_size=128,
    shuffle=False
)

# =====================================================
# PART 2 - FULLY CONNECTED NETWORK (FNN)
# =====================================================

fnn = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 64),
    nn.ReLU(),
    nn.Linear(64, 64),
    nn.ReLU(),
    nn.Linear(64, 10)
)

# =====================================================
# PART 3 - CNN
# =====================================================

cnn = nn.Sequential(
    nn.Conv2d(1, 16, kernel_size=3, padding=1),
    nn.ReLU(),

    nn.Conv2d(16, 16, kernel_size=3, padding=1),
    nn.ReLU(),

    nn.MaxPool2d(2),

    nn.Conv2d(16, 32, kernel_size=3, padding=1),
    nn.ReLU(),

    nn.Conv2d(32, 32, kernel_size=3, padding=1),
    nn.ReLU(),

    nn.MaxPool2d(2),

    nn.Flatten(),

    nn.Linear(32 * 7 * 7, 128),
    nn.ReLU(),

    nn.Linear(128, 10)
)

# =====================================================
# TRAINING FUNCTION
# =====================================================

def train_model(model, train_loader, val_loader, epochs=10):

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001) ## this is opt

    train_losses = []
    val_losses = []

    best_val_loss = float("inf")
    best_epoch = 0
    best_model = copy.deepcopy(model)

    for epoch in range(epochs):

        # ---------- Training ----------
        model.train()
        running_loss = 0

        for X, y in train_loader:

            optimizer.zero_grad()

            pred = model(X)
            loss = loss_fn(pred, y)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        train_loss = running_loss / len(train_loader)

        # ---------- Validation ----------
        model.eval()
        running_val_loss = 0

        with torch.no_grad():

            for X, y in val_loader:

                pred = model(X)
                loss = loss_fn(pred, y)

                running_val_loss += loss.item()

        val_loss = running_val_loss / len(val_loader)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(
            f"Epoch {epoch+1}: "
            f"Train Loss = {train_loss:.4f}, "
            f"Val Loss = {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_model = copy.deepcopy(model)

    return best_model, best_epoch, train_losses, val_losses

# =====================================================
# TEST ACCURACY FUNCTION
# =====================================================

def test_accuracy(model, test_loader):

    correct = 0
    total = 0

    model.eval()

    with torch.no_grad():

        for X, y in test_loader:

            pred = model(X)
            predicted = pred.argmax(dim=1)

            correct += (predicted == y).sum().item()
            total += y.size(0)

    return 100 * correct / total

# =====================================================
# TRAIN FNN
# =====================================================

best_fnn, fnn_epoch, fnn_train_loss, fnn_val_loss = train_model(
    fnn,
    train_loader,
    val_loader,
    epochs=10
)

fnn_acc = test_accuracy(best_fnn, test_loader)

print("\nFNN RESULTS")
print("Best Epoch:", fnn_epoch)
print("Test Accuracy:", fnn_acc)

# =====================================================
# TRAIN CNN
# =====================================================

best_cnn, cnn_epoch, cnn_train_loss, cnn_val_loss = train_model(
    cnn,
    train_loader,
    val_loader,
    epochs=10
)

cnn_acc = test_accuracy(best_cnn, test_loader)

print("\nCNN RESULTS")
print("Best Epoch:", cnn_epoch)
print("Test Accuracy:", cnn_acc)

# =====================================================
# PLOTS
# =====================================================

plt.figure(figsize=(10, 5))

plt.plot(fnn_train_loss, label="FNN Train")
plt.plot(fnn_val_loss, label="FNN Validation")

plt.xlabel("Epoch")
plt.ylabel("Cross Entropy Loss")
plt.title("FNN Loss")
plt.legend()
plt.show()

plt.figure(figsize=(10, 5))

plt.plot(cnn_train_loss, label="CNN Train")
plt.plot(cnn_val_loss, label="CNN Validation")

plt.xlabel("Epoch")
plt.ylabel("Cross Entropy Loss")
plt.title("CNN Loss")
plt.legend()
plt.show()