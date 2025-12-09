
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import torch.optim as optim
import argparse
import os
import sys
import csv

# Add workflow to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from workflow.standarization import init_standardization, args_collect_standardization, GlobalSettings, get_args

# Simple CNN model for CIFAR-10
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 8 * 8, 512)
        self.fc2 = nn.Linear(512, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 64 * 8 * 8)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

def train_model(model, trainloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    for i, data in enumerate(trainloader, 0):
        inputs, labels = data[0].to(device), data[1].to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        if i % 100 == 99:  # print every 100 mini-batches
            print('[%d, %5d] loss: %.3f' %
                  (epoch + 1, i + 1, running_loss / 100))
            running_loss = 0.0

def test_model(model, testloader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data in testloader:
            images, labels = data[0].to(device), data[1].to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    accuracy = 100 * correct / total
    print('Accuracy of the network on the 10000 test images: %d %%' % accuracy)
    return accuracy

def fgsm_attack(image, epsilon, data_grad):
    # Collect the element-wise sign of the data gradient
    sign_grad = data_grad.sign()
    # Create the perturbed image by adjusting each pixel of the input image
    perturbed_image = image + epsilon*sign_grad
    # Adding clipping to maintain [0,1] range
    perturbed_image = torch.clamp(perturbed_image, 0, 1)
    # Return the perturbed image
    return perturbed_image

def test_adversarial_fgsm(model, testloader, device, epsilon):
    model.eval()
    correct = 0
    total = 0
    
    for data in testloader:
        images, labels = data[0].to(device), data[1].to(device)
        
        # Set requires_grad attribute of tensor. Important for Attack
        images.requires_grad = True
        
        outputs = model(images)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        model.zero_grad()
        loss.backward()
        
        # Collect datagrad
        data_grad = images.grad.data
        
        # Call FGSM Attack
        perturbed_data = fgsm_attack(images, epsilon, data_grad)
        
        # Re-classify the perturbed image
        outputs = model(perturbed_data)
        
        # Check for success
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
    # Calculate final accuracy for this epsilon
    final_acc = correct/total
    print("Epsilon: {:.2f}\tTest Accuracy = {} / {} = {:.2f}%".format(epsilon, correct, total, final_acc*100))
    return final_acc

if __name__ == "__main__":
    # Initialize standardization
    args = init_standardization("cifar_adv_test")
    args_collect_standardization()
    
    # Get configuration
    config = get_args()
    
    # Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Hyperparameters from config or defaults
    batch_size = getattr(config, 'batch_size', 64)
    learning_rate = getattr(config, 'learning_rate', 0.001)
    epochs = getattr(config, 'epochs', 2)
    # 转换 OmegaConf ListConfig 为普通 Python 列表
    epsilons = list(getattr(config, 'epsilons', [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]))
    
    # Transformations
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    # Load CIFAR-10 dataset
    trainset = torchvision.datasets.CIFAR10(root=GlobalSettings.data_root, train=True,
                                            download=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size,
                                              shuffle=True, num_workers=2)
    
    testset = torchvision.datasets.CIFAR10(root=GlobalSettings.data_root, train=False,
                                           download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size,
                                             shuffle=False, num_workers=2)
    
    # Define model
    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Train model if not already trained
    model_path = os.path.join(GlobalSettings.get_path(GlobalSettings.PathType.LOG), "model.pth")
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path))
        print("Loaded pre-trained model")
    else:
        # Training loop
        for epoch in range(epochs):
            train_model(model, trainloader, criterion, optimizer, device)
        
        # Save model
        os.makedirs(GlobalSettings.get_path(GlobalSettings.PathType.LOG), exist_ok=True)
        torch.save(model.state_dict(), model_path)
    
    # Test clean accuracy
    print("Testing clean accuracy...")
    clean_accuracy = test_model(model, testloader, device)
    
    # Test adversarial examples with different epsilons
    print("Testing adversarial robustness...")
    adversarial_accuracies = []
    for eps in epsilons:
        acc = test_adversarial_fgsm(model, testloader, device, eps)
        adversarial_accuracies.append(acc)
    
    # Save results to CSV
    csv_results = []
    csv_results.append({
        'project_id': GlobalSettings.project_name,
        'config_id': GlobalSettings.config,
        'experiment_id': GlobalSettings.experiment_id,
        'metric': 'clean_accuracy',
        'value': clean_accuracy
    })
    
    for eps, acc in zip(epsilons, adversarial_accuracies):
        csv_results.append({
            'project_id': GlobalSettings.project_name,
            'config_id': GlobalSettings.config,
            'experiment_id': GlobalSettings.experiment_id,
            'metric': f'fgsm_epsilon_{eps}',
            'value': acc
        })
    
    # Write to CSV file
    csv_path = os.path.join(GlobalSettings.get_path(GlobalSettings.PathType.LOG), "results.csv")
    with open(csv_path, 'w', newline='') as csvfile:
        fieldnames = ['project_id', 'config_id', 'experiment_id', 'metric', 'value']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for row in csv_results:
            writer.writerow(row)
    
    print("Results saved to:", csv_path)
