
import torch
from bilstm_model import BiLSTMSepsisModel

# Create model
model = BiLSTMSepsisModel()

# Create sample input: batch size 4, 24 hours, 80 features
sample_input = torch.randn(4, 24, 80)

# Forward pass
output = model(sample_input)

print("MODEL VERIFICATION")
print("==================")
print("Input shape:", sample_input.shape)
print("Output shape:", output.shape)
print("Model parameters:", sum(p.numel() for p in model.parameters()))

assert output.shape == (4,)

print("\nBiLSTM model verification successful!")
