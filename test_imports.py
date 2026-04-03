#!/usr/bin/env python3

import sys
print("Python path:", sys.version)

try:
    import torch
    print("✓ Torch imported successfully")
except Exception as e:
    print(f"✗ Error importing torch: {e}")
    sys.exit(1)

try:
    import torchvision
    print("✓ Torchvision imported successfully")
except Exception as e:
    print(f"✗ Error importing torchvision: {e}")
    sys.exit(1)

try:
    import torchvision.models
    print("✓ Torchvision.models imported successfully")
except Exception as e:
    print(f"✗ Error importing torchvision.models: {e}")
    sys.exit(1)

try:
    from src.model import create_deepfake_model
    print("✓ Model module imported successfully")
except Exception as e:
    print(f"✗ Error importing model: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

try:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"✓ Using device: {device}")
    
    model = create_deepfake_model(device=device)
    print("✓ Model created successfully!")
    print(f"\n{model}")
except Exception as e:
    print(f"✗ Error creating model: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n✅ All tests passed!")
