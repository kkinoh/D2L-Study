import torch

x = torch.arange(12, dtype=torch.float32)

x.numel() # 12
x.shape # torch.Size([12])

# scalar -> vector -> matrix -> order-n tensor

# Data types.

torch.zeros((2, 3, 4)) # tuple
torch.randn(3, 4)
torch.manual_seed(70416)
torch.tensor([[], [], []])

X = x.reshape(3, 4)
X = x.reshape(3, -1)

# index None
# squeeze and unsqueeze
# transpose and permute
# indexing and slicing
# indexing with tensors.

# Note the change of sizes.

# mask -> vector

# torch.where(mask, X, 0) -> preserves size

# reshape returns a zero-copy view. (pointer-ish)

x = torch.tensor([1.0, 2, 4, 8])
y = torch.tensor([2.0, 2, 2, 2])
x + y, x - y, x * y, x / y, x ** y
torch.exp(x)
# Elementwise

# Broadcasting
X = torch.arange(12, dtype=torch.float32).reshape(3, 4)
v = torch.tensor([100.0, 200, 300, 400])
X + v
# Align shapes from the right.
# Stretch sinleton axes.

# Concatenation
# cat and stack
# axis = ???

# Allocations: necessary? -> memory
# Slice assignment
# Conversion to other objects

